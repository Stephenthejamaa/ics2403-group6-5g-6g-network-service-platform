"""
capstone.py
-----------
[MILESTONE 12 - Telecom Capstone]

ONE function, run_capstone(), assembles the WHOLE platform and drives it with a telecom workload:

    Users / devices -> Edge (RPC) -> Telecom core / cloud -> Distributed storage
                          |              |
                          |              +-- NameNode on the elected leader (M4), journal to a standby (M7)
                          +-- session state in DSM (M11), compute tasks placed by the scheduler (M10)

Every earlier milestone has a job in the run (the integration matrix is built from counters of this run):

  M1  nodes, processes, resources    every request ends in a process on a node (compute tasks) or a block on a disk
  M2  throughput/latency/jitter      measured per request class
  M3  edge-core-cloud architecture   edge cache + edge-aware placement vs everything in the cloud
  M4  Lamport clocks, Bully election each CDR carries a Lamport stamp; the NameNode follows the elected leader
  M5  Two-Phase Commit               every file creation (CDR batch) is a 2PC across its replicas
  M6  locks                          the DSM lock service (used in the DSM experiments of M11)
  M7  detection, replication, repair heartbeat detector, restart, re-replication, MTTR
  M9  transparency                   the client names /cdr/... paths; replicas, failover and repair are invisible
  M10 naming, process management     path -> block -> node resolution; the scheduler places compute tasks
  M11 RPC + DSM                      all node-to-node traffic is RPC; UE context lives in DSM
  M12 distributed file system        BlockStore + NameNode + DfsClient + StorageController

BASELINE  = location-blind storage (random placement, no edge/metadata cache, no adaptive replication),
            DSM without caching, round-robin compute placement.
PROPOSED  = edge-aware placement + edge block cache + metadata cache,
            write-invalidate DSM (atomic increments), location-aware compute placement.
            (Adaptive replication was built and measured (M12-c) but NOT adopted: it did not beat the edge cache
            and added NameNode lookups. The switch `adaptive` stays in the code for the ablation.)
"""

import collections
import os
import random
import shutil
import tempfile
import threading
import time
import zlib

from common.cluster import Cluster
from common.fault_tolerance import FailureDetector, Supervisor, run_open_loop
from common.process_mgmt import Scheduler
from common.rpc import RpcClient, NODE_TIER, NetConfig
from common.storage import DfsClient, DfsConfig, StorageController
from common.workload_generator import generate_workload

SYSTEMS = {
    "baseline": dict(policy="random", edge_cache=False, meta_ttl_s=0.0, adaptive=False, dsm_mode="none",
                     sched_policy="round_robin"),
    "proposed": dict(policy="edge_aware", edge_cache=True, meta_ttl_s=5.0, adaptive=False, dsm_mode="invalidate",
                     sched_policy="location_aware"),
}
DEFAULTS = dict(n_nodes=5, users=50, rate_hz=60.0, cdr_kb=64, bandwidth_cap_mbps=None, cpu_scale=1.0, mem_scale=1.0,
                failures=0, duration_s=6.0, content_files=10, content_kb=64, zipf_s=1.1, seed=12)
MIX = (("content_read", 0.45), ("cdr_write", 0.15), ("session", 0.20), ("compute", 0.20))


def pct(v, q):
    v = sorted(v)
    return v[int(q * (len(v) - 1))] if v else None


def mean(v):
    return sum(v) / len(v) if v else None


def run_capstone(system="proposed", **overrides):
    P = {**DEFAULTS, **overrides}
    S = SYSTEMS[system]
    rng = random.Random(P["seed"])
    store_root = tempfile.mkdtemp(prefix="5g6g_cap_")
    cluster = Cluster(n_nodes=P["n_nodes"], cpu_scale=P["cpu_scale"], mem_scale=P["mem_scale"], store_root=store_root)
    cluster.start_all()
    names = list(cluster.configs)
    edges = [n for n in names if NODE_TIER[cluster.configs[n].node_type] == "edge"]
    net = NetConfig(bandwidth_cap_mbps=P["bandwidth_cap_mbps"])
    ctl = StorageController(cluster, net, policy=S["policy"])
    events, downtime = [], collections.defaultdict(float)
    crash_at = {}
    lock = threading.Lock()

    def provision(n):
        c = RpcClient(*cluster.rpc_addr(n), timeout=5.0)
        c.call("rpcctl.net", 1.0, P["bandwidth_cap_mbps"])
        c.call("dsm.configure", S["dsm_mode"], 8)
        c.close()

    # ---- failure handling: the Milestone 7 mechanisms, extended to storage ----
    sup = Supervisor(cluster, auto_restart=False)

    def on_failure(name, kind):
        if kind != "crash":
            return
        t_det = time.time()
        rec = {"node": name, "t_crash": crash_at.get(name, t_det), "t_detected": t_det}
        sched.mark_dead(name)
        alive = ctl.alive(det)
        alive = [n for n in alive if n != name]
        was_leader = name == sup.leader
        if was_leader:
            sup.elect(among=alive)
            ctl.sync_nn_leader(sup.leader, alive)
            rec["t_nn_restored"] = time.time()
            rec["new_leader"] = sup.leader
        elif ctl.standby == name:
            ctl.sync_nn_leader(sup.leader, alive)
        try:
            ctl.call(ctl.nn_leader, "nn.node_dead", name)
            rec["repair"] = ctl.re_replicate()
            rec["t_redundancy_restored"] = time.time()
        except Exception as e:
            rec["repair_error"] = str(e)
        dt = cluster.restart(name)
        try:
            provision(name)
        except Exception:
            pass
        rec["t_restarted"] = time.time()
        with lock:
            events.append(rec)

    def on_recovery(name):
        try:
            blocks = ctl.call(name, "store.list_blocks")
            ctl.call(ctl.nn_leader, "nn.node_alive", name, blocks)
            sched.revive(name)
            sup.on_recovery(name)
            ctl.sync_nn_leader(sup.leader, ctl.alive(det))
        except Exception:
            pass
        with lock:
            for e in events:
                if e["node"] == name and "t_readmitted" not in e:
                    e["t_readmitted"] = time.time()
                    downtime[name] += e["t_readmitted"] - e["t_crash"]

    det = FailureDetector(cluster, interval=0.1, probe_timeout=0.15, misses_to_suspect=3,
                          on_failure=on_failure, on_recovery=on_recovery)
    sup.detector = det
    sched = Scheduler(cluster, policy=S["sched_policy"])
    try:
        for n in names:
            provision(n)
        det.start()
        sup.elect()
        ctl.sync_nn_leader(sup.leader, names)

        cfg = DfsConfig(policy=S["policy"], replication=3, edge_cache=S["edge_cache"], meta_ttl_s=S["meta_ttl_s"])
        clients = {e: DfsClient(cluster, e, cfg, net, lambda: ctl.nn_leader) for e in edges}
        origin = DfsClient(cluster, "cloud-1", DfsConfig(policy=S["policy"], replication=3, edge_cache=False,
                                                         meta_ttl_s=0.0), net, lambda: ctl.nn_leader)
        # ---- preload "content / policy" objects at the cloud origin ----
        rngd = random.Random(P["seed"] + 1)
        content = [f"/content/obj-{i:03d}" for i in range(P["content_files"])]
        for p in content:
            origin.write(p, rngd.randbytes(P["content_kb"] * 1024))
        weights = [1.0 / (i + 1) ** P["zipf_s"] for i in range(len(content))]
        tasks = generate_workload(2000, seed=P["seed"])

        ue_acked = collections.Counter()
        cdr_seq = collections.defaultdict(list)       # edge -> [lamport stamps in the order they were written]
        cdr_paths = []
        rpcs = {n: RpcClient(*cluster.rpc_addr(n), timeout=3.0, retries=1) for n in names}
        counters = collections.Counter()
        classes = [m[0] for m in MIX]
        cw = [m[1] for m in MIX]
        seqs = collections.Counter()
        samples = []                                                  # periodic CPU / memory / bandwidth utilisation samples
        stop_sampler = threading.Event()

        def sampler():
            while not stop_sampler.is_set():
                row = {}
                for n in names:
                    m = _safe(lambda: rpcs[n].call("node.message", {"type": "metrics_request"}))
                    if m:
                        row[n] = m["resource_utilization"]
                samples.append(row)
                time.sleep(0.4)
        threading.Thread(target=sampler, daemon=True).start()

        def home_of(user):
            e = edges[user % len(edges)]
            return e if cluster.is_process_alive(e) else next((x for x in edges if cluster.is_process_alive(x)), edges[0])

        def request(i):
            r = random.Random(P["seed"] * 100003 + i)
            user = r.randrange(P["users"])
            kind = r.choices(classes, cw)[0]
            home = home_of(user)
            t0 = time.perf_counter()
            ok, nbytes, err, extra = True, 0, None, {}
            try:
                if kind == "content_read":
                    p = r.choices(content, weights)[0]
                    res = clients[home].read(p)
                    ok, nbytes, err = res["ok"], res.get("bytes", 0), res.get("error")
                    extra = {"served_from": res.get("served_from", {}), "failovers": res.get("failovers", 0)}
                elif kind == "cdr_write":
                    stamp = rpcs[home].call("node.message", {"type": "ping"})["lamport_ts"]     # M4: logical clock stamp
                    with lock:
                        seqs[home] += 1
                        n = seqs[home]
                        cdr_seq[home].append(stamp)
                    path = f"/cdr/{home}/{n:06d}"
                    line = f"CDR user={user} lamport={stamp}\n".encode()
                    data = (line * (P["cdr_kb"] * 1024 // len(line) + 1))[: P["cdr_kb"] * 1024]     # exactly cdr_kb KiB
                    res = clients[home].write(path, data)
                    ok, nbytes, err = res["ok"], P["cdr_kb"] * 1024 if res["ok"] else 0, res.get("error")
                    if ok:
                        with lock:
                            cdr_paths.append((path, zlib.crc32(data)))
                elif kind == "session":
                    key = f"obj:{user}"
                    if r.random() < 0.2:
                        rpcs[home].call("dsm.fetch_add", key, 1)
                        with lock:
                            ue_acked[user] += 1
                    else:
                        with lock:
                            floor = ue_acked[user]
                        # a handover: sometimes the context is read from ANOTHER edge node than the one that wrote it
                        reader = home if r.random() < 0.7 else r.choice(edges)
                        if not cluster.is_process_alive(reader):
                            reader = home
                        v = rpcs[reader].call("dsm.read", key)["value"] or 0
                        if v < floor:
                            counters["stale_session_reads"] += 1
                        counters["session_reads"] += 1
                else:                                                      # compute
                    task = dict(tasks[i % len(tasks)])
                    task["work_units"] = task["work_units"] * 4          # heavier tasks so CPU capacity matters
                    spec = {k: task[k] for k in ("cpu", "memory", "bandwidth", "service_class")}
                    node = sched.place(spec)
                    if node is None:
                        ok, err = False, "no_capacity"
                    else:
                        try:
                            if node != home:                                  # simulated distance from the user's edge (as in M8)
                                time.sleep(net.link(NODE_TIER[cluster.configs[home].node_type],
                                                    NODE_TIER[cluster.configs[node].node_type]).delay_s(2000))
                            rep = rpcs[node].call("node.message", {"type": "task_request", "task": task})
                            ok = rep.get("status") == "completed"
                            err = None if ok else rep.get("status")
                            extra = {"node": node}
                        finally:
                            sched.release(node, spec)
            except Exception as e:
                ok, err = False, f"{type(e).__name__}"
            return {"kind": kind, "ok": ok, "latency_ms": (time.perf_counter() - t0) * 1000, "bytes": nbytes,
                    "error": err, **extra}

        # ---- scheduled disturbances: node crashes + the adaptive-replication controller ----
        sched_events = []
        victims = [rng.choice(names) for _ in range(P["failures"])]
        for k, v in enumerate(victims):
            at = (k + 1) * P["duration_s"] / (P["failures"] + 1)
            def crash(v=v):
                if cluster.is_process_alive(v):
                    crash_at[v] = time.time()
                    cluster.kill(v)
            sched_events.append((at, crash))
        if S["adaptive"]:
            for k in range(1, int(P["duration_s"] / 1.5)):
                sched_events.append((k * 1.5, lambda: ctl.adaptive_replication(read_threshold=4)))

        # snapshot counters, run, snapshot again
        before = {n: _safe(lambda: rpcs[n].call("nn.stats")) for n in names}
        dsm0 = {n: _safe(lambda: rpcs[n].call("dsm.stats")) or {} for n in names}
        t0 = time.time()
        _, recs = run_open_loop(request, P["rate_hz"], P["duration_s"], scheduled_events=sched_events, max_workers=64)
        wall = time.time() - t0
        time.sleep(1.2 if P["failures"] else 0.2)                     # let the last recovery finish
        # ---- collect ----
        dsm1 = {n: _safe(lambda: rpcs[n].call("dsm.stats")) or {} for n in names}
        nn_stats = _safe(lambda: ctl.call(ctl.nn_leader, "nn.stats")) or {}
        stop_sampler.set()
        util = {}                                                     # per node: mean and peak over the run
        for n in names:
            rows = [r[n] for r in samples if n in r]
            if rows:
                util[n] = {k: {"mean": round(mean([x.get(k, 0) for x in rows]), 4), "peak": round(max(x.get(k, 0) for x in rows), 4)}
                           for k in ("cpu", "memory", "bandwidth")}
        audit = _safe(lambda: ctl.verify_all()) or {}
        # CDR read-back verification through the normal read path
        verified = 0
        for path, crc in cdr_paths[:60]:
            r = clients[edges[0]].read(path, want_data=True)
            if r["ok"] and zlib.crc32(r["data"]) == crc:
                verified += 1
        stats_c = collections.Counter()
        for c in list(clients.values()) + [origin]:
            stats_c.update(c.stats)
        lamport_unique = all(len(set(s)) == len(s) for s in cdr_seq.values())   # M4: stamps give every CDR a distinct position
    finally:
        det.stop()
        cluster.stop_all()
        shutil.rmtree(store_root, ignore_errors=True)

    # ---- metrics ----
    done = [r for r in recs if r["ok"]]
    lat_all = [r["latency_ms"] for r in recs if r["ok"]]
    by_kind = {}
    for k in classes:
        rk = [r for r in recs if r["kind"] == k]
        lk = [r["latency_ms"] for r in rk if r["ok"]]
        by_kind[k] = {"requests": len(rk), "ok": len(lk), "mean_ms": round(mean(lk), 2) if lk else None,
                      "p50_ms": round(pct(lk, .5), 2) if lk else None, "p95_ms": round(pct(lk, .95), 2) if lk else None,
                      "p99_ms": round(pct(lk, .99), 2) if lk else None,
                      "jitter_ms": round(_std(lk), 2) if lk else None}
    served = collections.Counter()
    for r in recs:
        for k, v in (r.get("served_from") or {}).items():
            served[k] += v
    tot_blocks = sum(served.values()) or 1
    edge_blocks = sum(v for k, v in served.items() if k.startswith("edge"))
    d_dsm = lambda k: sum(dsm1[n].get(k, 0) - dsm0[n].get(k, 0) for n in names if dsm1.get(n) is not None)
    journal = nn_stats.get("journal_msgs", 0)
    rec_events = sorted(events, key=lambda e: e["t_crash"])
    mttr = [(e.get("t_readmitted", e["t_restarted"]) - e["t_crash"]) for e in rec_events]
    redundancy = [(e["t_redundancy_restored"] - e["t_crash"]) for e in rec_events if "t_redundancy_restored" in e]
    node_time = len(names) * wall
    total = max(1, len(recs))
    coord_msgs = journal + d_dsm("msgs_sent") + stats_c.get("twopc_messages", 0)
    maxutil = {k: {"mean_of_nodes": round(mean([u[k]["mean"] for u in util.values()]), 4) if util else 0,
                   "peak_any_node": round(max((u[k]["peak"] for u in util.values()), default=0), 4)}
               for k in ("cpu", "memory", "bandwidth")}
    out = {
        "system": system, "params": P,
        "requests": len(recs), "ok": len(done), "failed": len(recs) - len(done),
        "request_availability": round(len(done) / total, 5),
        "throughput_ops_per_s": round(len(done) / wall, 2),
        "goodput_mb_per_s": round(sum(r["bytes"] for r in done) / wall / 1e6, 3),
        "mean_latency_ms": round(mean(lat_all), 2) if lat_all else None,
        "p50_latency_ms": round(pct(lat_all, .5), 2) if lat_all else None,
        "p95_latency_ms": round(pct(lat_all, .95), 2) if lat_all else None,
        "p99_latency_ms": round(pct(lat_all, .99), 2) if lat_all else None,
        "jitter_ms": round(_std(lat_all), 2) if lat_all else None,
        "by_class": by_kind,
        "edge_served_block_fraction": round(edge_blocks / tot_blocks, 4),
        "served_blocks_by_tier": dict(served),
        "utilization_max": maxutil,
        "utilization_per_node": util,
        "node_failures_injected": P["failures"], "failures_recovered": len(mttr),
        "mttr_s": round(mean(mttr), 3) if mttr else None,
        "redundancy_restored_s": round(mean(redundancy), 3) if redundancy else None,
        "node_availability": round(1 - sum(downtime.values()) / node_time, 5),
        "failure_events": [{k: (round(v - e["t_crash"], 3) if k.startswith("t_") and k != "t_crash" else v)
                            for k, v in e.items() if k != "t_crash"} for e in rec_events],
        "consistency": {"stale_session_reads": counters["stale_session_reads"], "session_reads": counters["session_reads"],
                        "stale_session_read_rate": round(counters["stale_session_reads"] / max(1, counters["session_reads"]), 5),
                        "replicas_checked": audit.get("replicas_ok", 0) + audit.get("replicas_bad", 0),
                        "corrupt_or_unreadable_replicas": audit.get("replicas_bad", 0),
                        "blocks_with_no_live_replica": audit.get("blocks_with_no_live_replica", 0),
                        "cdr_lamport_stamps_unique_per_edge": lamport_unique, "cdr_files_written": len(cdr_paths), "cdr_files_verified_readable": verified,
                        "cdr_checked": min(60, len(cdr_paths))},
        "coordination": {"namenode_journal_msgs": journal, "dsm_internode_msgs": d_dsm("msgs_sent"),
                         "dsm_invalidations": d_dsm("invalidations_sent"), "twopc_messages": stats_c.get("twopc_messages", 0),
                         "coordination_msgs_total": coord_msgs, "coordination_msgs_per_request": round(coord_msgs / total, 3),
                         "election_messages": sum(e.get("messages", 0) for e in sup.events if e["event"] == "elected"),
                         "elections": sum(1 for e in sup.events if e["event"] == "elected"),
                         "nn_retries_during_failover": stats_c.get("nn_retries", 0),
                         "write_aborts": stats_c.get("write_aborts", 0), "meta_cache_hits": stats_c.get("meta_hits", 0),
                         "rpc_calls_client_side": stats_c.get("rpc_calls", 0)},
        "storage": {"files": nn_stats.get("files"), "blocks": nn_stats.get("blocks"),
                    "namenode_locates": nn_stats.get("locate", 0), "namenode_allocates": nn_stats.get("allocate", 0)},
        "error_breakdown": dict(collections.Counter(r["error"] for r in recs if not r["ok"])),
        "wall_s": round(wall, 2),
    }
    return out


def _safe(fn):
    try:
        return fn()
    except Exception:
        return None


def _std(v):
    if len(v) < 2:
        return 0.0
    m = sum(v) / len(v)
    return (sum((x - m) ** 2 for x in v) / len(v)) ** 0.5
