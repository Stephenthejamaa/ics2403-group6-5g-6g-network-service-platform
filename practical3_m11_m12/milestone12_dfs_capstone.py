"""
================================================================================
PRACTICAL 3 | MILESTONE 12 - Distributed File System and Telecom Capstone (Week 12)
================================================================================
System: Distributed 5G/6G Network Service Platform (Theme 1)

PART 1  "storage"   the distributed file system on its own
  [M12-a] ATOMIC WRITES   a replica dies mid-write -> the 2PC aborts, nothing half-written is visible;
                          a silently corrupted replica is detected by checksum and repaired
  [M12-b] WRITE PATH      latency by phase (allocate / pipeline / prepare / commit / complete) vs file size
                          and replication factor; what journal shipping to the standby costs
  [M12-c] READ PATH       ablation: random vs edge-aware placement, edge block cache, metadata cache,
                          adaptive replication (the proposed improvements, one at a time and together)
  [M12-d] FAULT TOLERANCE replication factor vs data loss; re-replication after a node failure;
                          NameNode failover WITH and WITHOUT the standby

PART 2  "capstone"  the Final Capstone Experiment of the brief (Section 5)
  Baseline vs Proposed, one factor at a time: nodes, users, request rate, network bandwidth, CPU capacity,
  memory, data volume, failure rate. Measured: latency/throughput/jitter, CPU/memory/bandwidth,
  availability/MTTR/failure rate, consistency/scalability/coordination overhead.

Run:
    python -m practical3_m11_m12.milestone12_dfs_capstone storage
    python -m practical3_m11_m12.milestone12_dfs_capstone capstone          # about 10-12 minutes
    python -m practical3_m11_m12.milestone12_dfs_capstone all
    python -m practical3_m11_m12.milestone12_dfs_capstone capstone --quick  # 2 levels per factor
================================================================================
"""

import sys
import os
import json
import time
import random
import shutil
import tempfile
import threading
import collections

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from common.cluster import Cluster
from common.rpc import RpcClient, NetConfig, NODE_TIER
from common.fault_tolerance import FailureDetector, Supervisor
from common.storage import DfsClient, DfsConfig, StorageController
from common.capstone import run_capstone, DEFAULTS, mean, pct

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
SEED = 12

SWEEPS = {
    "nodes":                 [3, 5, 7, 9],
    "users":                 [10, 50, 200, 1000],
    "rate_hz":               [30.0, 60.0, 120.0, 240.0],
    "bandwidth_cap_mbps":    [10, 50, 200, 1000],
    "cdr_kb":                [16, 64, 256, 1024],
    "cpu_scale":             [0.25, 0.5, 1.0, 2.0],
    "mem_scale":             [0.25, 0.5, 1.0, 2.0],
    "failures":              [0, 1, 2, 4],
}
PARAM_OF = {"nodes": "n_nodes"}


def log(tag, msg):
    print(f"[{tag}] {msg}")


class Lab:
    """A fresh cluster + NameNode on the elected leader, for the storage experiments."""

    def __init__(self, n_nodes=None, bandwidth_cap=None, ha=True, policy="edge_aware"):
        self.root = tempfile.mkdtemp(prefix="5g6g_m12_")
        self.cluster = Cluster(n_nodes=n_nodes, store_root=self.root)
        self.cluster.start_all()
        self.names = list(self.cluster.configs)
        self.net = NetConfig(bandwidth_cap_mbps=bandwidth_cap)
        self.ctl = StorageController(self.cluster, self.net, policy=policy)
        self.ha = ha
        self.sup = Supervisor(self.cluster, auto_restart=False)
        self.rpc = {n: RpcClient(*self.cluster.rpc_addr(n), timeout=5.0) for n in self.names}
        self.det = None

    def start_detector(self, on_failure=None, on_recovery=None):
        self.det = FailureDetector(self.cluster, interval=0.1, probe_timeout=0.15, misses_to_suspect=3,
                                   on_failure=on_failure, on_recovery=on_recovery)
        self.sup.detector = self.det
        self.det.start()

    def elect(self):
        if self.det is None:
            self.start_detector()
        self.sup.elect()
        self.ctl.sync_nn_leader(self.sup.leader, self.names, ha=self.ha)

    def client(self, home, **cfg):
        c = DfsConfig(**cfg)
        return DfsClient(self.cluster, home, c, self.net, lambda: self.ctl.nn_leader)

    def close(self):
        if self.det:
            self.det.stop()
        self.cluster.stop_all()
        shutil.rmtree(self.root, ignore_errors=True)


# =============================================================================
# [M12-a] Atomic writes, aborts, corruption
# =============================================================================

def experiment_atomicity():
    log("M12", "A. Atomic file creation: kill a replica mid-write, then silently corrupt a stored block ...")
    lab = Lab()
    try:
        lab.elect()
        rng = random.Random(SEED)
        data = rng.randbytes(256 * 1024)
        cli = lab.client("edge-1", policy="random", edge_cache=False, meta_ttl_s=0.0)
        good = cli.write("/cdr/healthy.bin", data)
        rd = cli.read("/cdr/healthy.bin", want_data=True)
        # --- abort: a replica is dead but the NameNode has not noticed yet ---
        lab.cluster.kill("edge-2")
        before = cli.stats.get("write_aborts", 0)
        results = []
        for i in range(10):
            results.append(cli.write(f"/cdr/during-failure-{i}.bin", rng.randbytes(64 * 1024)))
        aborts = cli.stats.get("write_aborts", 0) - before
        listing = lab.ctl.call(lab.ctl.nn_leader, "nn.listing", "/cdr/during-failure")
        staged_left = {}
        for n in lab.names:
            if n == "edge-2":
                continue
            staged_left[n] = len(lab.rpc[n].call("store.staged_blocks"))
        lab.cluster.restart("edge-2")
        # --- corruption ---
        loc = lab.ctl.call(lab.ctl.nn_leader, "nn.locate", "/cdr/healthy.bin", "edge-1")
        bid, victim = loc["blocks"][0]["id"], loc["blocks"][0]["nodes"][0]
        lab.rpc[victim].call("store.corrupt", bid)
        cli2 = lab.client("edge-1", policy="random", edge_cache=False, meta_ttl_s=0.0)
        r_bad = cli2.read("/cdr/healthy.bin", want_data=True)
        nodes_after = lab.ctl.call(lab.ctl.nn_leader, "nn.locate", "/cdr/healthy.bin", "edge-1")["blocks"][0]["nodes"]
        repair = lab.ctl.re_replicate()
        nodes_repaired = lab.ctl.call(lab.ctl.nn_leader, "nn.locate", "/cdr/healthy.bin", "edge-1")["blocks"][0]["nodes"]
        out = {
            "healthy_write": {"ok": good["ok"], "latency_ms": round(good["latency_ms"], 1),
                              "phases_ms": {k: round(v, 1) for k, v in good["phases"].items()},
                              "replicas_written": good["replicas_written"], "tiers_used": good["tiers_used"]},
            "read_back_identical": rd["ok"] and rd["data"] == data,
            "kill_replica_midwrite": {"files_attempted": 10, "files_committed": sum(r["ok"] for r in results),
                                      "aborted_2pc_rounds": aborts, "retries_used": sum(r["attempts"] - 1 for r in results),
                                      "visible_in_namespace": len(listing),
                                      "staged_blocks_left_on_survivors": staged_left,
                                      "any_partial_file_visible": len(listing) != sum(r["ok"] for r in results)},
            "silent_corruption": {"corrupted_block_on": victim,
                                  "read_still_correct": r_bad["ok"] and r_bad["data"] == data,
                                  "bad_replica_detected_and_failed_over": r_bad["bad_replicas"],
                                  "replicas_after_report": len(nodes_after), "replicas_after_repair": len(nodes_repaired),
                                  "repair": repair},
        }
        k = out["kill_replica_midwrite"]
        log("M12", f"  replica killed mid-write: {k['files_committed']}/10 files committed, {k['aborted_2pc_rounds']} 2PC rounds aborted "
                   f"and retried elsewhere, {sum(staged_left.values())} staged blocks left behind, partial files visible: {k['any_partial_file_visible']}")
        c = out["silent_corruption"]
        log("M12", f"  corrupted replica on {victim}: read still correct = {c['read_still_correct']}; replicas {len(nodes_after)+1} -> "
                   f"{c['replicas_after_report']} (bad one removed) -> {c['replicas_after_repair']} after repair ({repair['bytes_copied']} B copied)")
        return out
    finally:
        lab.close()


# =============================================================================
# [M12-b] Write path
# =============================================================================

def experiment_write_path():
    log("M12", "B. Write path: latency by phase vs size and replication factor; cost of the standby journal ...")
    rows = []
    rng = random.Random(SEED)
    for ha in (True, False):
        lab = Lab(ha=ha)
        try:
            lab.elect()
            cli = lab.client("edge-1", policy="edge_aware", edge_cache=False, meta_ttl_s=0.0)
            for size_kb in (16, 64, 256, 1024):
                for r in (1, 3):
                    if not ha and not (r == 3):
                        continue
                    phases = collections.defaultdict(list)
                    tot = []
                    for i in range(6):
                        res = cli.write(f"/bench/{size_kb}k-r{r}-ha{int(ha)}-{i}", rng.randbytes(size_kb * 1024), replication=r)
                        tot.append(res["latency_ms"])
                        for k, v in res["phases"].items():
                            phases[k].append(v)
                    row = {"standby_journal": ha, "size_kb": size_kb, "replication": r, "mean_total_ms": round(mean(tot), 1),
                           **{k: round(mean(v), 1) for k, v in phases.items()},
                           "throughput_mb_per_s": round(size_kb / 1024 / (mean(tot) / 1000), 2)}
                    rows.append(row)
                    log("M12", f"  journal {'on ' if ha else 'off'} {size_kb:5d} KiB r={r}: total {row['mean_total_ms']:7.1f} ms  "
                               f"(allocate {row['allocate_ms']}, pipeline {row['pipeline_ms']}, prepare {row['prepare_ms']}, "
                               f"commit {row['commit_ms']}, complete {row['complete_ms']})  {row['throughput_mb_per_s']} MB/s")
        finally:
            lab.close()
    return rows


# =============================================================================
# [M12-c] Read path ablation
# =============================================================================

ABLATION = [
    ("baseline: random placement, no caches",          dict(policy="random",     edge_cache=False, meta_ttl_s=0.0), False),
    ("+ edge-aware placement",                          dict(policy="edge_aware", edge_cache=False, meta_ttl_s=0.0), False),
    ("+ metadata cache only",                           dict(policy="random",     edge_cache=False, meta_ttl_s=5.0), False),
    ("+ edge block cache + metadata cache",             dict(policy="random",     edge_cache=True,  meta_ttl_s=5.0), False),
    ("+ adaptive replication (replica at the hot edge)", dict(policy="edge_aware", edge_cache=False, meta_ttl_s=5.0), True),
    ("PROPOSED (adopted): placement + edge cache + metadata cache", dict(policy="edge_aware", edge_cache=True, meta_ttl_s=5.0), False),
    ("all four incl. adaptive replication (rejected)", dict(policy="edge_aware", edge_cache=True,  meta_ttl_s=5.0), True),
]


def experiment_read_ablation(n_files=12, warm=80, measured=160, zipf=1.1):
    log("M12", f"C. Read path ablation: {n_files} x 64 KiB objects written from the cloud origin, Zipf reads from edge-1 ...")
    rows = []
    for label, cfg, adaptive in ABLATION:
        lab = Lab()
        try:
            lab.elect()
            rng = random.Random(SEED)
            origin = lab.client("cloud-1", policy=cfg["policy"], edge_cache=False, meta_ttl_s=0.0)
            paths = [f"/content/obj-{i:03d}" for i in range(n_files)]
            for p in paths:
                origin.write(p, rng.randbytes(64 * 1024))
            cli = lab.client("edge-1", **cfg)
            w = [1.0 / (i + 1) ** zipf for i in range(n_files)]
            rr = random.Random(SEED + 5)
            for _ in range(warm):
                cli.read(rr.choices(paths, w)[0])
            if adaptive:
                lab.ctl.adaptive_replication(read_threshold=3)
                cli.meta.clear()          # the cached locations are older than the new replicas: model the TTL having expired
            lat, served, failed = [], collections.Counter(), 0
            for _ in range(measured):
                res = cli.read(rr.choices(paths, w)[0])
                if res["ok"]:
                    lat.append(res["latency_ms"])
                    for k, v in res["served_from"].items():
                        served[k] += v
                else:
                    failed += 1
            tot = sum(served.values())
            far = sum(v for k, v in served.items() if k.rstrip("*") in ("core", "cloud", "ran"))
            local = served.get("edge-cache", 0) + sum(v for k, v in served.items() if k.endswith("*"))
            nn = lab.ctl.call(lab.ctl.nn_leader, "nn.stats")
            row = {"configuration": label, "mean_ms": round(mean(lat), 2), "p50_ms": round(pct(lat, .5), 2),
                   "p95_ms": round(pct(lat, .95), 2), "p99_ms": round(pct(lat, .99), 2),
                   "jitter_ms": round((sum((x - mean(lat)) ** 2 for x in lat) / len(lat)) ** .5, 2),
                   "reads": len(lat), "failed": failed, "served_at_edge_percent": round(100 * (tot - far) / tot, 1),
                   "served_on_this_node_percent": round(100 * local / tot, 1),
                   "bytes_from_core_or_cloud_mb": round(far * 64 / 1024, 2),
                   "namenode_lookups": nn.get("locate", 0), "meta_cache_hits": cli.stats.get("meta_hits", 0)}
            rows.append(row)
            log("M12", f"  {label:52s} mean {row['mean_ms']:6.2f} ms  p95 {row['p95_ms']:6.2f}  at edge {row['served_at_edge_percent']:5.1f}%  "
                       f"NameNode lookups {row['namenode_lookups']}")
        finally:
            lab.close()
    return rows


def experiment_placement_r1():
    log("M12", "C2. Placement alone, replication factor 1 (with 3 of 5 nodes holding every block, placement cannot matter) ...")
    rows = []
    for policy in ("random", "edge_aware"):
        lab = Lab(policy=policy)
        try:
            lab.elect()
            rng = random.Random(SEED)
            w = lab.client("edge-1", policy=policy, edge_cache=False, meta_ttl_s=0.0, replication=1)
            paths = []
            for i in range(30):
                p = f"/cdr/p-{i}"
                if w.write(p, rng.randbytes(64 * 1024), replication=1)["ok"]:
                    paths.append(p)
            r = lab.client("edge-1", policy=policy, edge_cache=False, meta_ttl_s=5.0)
            for p in paths:
                r.read(p)                                        # warm the metadata cache so only block distance is measured
            lat, served = [], collections.Counter()
            for p in paths * 3:
                res = r.read(p)
                lat.append(res["latency_ms"])
                for k, v in res["served_from"].items():
                    served[k.rstrip("*")] += v
            tot = sum(served.values())
            row = {"policy": policy, "files": len(paths), "mean_ms": round(mean(lat), 2), "p95_ms": round(pct(lat, .95), 2),
                   "served_by_tier_percent": {k: round(100 * v / tot, 1) for k, v in served.items()}}
            rows.append(row)
            log("M12", f"  {policy:10s}: mean {row['mean_ms']:6.2f} ms  p95 {row['p95_ms']:6.2f}  served by tier {row['served_by_tier_percent']}")
        finally:
            lab.close()
    return rows


# =============================================================================
# [M12-d] Fault tolerance of the storage layer
# =============================================================================

def _loss_for(r):
    lab = Lab(policy="random")
    try:
        lab.elect()
        rng = random.Random(SEED)
        cli = lab.client("edge-1", policy="random", edge_cache=False, meta_ttl_s=0.0, replication=r)
        files = []
        for i in range(24):
            p = f"/cdr/r{r}-{i}"
            res = cli.write(p, rng.randbytes(32 * 1024), replication=r)
            if res["ok"]:
                files.append(p)
        out = {"replication": r, "files": len(files)}
        for label, victims in (("one_node_down", ["core-1"]), ("two_nodes_down", ["core-1", "edge-2"])):
            for v in victims:
                if lab.cluster.is_process_alive(v):
                    lab.cluster.kill(v)
                    lab.ctl.call(lab.ctl.nn_leader, "nn.node_dead", v)
            reader = lab.client("edge-1", policy="random", edge_cache=False, meta_ttl_s=0.0)
            ok = sum(1 for p in files if reader.read(p)["ok"])
            out[label] = {"readable": ok, "unreadable": len(files) - ok}
        return out
    finally:
        lab.close()


def experiment_replication_vs_loss():
    log("M12", "D1. Replication factor vs data loss: 24 files, then 1 and 2 nodes killed ...")
    rows = [_loss_for(r) for r in (1, 2, 3)]
    for r in rows:
        log("M12", f"  r={r['replication']}: one node down -> {r['one_node_down']['unreadable']} of {r['files']} files unreadable; "
                   f"two nodes down -> {r['two_nodes_down']['unreadable']} unreadable")
    return rows


def experiment_re_replication():
    log("M12", "D2. Re-replication: kill a data node, restore the replication factor from the survivors ...")
    lab = Lab(policy="edge_aware")
    try:
        lab.elect()
        rng = random.Random(SEED)
        cli = lab.client("edge-1", policy="edge_aware", edge_cache=False, meta_ttl_s=0.0)
        for i in range(30):
            cli.write(f"/cdr/f{i}", rng.randbytes(64 * 1024))
        victim = "edge-1"
        lab.cluster.kill(victim)
        t0 = time.time()
        lab.ctl.call(lab.ctl.nn_leader, "nn.node_dead", victim)
        under = len(lab.ctl.call(lab.ctl.nn_leader, "nn.under_replicated"))
        rep = lab.ctl.re_replicate()
        t_restore = time.time() - t0
        under_after = len(lab.ctl.call(lab.ctl.nn_leader, "nn.under_replicated"))
        audit = lab.ctl.verify_all()
        reader = lab.client("edge-2", policy="edge_aware", edge_cache=False, meta_ttl_s=0.0)
        readable = sum(1 for i in range(30) if reader.read(f"/cdr/f{i}")["ok"])
        out = {"victim": victim, "files": 30, "blocks_under_replicated_after_crash": under, **rep,
               "seconds_until_full_replication": round(t_restore, 3), "under_replicated_after_repair": under_after,
               "files_readable_afterwards": readable, "audit": audit,
               "repair_throughput_mb_per_s": round(rep["bytes_copied"] / 1e6 / max(rep["seconds"], 1e-9), 2)}
        log("M12", f"  {under} blocks lost a copy -> {rep['blocks_repaired']} repaired, {rep['bytes_copied']/1e6:.2f} MB copied in "
                   f"{rep['seconds']} s; {readable}/30 files readable; under-replicated afterwards: {under_after}")
        return out
    finally:
        lab.close()


def experiment_namenode_failover():
    log("M12", "D3. NameNode failover: kill the leader (cloud-1) while clients read and write, with and without the standby journal ...")
    rows = []
    for ha in (True, False):
        lab = Lab(ha=ha)
        try:
            state = {"crash": None, "detected": None, "restored": None}

            def on_failure(name, kind):
                if kind != "crash" or name != lab.sup.leader:
                    return
                state["detected"] = time.time()
                alive = [n for n in lab.names if n != name]
                lab.sup.elect(among=alive)
                lab.ctl.sync_nn_leader(lab.sup.leader, alive, ha=ha)
                state["restored"] = time.time()
                state["new_leader"] = lab.sup.leader
            lab.start_detector(on_failure=on_failure)
            lab.elect()
            rng = random.Random(SEED)
            cli = lab.client("edge-1", policy="edge_aware", edge_cache=False, meta_ttl_s=0.0)
            for i in range(12):
                cli.write(f"/cdr/pre-{i}", rng.randbytes(32 * 1024))
            recs, stop = [], threading.Event()

            def traffic():
                i = 0
                while not stop.is_set():
                    t = time.time()
                    if i % 3 == 0:
                        res = cli.write(f"/cdr/post-{ha}-{i}", rng.randbytes(16 * 1024))
                    else:
                        res = cli.read(f"/cdr/pre-{i % 12}")
                    recs.append((t, res["ok"], "write" if i % 3 == 0 else "read", res.get("error"), res["latency_ms"]))
                    i += 1
                    time.sleep(0.05)
            th = threading.Thread(target=traffic)
            th.start()
            time.sleep(1.0)
            state["crash"] = time.time()
            lab.cluster.kill("cloud-1")
            time.sleep(5.0)
            stop.set()
            th.join()
            after = [r for r in recs if r[0] >= state["crash"]]
            fails = [r for r in after if not r[1]]
            first_fail = min((r[0] for r in fails), default=None)
            ok_after = [r[0] for r in after if r[1] and (first_fail is None or r[0] > first_fail)]
            files_after = len(lab.ctl.call(lab.ctl.nn_leader, "nn.listing", "/cdr/pre-"))
            reads_ok = sum(1 for r in after if r[2] == "read" and r[1])
            reads_all = sum(1 for r in after if r[2] == "read")
            row = {"standby_journal": ha, "crash_to_detection_s": round(state["detected"] - state["crash"], 3) if state["detected"] else None,
                   "crash_to_namenode_restored_s": round(state["restored"] - state["crash"], 3) if state["restored"] else None,
                   "new_leader": state.get("new_leader"), "requests_after_crash": len(after), "failed_after_crash": len(fails),
                   "failed_reads": reads_all - reads_ok, "reads_after_crash": reads_all,
                   "max_request_latency_after_crash_ms": round(max((r[4] for r in after), default=0), 1),
                   "median_request_latency_before_crash_ms": round(pct([r[4] for r in recs if r[0] < state["crash"]], .5), 1),
                   "pre_crash_files_still_in_namespace": files_after, "pre_crash_files": 12,
                   "errors": dict(collections.Counter(r[3] for r in fails))}
            rows.append(row)
            log("M12", f"  standby journal {'ON ' if ha else 'OFF'}: leader lost -> new leader {row['new_leader']} after "
                       f"{row['crash_to_namenode_restored_s']} s; slowest request during failover {row['max_request_latency_after_crash_ms']} ms; "
                       f"namespace after failover: {files_after}/12 files; failed reads {row['failed_reads']}/{row['reads_after_crash']}")
        finally:
            lab.close()
    return rows


# =============================================================================
# PART 2: the Final Capstone Experiment
# =============================================================================

def run_sweeps(quick=False, only=None):
    rows = []
    path = os.path.join(RESULTS_DIR, "milestone12_capstone_runs.json")
    for factor, levels in SWEEPS.items():
        if only and factor not in only:
            continue
        lv = [levels[0], levels[-1]] if quick else levels
        for level in lv:
            for system in ("baseline", "proposed"):
                kw = {PARAM_OF.get(factor, factor): level}
                dur = 8.0 if factor == "failures" else 6.0
                t0 = time.time()
                try:
                    r = run_capstone(system, duration_s=dur, **kw)
                except Exception as e:                        # one bad run must not lose the others
                    log("M12", f"  {factor}={level} {system}: RUN FAILED {type(e).__name__}: {e}")
                    continue
                r["factor"], r["level"] = factor, level
                rows.append(r)
                log("M12", f"  {factor:20s}={str(level):6s} {system:8s} ok {r['request_availability']*100:6.2f}%  "
                           f"{r['throughput_ops_per_s']:7.1f} ops/s  mean {r['mean_latency_ms']} ms  p95 {r['p95_latency_ms']} ms  "
                           f"edge-served {r['edge_served_block_fraction']*100:5.1f}%  MTTR {r['mttr_s']}  ({time.time()-t0:.0f}s)")
                with open(path, "w") as f:
                    json.dump(rows, f, default=str)
    return rows


def run_default_pair():
    log("M12", "E0. Default operating point, baseline vs proposed (the headline comparison) ...")
    out = {s: run_capstone(s, duration_s=8.0) for s in ("baseline", "proposed")}
    for s, r in out.items():
        log("M12", f"  {s:8s}: {r['throughput_ops_per_s']} ops/s, mean {r['mean_latency_ms']} ms, p95 {r['p95_latency_ms']} ms, "
                   f"content read mean {r['by_class']['content_read']['mean_ms']} ms, edge-served {r['edge_served_block_fraction']*100:.1f}%")
    return out


def storage_part():
    return {"atomicity": experiment_atomicity(), "write_path": experiment_write_path(),
            "read_ablation": experiment_read_ablation(), "placement_r1": experiment_placement_r1(), "replication_vs_loss": experiment_replication_vs_loss(),
            "re_replication": experiment_re_replication(), "namenode_failover": experiment_namenode_failover()}


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    quick = "--quick" in sys.argv
    only = [a.split("=")[1].split(",") for a in sys.argv if a.startswith("--only=")]
    only = only[0] if only else None
    if part in ("storage", "all"):
        out = storage_part()
        out["parameters"] = {"seed": SEED, "block_size_kib": 64, "replication": 3, "simulated_rtt_ms": {"edge": 2, "ran": 5, "core": 10, "cloud": 25}}
        with open(os.path.join(RESULTS_DIR, "milestone12_storage.json"), "w") as f:
            json.dump(out, f, indent=2, default=str)
        log("M12", "Storage results saved.")
    if part in ("capstone", "all"):
        pair = run_default_pair()
        sweeps = run_sweeps(quick=quick, only=only)
        out = {"parameters": {"defaults": DEFAULTS, "sweeps": SWEEPS, "seed": SEED, "quick": quick}, "headline": pair, "runs": sweeps}
        with open(os.path.join(RESULTS_DIR, "milestone12_capstone.json"), "w") as f:
            json.dump(out, f, indent=2, default=str)
        log("M12", "Capstone results saved.")
    log("M12", "MILESTONE 12 COMPLETE.")


if __name__ == "__main__":
    main()
