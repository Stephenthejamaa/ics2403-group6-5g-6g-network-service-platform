"""
================================================================================
PRACTICAL 3 | MILESTONE 11 - RPC and Distributed Shared Memory (Week 11)
================================================================================
System: Distributed 5G/6G Network Service Platform (Theme 1)

BASELINE  = the Milestone 1 transport (a new TCP connection and a hand-built JSON dictionary for every
            message) and a DSM with NO caching (every read and write goes to the page's home node).
PROPOSED  = the RPC layer (client stub -> network -> server stub, persistent connections, batching,
            at-most-once call semantics) and a write-invalidate DSM with a lock-free atomic operation.

  [M11-a] STUBS         the client calls remote functions like local ones; errors travel back; what is on the wire
  [M11-b] COMMUNICATION latency / throughput / bytes per call for six transports and four payload sizes
  [M11-c] CALL SEMANTICS maybe / at-least-once / at-most-once when requests or replies are lost
  [M11-d] FAILURE       what a caller sees when the server is down, and after it restarts
  [M11-e] DSM PROTOCOLS no cache / write-invalidate / write-update: speed, messages, stale reads
  [M11-f] FALSE SHARING page size versus throughput
  [M11-g] SYNCHRONISATION lost updates without a lock, with a lock, and with the atomic operation

Run:
    python -m practical3_m11_m12.milestone11_rpc_dsm
================================================================================
"""

import sys
import os
import json
import time
import random
import tempfile
import threading
import statistics
import socket
import zlib
import faulthandler
import signal
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import http.client
import multiprocessing

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from common.cluster import Cluster
from common.communication import send_message
from common.rpc import (RpcClient, RpcError, RpcTimeout, RpcUnavailable, RpcRemoteError, LinkModel,
                        encode_frame, stats_reset, stats_snapshot)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

SEED = 11
PAYLOADS = [64, 1024, 16384, 131072]
SEQ_CALLS = {64: 200, 1024: 200, 16384: 120, 131072: 40}
CONC_THREADS, CONC_CALLS = 8, {64: 25, 1024: 25, 16384: 15, 131072: 5}
BATCH = 10
REST_PORT = 9501
SEMANTICS_CALLS, LOSS_RATES = 300, (0.0, 0.1, 0.3)
NODES = ["edge-1", "edge-2", "ran-1", "core-1", "cloud-1"]
DSM_OPS, DSM_KEYS, READ_RATIOS = 100, 40, (0.5, 0.9, 0.99)
STALE_SECONDS = 3.0
FS_ITERS, FS_PAGE_SIZES = 120, (1, 2, 8, 64)
SYNC_WORKERS, SYNC_INCS = 4, 40
LINKS = {"edge->core (10 ms RTT, 150 Mbps)": LinkModel(10.0, 150.0), "edge->cloud (25 ms RTT, 150 Mbps)": LinkModel(25.0, 150.0)}


def log(tag, msg):
    print(f"[{tag}] {msg}")


def pct(values, q):
    v = sorted(values)
    return v[int(q * (len(v) - 1))] if v else None


def mean(values):
    return sum(values) / len(values) if values else None


def payload_of(n):
    return random.Random(SEED + n).randbytes(n // 2).hex()          # incompressible-ish text of exactly n characters


def rpc(cluster, node, **kw):
    kw.setdefault("timeout", 5.0)
    return RpcClient(*cluster.rpc_addr(node), **kw)


# =============================================================================
# REST comparator: stdlib HTTP/1.1 server with keep-alive in its own OS process
# =============================================================================

class _RestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    store = {}

    def setup(self):
        super().setup()
        # Without TCP_NODELAY, Nagle's algorithm + delayed ACKs add ~40 ms to every keep-alive reply because the
        # headers and the body are written separately (found in the first run: see the engineering log).
        self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def do_PUT(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        _RestHandler.store[self.path] = json.loads(body)
        out = b'{"status":"ok","applied":true}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


def _rest_server():
    ThreadingHTTPServer(("127.0.0.1", REST_PORT), _RestHandler).serve_forever()


class RestClient:
    def __init__(self):
        self._tls = threading.local()
        self.bytes_out = self.bytes_in = self.calls = 0
        self._lock = threading.Lock()

    def put(self, key, value):
        c = getattr(self._tls, "c", None)
        if c is None:
            c = self._tls.c = http.client.HTTPConnection("127.0.0.1", REST_PORT, timeout=5)
        body = json.dumps({"value": value, "version": 1}).encode()
        c.request("PUT", f"/kv/{key}", body=body, headers={"Content-Type": "application/json"})
        r = c.getresponse()
        data = r.read()
        with self._lock:                                   # approximate request-line + header sizes (as sent by http.client)
            self.bytes_out += len(body) + 150
            self.bytes_in += len(data) + 130
            self.calls += 1
        return json.loads(data)


# =============================================================================
# [M11-a] Stubs
# =============================================================================

def experiment_stubs(cluster):
    log("M11", "A. Stubs: calling remote code as if it were local ...")
    c = rpc(cluster, "core-1")
    echo, kv = c.proxy("echo"), c.proxy("kv")
    local = (lambda a, b: a + b)(20, 22)
    remote = echo.add(20, 22)                                # looks exactly like a local call
    put = kv.put("imsi-00042", {"plan": "gold", "data_mb": 500}, 1)
    got = kv.get("imsi-00042")
    try:
        echo.fail("subscriber not found")
        err = None
    except RpcRemoteError as e:
        err = {"exception_type": e.etype, "message": e.message}
    try:
        c.call("echo.no_such_method")
        missing = None
    except RpcRemoteError as e:
        missing = {"exception_type": e.etype, "message": e.message}
    req = {"id": 1, "cid": "demo", "m": "kv.put", "a": ["imsi-00042", {"plan": "gold", "data_mb": 500}, 1], "k": {},
           "sem": "amo"}
    wire = len(encode_frame(req))
    st = c.snapshot()
    out = {"local_result": local, "remote_result": remote, "same_result": local == remote,
           "put_reply": put, "get_reply": got, "remote_exception_propagated": err, "unknown_method_error": missing,
           "example_request_json": json.dumps(req), "example_request_wire_bytes": wire,
           "payload_bytes_in_example": len(json.dumps(req["a"])), "frame_header_bytes": 5,
           "marshal_us_per_call": round(st["marshal_s"] / max(1, st["attempts"]) * 1e6, 1)}
    log("M11", f"  local call = {local}, remote call = {remote}; remote ValueError arrived as {err['exception_type']}; "
               f"example request is {wire} bytes on the wire (5-byte frame header); marshalling {out['marshal_us_per_call']} us/call")
    return out


# =============================================================================
# [M11-b] Communication benchmark
# =============================================================================

def _measure(op, n_seq, n_conc, threads):
    lat = []
    t0 = time.perf_counter()
    for i in range(n_seq):
        t = time.perf_counter()
        op(i)
        lat.append((time.perf_counter() - t) * 1000)
    seq_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=threads) as pool:
        list(pool.map(lambda i: op(i + 100000), range(threads * n_conc)))
    conc_s = time.perf_counter() - t0
    return lat, n_seq / seq_s, threads * n_conc / conc_s


def experiment_communication(cluster):
    log("M11", "B. Communication: six transports x four payload sizes (calls store a value on core-1 / the REST process) ...")
    host, port = cluster.addr("core-1")
    rest = RestClient()
    rows = []
    for size in PAYLOADS:
        val = payload_of(size)
        n_seq, n_conc = SEQ_CALLS[size], CONC_CALLS[size]
        ver = [0]
        vlock = threading.Lock()

        def nextv():
            with vlock:
                ver[0] += 1
                return ver[0]

        transports = {}
        # 1. BASELINE: the Milestone 1 transport (new TCP connection per message, plain dictionary)
        m1_bytes = [0, 0]

        def raw(i):
            msg = {"type": "kv_put", "key": f"k{size}", "value": val, "version": nextv()}
            rep = send_message(host, port, msg)
            rep.pop("_rtt_ms", None)
            m1_bytes[0] += 4 + len(json.dumps(msg))
            m1_bytes[1] += 4 + len(json.dumps(rep))
        transports["M1 raw transport (baseline)"] = (raw, lambda: (m1_bytes[0], m1_bytes[1]), True, 1)
        # 2-4. RPC variants
        for label, kw in (("RPC, new connection per call", dict(pooled=False)),
                          ("RPC, persistent connection", dict(pooled=True)),
                          ("RPC, persistent + zlib codec", dict(pooled=True, codec="zjson"))):
            cl = rpc(cluster, "core-1", **kw)
            transports[label] = ((lambda cl: lambda i: cl.call("kv.put", f"k{size}", val, nextv()))(cl),
                                 (lambda cl: lambda: (cl.snapshot().get("bytes_out", 0), cl.snapshot().get("bytes_in", 0)))(cl),
                                 not kw.get("pooled", True), 1)
        # 5. RPC batching: BATCH calls in one frame (reported per call)
        cb = rpc(cluster, "core-1", pooled=True)
        transports[f"RPC, persistent + batch of {BATCH}"] = (
            lambda i: cb.call_batch([("kv.put", [f"k{size}", val, nextv()], {}) for _ in range(BATCH)]),
            lambda: (cb.snapshot().get("bytes_out", 0), cb.snapshot().get("bytes_in", 0)), False, BATCH)
        # 6. REST over HTTP/1.1 keep-alive
        transports["REST/HTTP (keep-alive)"] = (lambda i: rest.put(f"k{size}", val), lambda: (rest.bytes_out, rest.bytes_in), False, 1)

        for label, (op, bytes_fn, new_conn, per) in transports.items():
            op(0)                                                   # warm-up (and opens the pooled connection)
            b0 = bytes_fn()
            n_s = max(10, n_seq // per)
            lat, thr_seq, thr_conc = _measure(op, n_s, max(2, n_conc // per), CONC_THREADS)
            calls_done = (n_s + CONC_THREADS * max(2, n_conc // per)) * per
            b1 = bytes_fn()
            per_call_ms = [x / per for x in lat]
            wire = ((b1[0] - b0[0]) + (b1[1] - b0[1])) / calls_done
            row = {"transport": label, "payload_bytes": size, "mean_latency_ms": round(mean(per_call_ms), 4),
                   "p50_latency_ms": round(pct(per_call_ms, .5), 4), "p95_latency_ms": round(pct(per_call_ms, .95), 4),
                   "p99_latency_ms": round(pct(per_call_ms, .99), 4),
                   "jitter_ms": round(statistics.pstdev(per_call_ms), 4),
                   "throughput_seq_calls_per_s": round(thr_seq * per, 1),
                   "throughput_8threads_calls_per_s": round(thr_conc * per, 1),
                   "wire_bytes_per_call": round(wire, 1), "overhead_bytes_per_call": round(wire - size, 1),
                   "overhead_percent": round(100 * (wire - size) / wire, 2), "round_trips_per_call": round(1 / per, 3),
                   "new_connection_per_call": new_conn}
            for lname, link in LINKS.items():                       # projected latency under a simulated tier link
                extra = link.delay_s(wire) + (link.rtt_ms / 1000 if new_conn else 0.0)
                key = "projected_ms_" + lname.split(" ")[0].replace("->", "_to_")
                row[key] = round(mean(per_call_ms) + (extra * 1000) / per, 3) if per == 1 else \
                    round(mean(per_call_ms) + (link.delay_s(wire * per) * 1000) / per, 3)
            rows.append(row)
        for t in transports.values():
            pass
        sel = [r for r in rows if r["payload_bytes"] == size]
        log("M11", f"  payload {size:6d} B: " + " | ".join(
            f"{r['transport'].split(',')[0][:11]}{'+' + r['transport'].split(',')[1][1:8] if ',' in r['transport'] else ''}"
            f" {r['mean_latency_ms']:.3f} ms {r['throughput_seq_calls_per_s']:.0f}/s {r['wire_bytes_per_call']:.0f} B" for r in sel[:6]))
    return rows


# =============================================================================
# [M11-c] Call semantics under message loss
# =============================================================================

def experiment_semantics(cluster):
    log("M11", f"C. Call semantics: {SEMANTICS_CALLS} non-idempotent counter increments while the server loses messages ...")
    ctl = rpc(cluster, "core-1")
    rows = []
    for fault in ("reply_lost", "request_lost"):
        for p in LOSS_RATES:
            for sem in ("maybe", "at_least_once", "at_most_once"):
                ctl.call("counter.reset")
                ctl.call("rpcctl.reset_counters")
                ctl.call("rpcctl.faults", p if fault == "request_lost" else 0.0, p if fault == "reply_lost" else 0.0)
                cl = rpc(cluster, "core-1", semantics=sem, timeout=0.5, retries=4, backoff_s=0.002)
                ok = fail = 0
                lat = []
                for i in range(SEMANTICS_CALLS):
                    t = time.perf_counter()
                    try:
                        cl.call("counter.inc", "c", 1)
                        ok += 1
                    except RpcError:
                        fail += 1
                    lat.append((time.perf_counter() - t) * 1000)
                ctl.call("rpcctl.faults", 0.0, 0.0)
                applied = ctl.call("counter.get", "c")
                sc = ctl.call("rpcctl.counters")
                st = cl.snapshot()
                cl.close()
                rows.append({"fault": fault, "loss_rate": p, "semantics": sem, "calls": SEMANTICS_CALLS,
                             "client_succeeded": ok, "client_failed": fail, "server_applied_increments": applied,
                             "error_vs_intended": applied - SEMANTICS_CALLS,
                             "duplicate_executions": max(0, applied - SEMANTICS_CALLS) if sem == "at_least_once" else
                                                     max(0, applied - ok - (fail if fault == "reply_lost" else 0)),
                             "ghost_executions": max(0, applied - ok),
                             "client_retries": st.get("retries", 0), "server_dedup_replays": sc.get("dedup_hits", 0),
                             "server_requests_received": sc.get("requests", 0),
                             "mean_latency_ms": round(mean(lat), 3), "p99_latency_ms": round(pct(lat, .99), 3),
                             "exactly_once_effect": applied == SEMANTICS_CALLS})
                if p == 0.3:
                    r = rows[-1]
                    log("M11", f"  {fault:12s} loss 30%  {sem:13s}: client ok {r['client_succeeded']:3d}/{SEMANTICS_CALLS}  "
                               f"server applied {applied:3d} (intended {SEMANTICS_CALLS})  retries {r['client_retries']:3d}  "
                               f"dedup replays {r['server_dedup_replays']}")
    return rows


# =============================================================================
# [M11-d] Failure behaviour of RPC
# =============================================================================

def experiment_failure(cluster):
    log("M11", "D. RPC failure behaviour: crash edge-2, call it, restart it, call again ...")
    cl = rpc(cluster, "edge-2", timeout=0.3, retries=2, backoff_s=0.02)
    before = cl.call("echo.add", 1, 1)                      # opens the pooled connection
    cluster.kill("edge-2")
    t = time.perf_counter()
    try:
        cl.call("echo.add", 1, 1)
        kind = "no error"
    except RpcError as e:
        kind = type(e).__name__
    t_fail = (time.perf_counter() - t) * 1000
    backup = rpc(cluster, "edge-1", timeout=0.3, retries=0)

    def failover(calls):
        for c in calls:
            try:
                return c.call("echo.add", 1, 1)
            except RpcError:
                continue
        raise RpcError("all replicas failed")
    t = time.perf_counter()
    fo = failover([cl, backup])
    t_fo = (time.perf_counter() - t) * 1000
    cluster.restart("edge-2")
    t = time.perf_counter()
    try:
        after = cl.call("echo.add", 1, 1)
    except RpcError:
        after = None
    t_after = (time.perf_counter() - t) * 1000
    out = {"before_crash": before, "error_after_crash": kind, "time_to_error_ms": round(t_fail, 1),
           "failover_result": fo, "failover_total_ms": round(t_fo, 1), "after_restart_result": after,
           "first_call_after_restart_ms": round(t_after, 1),
           "client_timeout_s": 0.3, "client_retries": 2}
    log("M11", f"  crashed server -> {kind} after {t_fail:.0f} ms (3 attempts); failover to a replica answered after "
               f"{t_fo:.0f} ms; after restart the stub reconnected by itself (result {after}, {t_after:.0f} ms)")
    return out


# =============================================================================
# DSM helpers
# =============================================================================

def dsm_configure(cluster, mode, page_size):
    for n in NODES:
        rpc(cluster, n).call("dsm.configure", mode, page_size)


def dsm_stats(cluster):
    return {n: rpc(cluster, n).call("dsm.stats") for n in NODES}


def experiment_dsm_protocols(cluster):
    log("M11", f"E. DSM protocols: 5 nodes x {DSM_OPS} ops each, {DSM_KEYS} shared objects, with simulated tier distances ...")
    rows = []
    for ratio in READ_RATIOS:
        for mode in ("none", "invalidate", "update"):
            dsm_configure(cluster, mode, 8)
            clients = {n: rpc(cluster, n) for n in NODES}
            for k in range(DSM_KEYS):
                clients["edge-1"].call("dsm.write", f"obj:{k}", 0)
            stats0 = dsm_stats(cluster)
            rlat, wlat = [], []
            lock = threading.Lock()

            def worker(n):
                rng = random.Random(SEED + zlib.crc32(n.encode()) % 1000)   # deterministic per node
                for i in range(DSM_OPS):
                    key = f"obj:{rng.randrange(DSM_KEYS)}"
                    t = time.perf_counter()
                    if rng.random() < ratio:
                        clients[n].call("dsm.read", key)
                        d = (time.perf_counter() - t) * 1000
                        with lock:
                            rlat.append(d)
                    else:
                        clients[n].call("dsm.write", key, i)
                        d = (time.perf_counter() - t) * 1000
                        with lock:
                            wlat.append(d)
            t0 = time.perf_counter()
            ths = [threading.Thread(target=worker, args=(n,)) for n in NODES]
            [t.start() for t in ths]
            [t.join() for t in ths]
            wall = time.perf_counter() - t0
            time.sleep(0.3)                                        # let asynchronous updates drain before counting
            stats1 = dsm_stats(cluster)
            delta = lambda k: sum(stats1[n].get(k, 0) - stats0[n].get(k, 0) for n in NODES)
            reads, hits = delta("reads"), delta("read_hits")
            total_ops = len(rlat) + len(wlat)
            row = {"read_ratio": ratio, "mode": mode, "ops": total_ops, "wall_s": round(wall, 3),
                   "throughput_ops_per_s": round(total_ops / wall, 1),
                   "mean_read_ms": round(mean(rlat), 3) if rlat else None, "p95_read_ms": round(pct(rlat, .95), 3) if rlat else None,
                   "mean_write_ms": round(mean(wlat), 3) if wlat else None, "p95_write_ms": round(pct(wlat, .95), 3) if wlat else None,
                   "cache_hit_rate": round(hits / reads, 4) if reads else 0.0,
                   "internode_messages": delta("msgs_sent"), "internode_messages_per_op": round(delta("msgs_sent") / total_ops, 3),
                   "invalidations_sent": delta("invalidations_sent"), "updates_sent": delta("updates_sent")}
            rows.append(row)
            log("M11", f"  {int(ratio*100):3d}% reads  {mode:10s}: {row['throughput_ops_per_s']:7.1f} ops/s  read {row['mean_read_ms']} ms  "
                       f"write {row['mean_write_ms']} ms  hit rate {row['cache_hit_rate']*100:5.1f}%  messages/op {row['internode_messages_per_op']}")
    return rows


def experiment_staleness(cluster):
    log("M11", f"E2. Consistency: one writer counts upward for {STALE_SECONDS:.0f} s while 4 readers on other nodes read the same object ...")
    rows = []
    for mode in ("none", "invalidate", "update"):
        dsm_configure(cluster, mode, 8)
        w = rpc(cluster, "edge-1")
        readers = {n: rpc(cluster, n) for n in NODES if n != "edge-1"}
        w.call("dsm.write", "obj:0", 0)
        for n in readers:
            readers[n].call("dsm.read", "obj:0")                   # everyone caches it
        acked = [0]
        stop = threading.Event()
        res = {"reads": 0, "stale": 0, "max_lag": 0}
        lock = threading.Lock()

        def writer():
            v = 0
            while not stop.is_set():
                v += 1
                w.call("dsm.write", "obj:0", v)
                acked[0] = v                                       # the write is acknowledged: from now on it MUST be visible

        def reader(n):
            while not stop.is_set():
                floor = acked[0]
                r = readers[n].call("dsm.read", "obj:0")
                with lock:
                    res["reads"] += 1
                    if r["value"] < floor:
                        res["stale"] += 1
                        res["max_lag"] = max(res["max_lag"], floor - r["value"])
        ths = [threading.Thread(target=writer)] + [threading.Thread(target=reader, args=(n,)) for n in readers]
        [t.start() for t in ths]
        time.sleep(STALE_SECONDS)
        stop.set()
        [t.join() for t in ths]
        t_end = time.perf_counter()
        final = acked[0]
        converged_ms = None
        while time.perf_counter() - t_end < 2.0:                   # how long until every copy shows the last value?
            if all(readers[n].call("dsm.read", "obj:0")["value"] == final for n in readers):
                converged_ms = round((time.perf_counter() - t_end) * 1000, 1)
                break
            time.sleep(0.005)
        rows.append({"mode": mode, "writes": final, "reads": res["reads"], "stale_reads": res["stale"],
                     "stale_read_rate": round(res["stale"] / max(1, res["reads"]), 4), "max_versions_behind": res["max_lag"],
                     "converged_after_ms": converged_ms})
        log("M11", f"  {mode:10s}: {final:4d} writes, {res['reads']:5d} reads, {res['stale']:4d} stale "
                   f"({100*res['stale']/max(1,res['reads']):.2f}%), worst lag {res['max_lag']} versions, all copies equal after {converged_ms} ms")
    return rows


def experiment_false_sharing(cluster):
    log("M11", f"F. False sharing: node A only READS object 0; node B only WRITES object 1; page size varied ({FS_ITERS} ops each) ...")
    rows = []
    blob = "x" * 256
    for ps in FS_PAGE_SIZES:
        dsm_configure(cluster, "invalidate", ps)
        a, b = rpc(cluster, "edge-1"), rpc(cluster, "edge-2")
        for k in range(max(ps, 2)):
            a.call("dsm.write", f"obj:{k}", blob)
        a.call("dsm.read", "obj:0")                                # A caches the page holding object 0
        s0 = dsm_stats(cluster)
        lat = []

        stop = threading.Event()

        def reader():                                              # A keeps reading until B has finished writing
            while not stop.is_set():
                t = time.perf_counter()
                a.call("dsm.read", "obj:0")
                lat.append((time.perf_counter() - t) * 1000)
                time.sleep(0.001)

        def writer():
            for i in range(FS_ITERS):
                b.call("dsm.write", "obj:1", blob + str(i))
            stop.set()
        t0 = time.perf_counter()
        ths = [threading.Thread(target=reader), threading.Thread(target=writer)]
        [t.start() for t in ths]
        [t.join() for t in ths]
        wall = time.perf_counter() - t0
        s1 = dsm_stats(cluster)
        d = lambda k: sum(s1[n].get(k, 0) - s0[n].get(k, 0) for n in NODES)
        same_page = a.call("dsm.page_of", "obj:0") == a.call("dsm.page_of", "obj:1")
        row = {"page_size_keys": ps, "objects_share_a_page": same_page, "wall_s": round(wall, 3),
               "reader_mean_ms": round(mean(lat), 3), "reader_p95_ms": round(pct(lat, .95), 3), "reader_ops": len(lat), "read_misses_on_A": d("read_misses"),
               "read_hits_on_A": d("read_hits"), "invalidations_sent": d("invalidations_sent"),
               "pages_transferred": d("pages_served"), "internode_messages": d("msgs_sent")}
        rows.append(row)
        log("M11", f"  page = {ps:2d} keys  same page: {str(same_page):5s}  A's mean read {row['reader_mean_ms']:6.3f} ms  "
                   f"A's misses {row['read_misses_on_A']:3d}  invalidations {row['invalidations_sent']:3d}  messages {row['internode_messages']}")
    return rows


def experiment_synchronisation(cluster):
    log("M11", f"G. Synchronisation: {SYNC_WORKERS} nodes each add 1 to one shared counter {SYNC_INCS} times (expected {SYNC_WORKERS*SYNC_INCS}) ...")
    rows = []
    workers = ["edge-1", "edge-2", "ran-1", "core-1"][:SYNC_WORKERS]
    for method in ("no synchronisation (read then write)", "distributed lock (acquire, read, write, release)",
                   "atomic fetch_add at the home (1 RPC)"):
        dsm_configure(cluster, "invalidate", 8)
        rpc(cluster, "edge-1").call("dsm.write", "obj:7", 0)
        clients = {n: rpc(cluster, n) for n in workers}
        s0 = dsm_stats(cluster)

        def run(n):
            cl = clients[n]
            for i in range(SYNC_INCS):
                if method.startswith("no"):
                    v = cl.call("dsm.read", "obj:7")["value"]
                    cl.call("dsm.write", "obj:7", v + 1)
                elif method.startswith("distributed"):
                    cl.call("dsm.acquire", "ctr", n, 20.0)
                    v = cl.call("dsm.read", "obj:7")["value"]
                    cl.call("dsm.write", "obj:7", v + 1)
                    cl.call("dsm.release", "ctr", n)
                else:
                    cl.call("dsm.fetch_add", "obj:7", 1)
        t0 = time.perf_counter()
        ths = [threading.Thread(target=run, args=(n,)) for n in workers]
        [t.start() for t in ths]
        [t.join() for t in ths]
        wall = time.perf_counter() - t0
        home = rpc(cluster, "edge-1").call("dsm.home_of", "obj:7")
        final = rpc(cluster, home).call("dsm.h_read", "obj:7")["value"]          # the master copy at the page's home
        s1 = dsm_stats(cluster)
        expected = SYNC_WORKERS * SYNC_INCS
        msgs = sum(s1[n].get("msgs_sent", 0) - s0[n].get("msgs_sent", 0) for n in NODES)
        rows.append({"method": method, "expected_final": expected, "final_value": final, "lost_updates": expected - final,
                     "wall_s": round(wall, 3), "ms_per_increment": round(wall * 1000 / SYNC_INCS, 2),
                     "internode_messages": msgs, "internode_messages_per_increment": round(msgs / expected, 2)})
        r = rows[-1]
        log("M11", f"  {method:48s}: final {final:3d}/{expected}  lost {r['lost_updates']:3d}  {wall:6.2f} s  "
                   f"messages/increment {r['internode_messages_per_increment']}")
    return rows


# =============================================================================

def summarise(comm, sem, dsm, sync):
    def pick(size, label):
        return next(r for r in comm if r["payload_bytes"] == size and r["transport"].startswith(label))
    base, pooled, batch = pick(1024, "M1 raw"), pick(1024, "RPC, persistent connection"), pick(1024, "RPC, persistent + batch")
    amo = next(r for r in sem if r["fault"] == "reply_lost" and r["loss_rate"] == 0.3 and r["semantics"] == "at_most_once")
    alo = next(r for r in sem if r["fault"] == "reply_lost" and r["loss_rate"] == 0.3 and r["semantics"] == "at_least_once")
    d_none = next(r for r in dsm if r["read_ratio"] == 0.99 and r["mode"] == "none")
    d_inv = next(r for r in dsm if r["read_ratio"] == 0.99 and r["mode"] == "invalidate")
    lock = next(r for r in sync if r["method"].startswith("distributed"))
    atom = next(r for r in sync if r["method"].startswith("atomic"))
    return {
        "latency_1KiB_ms": {"baseline_M1": base["mean_latency_ms"], "rpc_persistent": pooled["mean_latency_ms"],
                            "speedup": round(base["mean_latency_ms"] / pooled["mean_latency_ms"], 2)},
        "throughput_1KiB_8_threads": {"baseline_M1": base["throughput_8threads_calls_per_s"],
                                      "rpc_persistent": pooled["throughput_8threads_calls_per_s"],
                                      "rpc_batch": batch["throughput_8threads_calls_per_s"]},
        "at_least_once_overcount_at_30pct_reply_loss": alo["error_vs_intended"],
        "at_most_once_error_at_30pct_reply_loss": amo["error_vs_intended"],
        "dsm_99pct_reads_ops_per_s": {"no_cache_baseline": d_none["throughput_ops_per_s"], "write_invalidate": d_inv["throughput_ops_per_s"],
                                      "speedup": round(d_inv["throughput_ops_per_s"] / d_none["throughput_ops_per_s"], 2)},
        "sync_ms_per_increment": {"lock": lock["ms_per_increment"], "atomic": atom["ms_per_increment"],
                                  "speedup": round(lock["ms_per_increment"] / atom["ms_per_increment"], 2)},
    }


def run(write_json=True):
    random.seed(SEED)
    try:
        faulthandler.register(signal.SIGUSR1, all_threads=True)      # debugging aid: kill -USR1 <pid> dumps thread stacks
    except Exception:
        pass
    store_root = tempfile.mkdtemp(prefix="5g6g_m11_")
    rest = multiprocessing.Process(target=_rest_server, daemon=True)
    rest.start()
    time.sleep(0.4)
    cluster = Cluster(store_root=store_root)
    cluster.start_all()
    try:
        stubs = experiment_stubs(cluster)
        comm = experiment_communication(cluster)
        sem = experiment_semantics(cluster)
        fail = experiment_failure(cluster)
        dsm = experiment_dsm_protocols(cluster)
        stale = experiment_staleness(cluster)
        fs = experiment_false_sharing(cluster)
        sync = experiment_synchronisation(cluster)
    finally:
        cluster.stop_all()
        rest.terminate()
    out = {"parameters": {"seed": SEED, "payload_bytes": PAYLOADS, "sequential_calls": SEQ_CALLS, "concurrent_threads": CONC_THREADS,
                          "concurrent_calls_per_thread": CONC_CALLS, "batch_size": BATCH, "semantics_calls": SEMANTICS_CALLS,
                          "loss_rates": LOSS_RATES, "dsm_ops_per_node": DSM_OPS, "dsm_keys": DSM_KEYS, "read_ratios": READ_RATIOS,
                          "dsm_page_size_default": 8, "staleness_seconds": STALE_SECONDS, "false_sharing_iterations": FS_ITERS,
                          "false_sharing_page_sizes": FS_PAGE_SIZES, "sync_workers": SYNC_WORKERS, "sync_increments_each": SYNC_INCS,
                          "simulated_rtt_ms": {"edge": 2, "ran": 5, "core": 10, "cloud": 25},
                          "simulated_link_mbps": {"edge": 150, "ran": 500, "core": 1000, "cloud": 5000},
                          "projection_links": list(LINKS)},
           "stubs": stubs, "communication": comm, "semantics": sem, "failure": fail, "dsm_protocols": dsm,
           "dsm_staleness": stale, "false_sharing": fs, "synchronisation": sync, "summary": summarise(comm, sem, dsm, sync)}
    if write_json:
        path = os.path.join(RESULTS_DIR, "milestone11_rpc_dsm.json")
        with open(path, "w") as f:
            json.dump(out, f, indent=2, default=str)
        log("M11", f"Results saved -> {path}")
    return out


def main():
    out = run()
    log("M11", "BASELINE vs PROPOSED: " + json.dumps(out["summary"]))
    log("M11", "MILESTONE 11 COMPLETE.")


if __name__ == "__main__":
    main()
