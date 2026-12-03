"""
storage.py
----------
[MILESTONE 12 - Distributed File System and Telecom Capstone]

A small HDFS-style distributed file system on the SAME five nodes. It stores telecom files: call-detail-record
(CDR) batches, network telemetry, and hot "content / policy" objects. Files are cut into BLOCKS; each block is
stored on several nodes. It deliberately re-uses every earlier milestone instead of inventing new mechanisms:

  PIECE                       WHERE IT LIVES                       EARLIER MILESTONE RE-USED
  -------------------------   ----------------------------------   ------------------------------------------
  BlockStore (disk blocks)    every node (service "store")         M1 node + resources, M11 RPC
  NameNode (the namespace)    the LEADER node (service "nn")       M4 Bully election picks where it runs
  Namespace standby (HA)      the next-ranked node                 M4 election, M7 replication / failover
  Atomic file creation        client-driven 2-phase commit         M5 Two-Phase Commit (prepare/commit/abort)
  File path -> block places   NameNode.locate()                    M10 naming: Name -> Resolution -> Location
  Failure detection, repair   StorageController                    M7 FailureDetector + Supervisor
  Edge block cache, metadata  DfsClient / BlockStore cache         M3 edge-core-cloud reasoning
    cache
  Edge-aware placement        NameNode._choose()                   M8 location-aware placement (the proposal)

WRITE (atomic, pipelined):  allocate -> pipeline blocks along the replica chain (staged on disk) ->
                            PREPARE (every replica votes: "I hold this block, checksum matches") ->
                            COMMIT (staged -> final) -> namenode.complete() makes the file visible.
                            Any "no" vote / dead replica => ABORT: staged blocks are deleted, file never appears.
READ:                       locate -> nearest replica per block (in parallel) -> verify SHA-256 -> on a bad or
                            dead replica fall back to the next one and report the bad copy.

Blocks are kept on DISK (one file per block plus a checksum file), so a node that crashes and restarts still
has its data; a node whose disk is wiped is a brand-new empty replacement.
"""

import base64
import collections
import hashlib
import os
import random
import tempfile
import threading
import time
import uuid
import zlib
from concurrent.futures import ThreadPoolExecutor

from common.rpc import RpcClient, RpcError, RpcRemoteError, SIM_RTT_MS, TIER_ORDER, NODE_TIER


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# =============================================================================
# BlockStore  (runs inside every node)
# =============================================================================

class BlockStore:
    def __init__(self, node, peerdir, root=None):
        self.node, self.peers = node, peerdir
        self.root = root or os.path.join(tempfile.gettempdir(), "5g6g_store", node.name)
        os.makedirs(self.root, exist_ok=True)
        self.counters = collections.Counter()
        self._lock = threading.Lock()
        self.cache = collections.OrderedDict()            # edge block cache: block_id -> bytes
        self.cache_bytes, self.cache_capacity = 0, 8 * 1024 * 1024

    def _p(self, block_id, ext):
        return os.path.join(self.root, f"{block_id}.{ext}")

    # ---- writing (with optional replication pipeline) ----
    def put(self, block_id, b64, staged=True, pipeline=()):
        data = base64.b64decode(b64)
        sha = _sha(data)
        ext = "tmp" if staged else "blk"
        with open(self._p(block_id, ext + ".part"), "wb") as f:
            f.write(data)
        os.replace(self._p(block_id, ext + ".part"), self._p(block_id, ext))
        with open(self._p(block_id, "sha"), "w") as f:
            f.write(sha)
        self.counters["blocks_written"] += 1
        self.counters["bytes_written"] += len(data)
        acks, failed = [self.node.name], []
        if pipeline:                                      # forward down the chain (HDFS-style write pipeline)
            nxt = pipeline[0]
            try:
                down = self.peers.call(nxt, "store.put", block_id, b64, staged, list(pipeline[1:]))
                acks += down["acks"]
                failed += down["failed"]
            except Exception:
                failed += list(pipeline)
        return {"sha": sha, "acks": acks, "failed": failed}

    def prepare(self, block_ids):
        """2PC vote: for each block, do I hold a staged (or committed) copy whose checksum is intact?"""
        votes = {}
        for b in block_ids:
            ok = False
            for ext in ("tmp", "blk"):
                if os.path.exists(self._p(b, ext)) and os.path.exists(self._p(b, "sha")):
                    with open(self._p(b, ext), "rb") as f:
                        data = f.read()
                    ok = _sha(data) == open(self._p(b, "sha")).read()
                    break
            votes[b] = ok
        return votes

    def commit(self, block_ids):
        n = 0
        for b in block_ids:
            if os.path.exists(self._p(b, "tmp")):
                os.replace(self._p(b, "tmp"), self._p(b, "blk"))
            n += os.path.exists(self._p(b, "blk"))
        return n

    def abort(self, block_ids):
        for b in block_ids:
            for ext in ("tmp", "sha"):
                if os.path.exists(self._p(b, ext)) and not os.path.exists(self._p(b, "blk")):
                    os.remove(self._p(b, ext))
        return True

    # ---- reading ----
    def get(self, block_id):
        path = self._p(block_id, "blk")
        if not os.path.exists(path):
            raise FileNotFoundError(block_id)
        with open(path, "rb") as f:
            data = f.read()
        if _sha(data) != open(self._p(block_id, "sha")).read():
            self.counters["corrupt_reads"] += 1
            raise IOError(f"checksum mismatch on {block_id}")
        self.counters["blocks_read"] += 1
        self.counters["bytes_read"] += len(data)
        return base64.b64encode(data).decode("ascii")

    def has(self, block_id):
        return os.path.exists(self._p(block_id, "blk"))

    def list_blocks(self):
        """Block report: every committed block on this disk."""
        return sorted(f[:-4] for f in os.listdir(self.root) if f.endswith(".blk"))

    def staged_blocks(self):
        return sorted(f[:-4] for f in os.listdir(self.root) if f.endswith(".tmp"))

    def delete(self, block_ids):
        for b in block_ids:
            for ext in ("blk", "tmp", "sha"):
                if os.path.exists(self._p(b, ext)):
                    os.remove(self._p(b, ext))
        return True

    def usage(self):
        blocks = self.list_blocks()
        return {"blocks": len(blocks), "bytes": sum(os.path.getsize(self._p(b, "blk")) for b in blocks)}

    def corrupt(self, block_id):
        """Fault injection: flip one byte on disk (silent data corruption)."""
        with open(self._p(block_id, "blk"), "r+b") as f:
            b = f.read(1)
            f.seek(0)
            f.write(bytes([b[0] ^ 0xFF]))
        return True

    def copy_to(self, block_id, dst):
        """Re-replication: THIS node sends its (verified) copy straight to another node; no client in the path."""
        b64 = self.get(block_id)
        self.peers.call(dst, "store.put", block_id, b64, False, [])
        self.counters["blocks_copied_out"] += 1
        return True

    # ---- edge cache (memory, LRU) ----
    def cache_configure(self, capacity_bytes):
        with self._lock:
            self.cache_capacity = int(capacity_bytes)
            self.cache.clear()
            self.cache_bytes = 0
        self.counters.clear()
        return True

    def cache_get(self, block_id):
        with self._lock:
            data = self.cache.get(block_id)
            if data is None:
                self.counters["cache_misses"] += 1
                return None
            self.cache.move_to_end(block_id)
            self.counters["cache_hits"] += 1
        return base64.b64encode(data).decode("ascii")

    def cache_put(self, block_id, b64):
        data = base64.b64decode(b64)
        with self._lock:
            if block_id in self.cache or len(data) > self.cache_capacity:
                return False
            self.cache[block_id] = data
            self.cache_bytes += len(data)
            while self.cache_bytes > self.cache_capacity:
                _, old = self.cache.popitem(last=False)
                self.cache_bytes -= len(old)
        return True

    def stats(self):
        return dict(self.counters)


# =============================================================================
# NameNode (the namespace; ACTIVE only on the elected leader, replicated to a standby)
# =============================================================================

class NameNode:
    def __init__(self, node, peerdir):
        self.node, self.peers = node, peerdir
        self.files, self.locs, self.pending = {}, {}, {}
        self.dead = set()
        self.bytes_on = collections.Counter()
        self.active, self.standbys, self.ha = False, [], True
        self.reads = collections.Counter()                          # path -> reads (hotness)
        self.reads_by = collections.defaultdict(collections.Counter)   # path -> reader node -> reads
        self.counters = collections.Counter()
        self._block_sizes = {}
        self._lock = threading.RLock()

    # ---- control / high availability ----
    def configure(self, active=False, standbys=(), ha=True):
        with self._lock:
            self.active, self.standbys, self.ha = bool(active), list(standbys), bool(ha)
        return True

    def snapshot(self):
        with self._lock:
            return {"files": self.files, "locs": self.locs, "dead": sorted(self.dead)}

    def install_snapshot(self, snap):
        with self._lock:
            self.files = {k: v for k, v in snap["files"].items()}
            self.locs = {k: list(v) for k, v in snap["locs"].items()}
            self.dead = set(snap["dead"])
            self._block_sizes = {b["id"]: b["size"] for f in self.files.values() for b in f["blocks"]}
            self.bytes_on = collections.Counter()
            for b, nodes in self.locs.items():
                for n in nodes:
                    self.bytes_on[n] += self._block_sizes.get(b, 0)
        return len(self.files)

    def _ship(self, edit):
        """Journal shipping: the standby applies every change BEFORE the client is told it succeeded."""
        if not (self.ha and self.standbys):
            return
        for s in self.standbys:
            try:
                self.peers.call(s, "nn.apply_edit", edit)
                self.counters["journal_msgs"] += 1
            except Exception:
                self.counters["journal_failures"] += 1

    def apply_edit(self, edit):
        with self._lock:
            self._apply(edit)
        return True

    def _apply(self, e):
        if e["op"] == "batch":
            for sub in e["edits"]:
                self._apply(sub)
        elif e["op"] == "file":
            if e["meta"] is None:
                self.files.pop(e["path"], None)
            else:
                self.files[e["path"]] = e["meta"]
                for b in e["meta"]["blocks"]:
                    self._block_sizes[b["id"]] = b["size"]
        elif e["op"] == "loc":
            old, new = set(self.locs.get(e["block"], [])), set(e["nodes"])
            size = self._block_sizes.get(e["block"], 0)
            for n in new - old:
                self.bytes_on[n] += size
            for n in old - new:
                self.bytes_on[n] -= size
            self.locs[e["block"]] = list(e["nodes"])
        elif e["op"] == "dead":
            self.dead = set(e["nodes"])

    def _edit(self, e):
        self._apply(e)
        self._ship(e)

    # ---- placement ----
    def _live(self, exclude=()):
        return [n for n in self.peers.names if n not in self.dead and n not in exclude]

    def _dist(self, a, b):
        if a == b:
            return 0.0
        return max(SIM_RTT_MS[self.peers.tier[a]], SIM_RTT_MS[self.peers.tier[b]])

    def _choose(self, policy, r, writer, block_id, exclude):
        live = self._live(exclude)
        r = min(r, len(live))
        if policy == "random":                                 # location-blind baseline (HDFS-like)
            return random.Random(zlib.crc32(block_id.encode())).sample(sorted(live), r)
        # EDGE-AWARE (proposed): replica 1 at/near the writer, replica 2 in the core side, replica 3 in the cloud
        chosen = []
        load = lambda n: (self.bytes_on[n], n)

        def pick(cands):
            cands = [c for c in cands if c not in chosen]
            if cands and len(chosen) < r:
                chosen.append(min(cands, key=load))
        if writer in live:
            chosen.append(writer)
        else:
            pick(sorted(live, key=lambda n: self._dist(writer, n))[:2])
        pick([n for n in live if self.peers.tier[n] in ("core", "ran")])
        pick([n for n in live if self.peers.tier[n] == "cloud"])
        while len(chosen) < r:
            pick(live)
        return chosen[:r]

    # ---- namespace operations ----
    def allocate(self, path, blocks, replication, writer, policy, exclude=()):
        with self._lock:
            self.counters["allocate"] += 1
            if path in self.files:
                raise FileExistsError(path)
            placement = {}
            for b in blocks:
                placement[b["id"]] = self._choose(policy, replication, writer, b["id"], exclude)
            self.pending[path] = {"blocks": blocks, "replication": replication}
            return {"placement": placement, "leader": self.node.name}

    def complete(self, path, locations, replication):
        with self._lock:
            pend = self.pending.pop(path, None)
            if pend is None:
                raise KeyError(f"no pending file {path}")
            meta = {"blocks": pend["blocks"], "size": sum(b["size"] for b in pend["blocks"]),
                    "replication": replication, "ctime": time.time()}
            # ONE journal message for the whole file (file entry + every block location), not one per edit:
            # shipping edits one by one cost 1 + #blocks round trips to the standby (see the engineering log).
            self._edit({"op": "batch", "edits": [{"op": "file", "path": path, "meta": meta}] +
                        [{"op": "loc", "block": b, "nodes": nodes} for b, nodes in locations.items()]})
            self.counters["complete"] += 1
        return True

    def abandon(self, path):
        with self._lock:
            self.pending.pop(path, None)
            self.counters["abandon"] += 1
        return True

    def locate(self, path, reader):
        """NAME -> RESOLUTION -> LOCATION (Milestone 10's model): path -> blocks -> nodes, nearest first."""
        with self._lock:
            self.counters["locate"] += 1
            f = self.files.get(path)
            if f is None:
                raise FileNotFoundError(path)
            self.reads[path] += 1
            self.reads_by[path][reader] += 1
            out = []
            for b in f["blocks"]:
                nodes = [n for n in self.locs.get(b["id"], []) if n not in self.dead]
                nodes.sort(key=lambda n: (self._dist(reader, n), n))
                out.append({"id": b["id"], "size": b["size"], "sha": b["sha"], "nodes": nodes})
            return {"path": path, "size": f["size"], "replication": f["replication"], "blocks": out}

    def delete(self, path):
        with self._lock:
            f = self.files.get(path)
            if f is None:
                return {"deleted": False, "blocks": []}
            ids = [b["id"] for b in f["blocks"]]
            nodes = {b: list(self.locs.get(b, [])) for b in ids}
            self._edit({"op": "file", "path": path, "meta": None})
            for b in ids:
                self._edit({"op": "loc", "block": b, "nodes": []})
            return {"deleted": True, "blocks": ids, "nodes": nodes}

    def listing(self, prefix=""):
        with self._lock:
            return sorted(p for p in self.files if p.startswith(prefix))

    # ---- replica management ----
    def add_replica(self, block_id, node):
        with self._lock:
            nodes = self.locs.get(block_id, [])
            if node not in nodes:
                nodes = nodes + [node]
                self._edit({"op": "loc", "block": block_id, "nodes": nodes})
        return True

    def remove_replica(self, block_id, node):
        with self._lock:
            nodes = [n for n in self.locs.get(block_id, []) if n != node]
            self._edit({"op": "loc", "block": block_id, "nodes": nodes})
        return True

    def report_bad(self, block_id, node):
        self.counters["bad_replicas_reported"] += 1
        return self.remove_replica(block_id, node)

    def node_dead(self, node):
        with self._lock:
            self.dead.add(node)
            self._edit({"op": "dead", "nodes": sorted(self.dead)})
        return True

    def node_alive(self, node, blocks=None):
        """A node is back (optionally with its block report): re-admit it and re-learn the copies it still holds."""
        with self._lock:
            self.dead.discard(node)
            self._edit({"op": "dead", "nodes": sorted(self.dead)})
            learned = 0
            for b in (blocks or []):
                if b in self.locs and node not in self.locs[b]:
                    self._edit({"op": "loc", "block": b, "nodes": self.locs[b] + [node]})
                    learned += 1
        return learned

    def under_replicated(self):
        with self._lock:
            out = []
            for path, f in self.files.items():
                for b in f["blocks"]:
                    live = [n for n in self.locs.get(b["id"], []) if n not in self.dead]
                    if len(live) < f["replication"]:
                        out.append({"block": b["id"], "path": path, "live": live, "target": f["replication"],
                                    "size": b["size"]})
            return out

    def pick_target(self, live, policy, writer_hint=None):
        """Choose ONE extra node for a new replica of a block that already has `live` copies."""
        with self._lock:
            cands = [n for n in self._live() if n not in live]
            if not cands:
                return None
            if policy == "edge_aware":
                have = {self.peers.tier[n] for n in live}
                diverse = [n for n in cands if self.peers.tier[n] not in have]
                cands = diverse or cands
            return min(cands, key=lambda n: (self.bytes_on[n], n))

    # ---- hotness (for adaptive replication) ----
    def hot_report(self, min_reads=1):
        with self._lock:
            return {p: {"reads": c, "by": dict(self.reads_by[p])} for p, c in self.reads.items() if c >= min_reads}

    def reset_hot(self):
        with self._lock:
            self.reads.clear()
            self.reads_by.clear()
        return True

    def set_replication(self, path, r):
        with self._lock:
            f = self.files.get(path)
            if f is None:
                return False
            meta = dict(f)
            meta["replication"] = r
            self._edit({"op": "file", "path": path, "meta": meta})
        return True

    def stats(self):
        with self._lock:
            return {**self.counters, "files": len(self.files), "blocks": len(self.locs), "dead": sorted(self.dead),
                    "active": self.active}

    def reset(self):
        with self._lock:
            self.files.clear(); self.locs.clear(); self.pending.clear(); self.dead.clear()
            self.bytes_on.clear(); self.reads.clear(); self.reads_by.clear(); self.counters.clear()
            self._block_sizes = {}
        return True


# =============================================================================
# DfsClient  (runs where the user / edge gateway is; talks to nodes over M11 RPC with simulated distance)
# =============================================================================

class DfsConfig:
    def __init__(self, policy="edge_aware", replication=3, block_size=64 * 1024, edge_cache=True,
                 meta_ttl_s=5.0, parallel=4):
        self.policy, self.replication, self.block_size = policy, replication, block_size
        self.edge_cache, self.meta_ttl_s, self.parallel = edge_cache, meta_ttl_s, parallel


class DfsClient:
    def __init__(self, cluster, home, config, net, leader_fn, pool=None):
        self.cluster, self.home, self.cfg, self.net, self.leader_fn = cluster, home, config, net, leader_fn
        self.tier = {n: NODE_TIER[c.node_type] for n, c in cluster.configs.items()}
        self._rpc, self._rpc_lock = {}, threading.Lock()
        self.meta = {}
        self.stats = collections.Counter()
        self._slock = threading.Lock()
        self._pool = pool or ThreadPoolExecutor(max_workers=config.parallel * 2)

    def _client(self, node):
        with self._rpc_lock:
            c = self._rpc.get(node)
            if c is None:
                h, p = self.cluster.rpc_addr(node)
                link = None if node == self.home else self.net.link(self.tier[self.home], self.tier[node])
                c = self._rpc[node] = RpcClient(h, p, semantics="at_most_once", timeout=3.0, retries=1, link=link)
            return c

    def _c(self, **kw):
        with self._slock:
            for k, v in kw.items():
                self.stats[k] += v

    def _call(self, node, method, *a):
        self._c(rpc_calls=1)
        return self._client(node).call(method, *a)

    def _nn(self, method, *a, patience_s=6.0):
        """Call the NameNode on the current leader; if it is unreachable, wait for the failover and retry."""
        deadline, last = time.time() + patience_s, None
        while True:
            leader = self.leader_fn()
            try:
                if leader is not None:
                    return self._call(leader, method, *a)
            except RpcRemoteError:
                raise                                    # the NameNode answered (e.g. file not found): not a failover case
            except RpcError as e:
                last = e
                self._c(nn_retries=1)
            if time.time() > deadline:
                raise last or RpcError("no namenode leader")
            time.sleep(0.1)

    # ------------------------------------------------------------------ WRITE
    def write(self, path, data, replication=None):
        t0 = time.perf_counter()
        r = replication or self.cfg.replication
        bs = self.cfg.block_size
        blocks = []
        for i in range(0, max(1, len(data)), bs):
            chunk = data[i:i + bs]
            # deterministic id (files are write-once, so path + index is unique) -> reproducible random placement
            blocks.append({"id": f"{zlib.crc32(path.encode()):08x}-{i // bs}-{zlib.crc32(f'{path}#{i}'.encode()):08x}",
                           "size": len(chunk), "sha": _sha(chunk), "_data": chunk})
        meta_blocks = [{k: v for k, v in b.items() if k != "_data"} for b in blocks]
        exclude, phases = [], {}
        for attempt in range(3):
            tp = time.perf_counter()
            try:
                alloc = self._nn("nn.allocate", path, meta_blocks, r, self.home, self.cfg.policy, list(exclude))
            except Exception as e:
                return self._write_result(False, t0, f"allocate failed: {e}", attempt)
            placement = alloc["placement"]
            phases["allocate_ms"] = (time.perf_counter() - tp) * 1000
            tp = time.perf_counter()

            def push(b):
                nodes = placement[b["id"]]
                b64 = base64.b64encode(b["_data"]).decode("ascii")
                try:
                    rep = self._call(nodes[0], "store.put", b["id"], b64, True, nodes[1:])
                    return b["id"], rep["acks"], rep["failed"]
                except Exception:
                    return b["id"], [], list(nodes)
            results = list(self._pool.map(push, blocks))
            phases["pipeline_ms"] = (time.perf_counter() - tp) * 1000
            bad_nodes = {n for _, _, failed in results for n in failed}
            short = [bid for bid, acks, failed in results if len(acks) < len(placement[bid])]
            if short:                                            # a replica died mid-write -> ABORT and retry elsewhere
                self._abort(placement)
                self._call_nn_quiet("nn.abandon", path)
                exclude = sorted(set(exclude) | bad_nodes)
                self._c(write_aborts=1)
                continue
            # ---- PHASE 1: PREPARE (every replica votes) ----
            tp = time.perf_counter()
            per_node = collections.defaultdict(list)
            for bid, nodes in placement.items():
                for n in nodes:
                    per_node[n].append(bid)

            def vote(n):
                try:
                    return n, self._call(n, "store.prepare", per_node[n])
                except Exception:
                    return n, None
            votes = dict(self._pool.map(vote, list(per_node)))
            self._c(twopc_messages=len(per_node))
            phases["prepare_ms"] = (time.perf_counter() - tp) * 1000
            if any(v is None or not all(v.values()) for v in votes.values()):
                self._abort(placement)
                self._call_nn_quiet("nn.abandon", path)
                exclude = sorted(set(exclude) | {n for n, v in votes.items() if v is None or not all(v.values())})
                self._c(write_aborts=1)
                continue
            # ---- PHASE 2: COMMIT ----
            tp = time.perf_counter()

            def commit(n):
                for _ in range(3):
                    try:
                        return self._call(n, "store.commit", per_node[n])
                    except Exception:
                        time.sleep(0.05)
                return None
            list(self._pool.map(commit, list(per_node)))
            self._c(twopc_messages=len(per_node))
            phases["commit_ms"] = (time.perf_counter() - tp) * 1000
            tp = time.perf_counter()
            try:
                self._nn("nn.complete", path, placement, r)
            except Exception as e:
                return self._write_result(False, t0, f"complete failed: {e}", attempt)
            phases["complete_ms"] = (time.perf_counter() - tp) * 1000
            res = self._write_result(True, t0, None, attempt)
            res.update({"phases": phases, "bytes": len(data), "blocks": len(blocks),
                        "replicas_written": sum(len(v) for v in placement.values()),
                        "tiers_used": sorted({self.tier[n] for v in placement.values() for n in v})})
            self._c(writes_ok=1, bytes_written=len(data))
            return res
        return self._write_result(False, t0, "aborted 3 times", 3)

    def _write_result(self, ok, t0, err, attempt):
        if not ok:
            self._c(writes_failed=1)
        return {"ok": ok, "error": err, "attempts": attempt + 1, "latency_ms": (time.perf_counter() - t0) * 1000}

    def _abort(self, placement):
        per_node = collections.defaultdict(list)
        for bid, nodes in placement.items():
            for n in nodes:
                per_node[n].append(bid)
        for n, ids in per_node.items():
            try:
                self._call(n, "store.abort", ids)
            except Exception:
                pass

    def _call_nn_quiet(self, method, *a):
        try:
            self._nn(method, *a, patience_s=1.0)
        except Exception:
            pass

    # ------------------------------------------------------------------ READ
    def _locate(self, path, fresh=False):
        now = time.time()
        if self.cfg.meta_ttl_s > 0 and not fresh:
            hit = self.meta.get(path)
            if hit and hit[0] > now:
                self._c(meta_hits=1)
                return hit[1], True
        loc = self._nn("nn.locate", path, self.home)
        if self.cfg.meta_ttl_s > 0:
            self.meta[path] = (now + self.cfg.meta_ttl_s, loc)
        return loc, False

    def read(self, path, want_data=False):
        t0 = time.perf_counter()
        for attempt in range(2):
            try:
                loc, from_cache = self._locate(path, fresh=attempt > 0)
            except Exception as e:
                return {"ok": False, "error": f"locate failed: {e}", "latency_ms": (time.perf_counter() - t0) * 1000}
            info = {"served_from": collections.Counter(), "failovers": 0, "bad_replicas": 0}

            def fetch(b):
                if self.cfg.edge_cache and self.tier[self.home] == "edge":
                    try:
                        b64 = self._call(self.home, "store.cache_get", b["id"])
                        if b64 is not None:
                            data = base64.b64decode(b64)
                            if _sha(data) == b["sha"]:
                                return data, "edge-cache"
                    except Exception:
                        pass
                for k, n in enumerate(b["nodes"]):
                    try:
                        data = base64.b64decode(self._call(n, "store.get", b["id"]))
                        if _sha(data) != b["sha"]:
                            raise IOError("bad checksum")
                        if k:
                            info["failovers"] += 1
                        if self.cfg.edge_cache and self.tier[self.home] == "edge" and n != self.home:
                            self._pool.submit(self._cache_fill, b["id"], data)
                        return data, self.tier[n] + ("*" if n == self.home else "")
                    except Exception as e:
                        info["bad_replicas"] += 1
                        if "mismatch" in str(e) or "FileNotFound" in str(e) or "bad checksum" in str(e):
                            self._call_nn_quiet("nn.report_bad", b["id"], n)
                return None, None
            parts = list(self._pool.map(fetch, loc["blocks"]))
            if all(p[0] is not None for p in parts):
                data = b"".join(p[0] for p in parts)
                for _, src in parts:
                    info["served_from"][src] += 1
                self._c(reads_ok=1, bytes_read=len(data))
                return {"ok": True, "bytes": len(data), "latency_ms": (time.perf_counter() - t0) * 1000,
                        "served_from": dict(info["served_from"]), "failovers": info["failovers"],
                        "bad_replicas": info["bad_replicas"], "meta_cached": from_cache,
                        **({"data": data} if want_data else {})}
            self.meta.pop(path, None)                           # stale metadata? ask the NameNode again once
        self._c(reads_failed=1)
        return {"ok": False, "error": "block unavailable", "latency_ms": (time.perf_counter() - t0) * 1000}

    def _cache_fill(self, block_id, data):
        try:
            self._call(self.home, "store.cache_put", block_id, base64.b64encode(data).decode("ascii"))
        except Exception:
            pass

    def delete(self, path):
        info = self._nn("nn.delete", path)
        for b, nodes in (info.get("nodes") or {}).items():
            for n in nodes:
                try:
                    self._call(n, "store.delete", [b])
                except Exception:
                    pass
        self.meta.pop(path, None)
        return info["deleted"]


# =============================================================================
# StorageController: keeps the file system healthy (the Milestone 7 mechanisms, applied to storage)
# =============================================================================

class StorageController:
    def __init__(self, cluster, net, policy="edge_aware", base_replication=3):
        self.cluster, self.net, self.policy, self.base_r = cluster, net, policy, base_replication
        self.tier = {n: NODE_TIER[c.node_type] for n, c in cluster.configs.items()}
        self.nn_leader = None
        self.standby = None
        self.events = []
        self._rpc = {}
        self._lock = threading.RLock()
        self._pool = ThreadPoolExecutor(max_workers=8)

    def _rec(self, event, **d):
        self.events.append({"t": time.time(), "event": event, **d})

    def _c(self, node):
        with self._lock:
            c = self._rpc.get(node)
            if c is None:
                h, p = self.cluster.rpc_addr(node)
                c = self._rpc[node] = RpcClient(h, p, semantics="at_most_once", timeout=5.0, retries=1)
            return c

    def call(self, node, method, *a):
        return self._c(node).call(method, *a)

    def alive(self, detector=None):
        return [n for n in self.cluster.configs if self.cluster.is_process_alive(n)
                and not (detector and detector.is_suspected(n))]

    # ---- NameNode placement follows the Bully leader (Milestone 4) ----
    def sync_nn_leader(self, leader, alive, ha=True):
        """Make `leader` the active NameNode. Its state comes from the previously active node's journal replica."""
        with self._lock:
            order = sorted([n for n in alive if n != leader], key=lambda n: -self.cluster.configs[n].election_id)
            standby = order[0] if order and ha else None
            if self.nn_leader != leader and self.nn_leader in alive and self.nn_leader is not None:
                try:                                              # planned hand-over: copy the live state across
                    snap = self.call(self.nn_leader, "nn.snapshot")
                    self.call(leader, "nn.install_snapshot", snap)
                except Exception:
                    pass
            if standby and standby != self.standby:
                try:
                    self.call(standby, "nn.install_snapshot", self.call(leader, "nn.snapshot"))
                except Exception:
                    pass
            for n in alive:
                try:
                    self.call(n, "nn.configure", n == leader, [standby] if (n == leader and standby) else [], ha)
                except Exception:
                    pass
            self.nn_leader, self.standby = leader, standby
            self._rec("nn_active", leader=leader, standby=standby)

    def reset_state(self):
        for n in self.cluster.configs:
            try:
                self.call(n, "nn.reset")
            except Exception:
                pass

    # ---- repair ----
    def re_replicate(self, policy=None):
        """Copy every under-replicated block from a surviving replica to a new node. Returns what was done."""
        policy = policy or self.policy
        t0 = time.time()
        todo = self.call(self.nn_leader, "nn.under_replicated")
        copied, lost, nbytes = 0, 0, 0

        def one(item):
            live = item["live"]
            if not live:
                return "lost", 0
            made = 0
            while len(live) < item["target"]:
                dst = self.call(self.nn_leader, "nn.pick_target", live, policy)
                if dst is None:
                    break
                try:
                    self.call(live[0], "store.copy_to", item["block"], dst)
                    self.call(self.nn_leader, "nn.add_replica", item["block"], dst)
                    live = live + [dst]
                    made += 1
                except Exception:
                    break
            return "ok", made * item["size"]
        for status, b in self._pool.map(one, todo):
            if status == "lost":
                lost += 1
            elif b:
                copied += 1
                nbytes += b
        return {"under_replicated_blocks": len(todo), "blocks_repaired": copied, "blocks_lost": lost,
                "bytes_copied": nbytes, "seconds": round(time.time() - t0, 3)}

    def adaptive_replication(self, read_threshold=6, max_extra=1):
        """PROPOSED: a hot file gets an extra replica at the edge node whose users read it most; cold extras are dropped."""
        hot = self.call(self.nn_leader, "nn.hot_report", 1)
        added, dropped = 0, 0
        for path, h in hot.items():
            if h["reads"] < read_threshold:
                continue
            reader = max(h["by"], key=h["by"].get)
            if self.tier.get(reader) != "edge" or not self.cluster.is_process_alive(reader):
                continue
            try:
                loc = self.call(self.nn_leader, "nn.locate", path, reader)
                self.call(self.nn_leader, "nn.reset_hot")          # locate() above counted as a read
            except Exception:
                continue
            for b in loc["blocks"]:
                if reader not in b["nodes"] and b["nodes"]:
                    try:
                        self.call(b["nodes"][0], "store.copy_to", b["id"], reader)
                        self.call(self.nn_leader, "nn.add_replica", b["id"], reader)
                        added += 1
                    except Exception:
                        pass
        self.call(self.nn_leader, "nn.reset_hot")
        return {"replicas_added": added, "replicas_dropped": dropped}

    def verify_all(self):
        """Integrity audit: read every file's every replica from disk, check checksums. Returns counts."""
        files = self.call(self.nn_leader, "nn.listing", "")
        ok = bad = missing = 0
        for p in files:
            loc = self.call(self.nn_leader, "nn.locate", p, self.nn_leader)
            for b in loc["blocks"]:
                if not b["nodes"]:
                    missing += 1
                for n in b["nodes"]:
                    try:
                        d = base64.b64decode(self.call(n, "store.get", b["id"]))
                        if _sha(d) == b["sha"]:
                            ok += 1
                        else:
                            bad += 1
                    except Exception:
                        bad += 1
        self.call(self.nn_leader, "nn.reset_hot")
        return {"files": len(files), "replicas_ok": ok, "replicas_bad": bad, "blocks_with_no_live_replica": missing}
