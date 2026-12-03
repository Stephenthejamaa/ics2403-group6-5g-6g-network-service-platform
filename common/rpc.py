"""
rpc.py
------
[MILESTONE 11 - RPC and Distributed Shared Memory]

A real Remote Procedure Call layer built on the SAME TCP + length-prefixed framing idea that
Milestone 1 introduced in communication.py (that file's header promised exactly this):

    Client code -> CLIENT STUB -> marshal -> network -> unmarshal -> SERVER STUB (skeleton) -> real function
                  <-             unmarshal <- network <- marshal  <-                        <- result

What the application sees:    stub.kv.get("imsi-1")           (looks like a local call)
What actually happens:        a framed request, a server-side dispatch, a framed reply.

Features (each is one of the things the brief's Milestone 11 wants evaluated):

  * STUBS             RpcClient.proxy() turns attribute access into remote calls; RpcSkeleton maps
                      "service.method" names to Python callables.
  * MARSHALLING       JSON bodies; an optional zlib-compressed codec (1 flag byte per frame).
  * PERSISTENT        one TCP connection per client thread is REUSED for many calls. The Milestone 1
    CONNECTIONS       transport (send_message) opens a new connection for every message -- that is
                      our BASELINE; this is the PROPOSED improvement.
  * BATCHING          call_batch() sends several calls in ONE frame: one round trip for N calls.
  * CALL SEMANTICS    "maybe" (no retry), "at_least_once" (retry; the server may run it twice) and
                      "at_most_once" (retry with the SAME id; the server remembers answered ids and
                      replays the stored reply instead of running the call again).
  * FAILURES          timeouts, dropped requests, dropped replies (injectable on the server), remote
                      exceptions are re-raised on the client as RpcRemoteError.
  * LINK MODEL        LinkModel adds the simulated tier round-trip time and bandwidth delay already used
                      since Milestone 8 (all nodes run on one machine, so distance is simulated).

Standard library only, like everything else in common/.
"""

import collections
import itertools
import json
import random
import socket
import struct
import threading
import time
import uuid
import zlib

FLAG_ZLIB = 1
MAX_DEDUP_ENTRIES = 50_000


# =============================================================================
# Errors
# =============================================================================

class RpcError(Exception):
    """Base class for RPC failures that happen on the client side of the call."""


class RpcTimeout(RpcError):
    """No reply arrived in time after every allowed attempt."""


class RpcUnavailable(RpcError):
    """Could not reach the server at all (connection refused / reset): the node is probably down."""


class RpcRemoteError(RpcError):
    """The remote function itself raised an exception; carried back to the caller."""

    def __init__(self, etype, message):
        super().__init__(f"{etype}: {message}")
        self.etype, self.message = etype, message


# =============================================================================
# Wire format: [4-byte length][1-byte flags][body]
# =============================================================================

def encode_frame(obj, codec="json"):
    body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    flags = 0
    if codec == "zjson":
        body, flags = zlib.compress(body, 1), FLAG_ZLIB
    return struct.pack(">IB", len(body), flags) + body


def _recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("socket closed while reading")
        buf += chunk
    return bytes(buf)


def read_frame(sock):
    """Returns (object, wire_bytes)."""
    header = _recv_exact(sock, 5)
    length, flags = struct.unpack(">IB", header)
    body = _recv_exact(sock, length)
    if flags & FLAG_ZLIB:
        body = zlib.decompress(body)
    return json.loads(body.decode("utf-8")), 5 + length


# =============================================================================
# Link model (simulated network distance + bandwidth)
# =============================================================================

class LinkModel:
    """delay = round-trip time + (bytes * 8 / bandwidth). Same idea as SIM_RTT_MS in Milestone 8."""

    def __init__(self, rtt_ms=0.0, bandwidth_mbps=None, jitter_ms=0.0, seed=None):
        self.rtt_ms, self.bandwidth_mbps, self.jitter_ms = rtt_ms, bandwidth_mbps, jitter_ms
        self._rng = random.Random(seed)

    def delay_s(self, nbytes):
        d = self.rtt_ms / 1000.0
        if self.jitter_ms:
            d += abs(self._rng.gauss(0, self.jitter_ms)) / 1000.0
        if self.bandwidth_mbps:
            d += nbytes * 8.0 / (self.bandwidth_mbps * 1e6)
        return d


# =============================================================================
# Process-wide statistics (so experiments can count messages and bytes)
# =============================================================================

_stats_lock = threading.Lock()
GLOBAL_STATS = collections.Counter()


def _bump(**kw):
    with _stats_lock:
        for k, v in kw.items():
            GLOBAL_STATS[k] += v


def stats_snapshot():
    with _stats_lock:
        return dict(GLOBAL_STATS)


def stats_reset():
    with _stats_lock:
        GLOBAL_STATS.clear()


# =============================================================================
# SERVER STUB (skeleton)
# =============================================================================

class RpcSkeleton:
    """Maps 'service.method' -> callable, executes calls, and remembers answered calls (at-most-once)."""

    def __init__(self):
        self.methods = {}
        self._seen = collections.OrderedDict()          # (client_id, call_id) -> {"event", "reply"}
        self._seen_lock = threading.Lock()
        self.faults = {"drop_request": 0.0, "drop_reply": 0.0}
        self.counters = collections.Counter()
        self._rng = random.Random()

    # ---- registration ----
    def register(self, name, fn):
        self.methods[name] = fn

    def register_object(self, service, obj):
        """Expose every public method of obj as 'service.method'."""
        for attr in dir(obj):
            if attr.startswith("_"):
                continue
            fn = getattr(obj, attr)
            if callable(fn):
                self.methods[f"{service}.{attr}"] = fn

    # ---- dispatch ----
    def _execute(self, req):
        fn = self.methods.get(req["m"])
        if fn is None:
            return {"id": req["id"], "ok": False, "e": {"t": "NoSuchMethod", "m": req["m"]}}
        try:
            result = fn(*req.get("a", []), **req.get("k", {}))
            return {"id": req["id"], "ok": True, "r": result}
        except Exception as e:                                  # remote exception travels back to the caller
            return {"id": req["id"], "ok": False, "e": {"t": type(e).__name__, "m": str(e)}}

    def dispatch_one(self, req):
        """Returns a reply dict, or None to simulate a lost message (caller closes the connection)."""
        if req["m"].startswith("rpcctl."):                       # control calls are exempt from the faults they control
            return self._execute(req)
        self.counters["requests"] += 1
        if self.faults["drop_request"] and self._rng.random() < self.faults["drop_request"]:
            self.counters["dropped_requests"] += 1
            return None                                         # lost BEFORE executing
        key = None
        if req.get("sem") == "amo":
            key = (req.get("cid"), req["id"])
            with self._seen_lock:
                entry = self._seen.get(key)
                if entry is None:
                    entry = {"event": threading.Event(), "reply": None}
                    self._seen[key] = entry
                    if len(self._seen) > MAX_DEDUP_ENTRIES:
                        self._seen.popitem(last=False)
                    owner = True
                else:
                    owner = False
            if not owner:                                       # a retry of a call we already ran (or are running)
                entry["event"].wait(timeout=10)
                self.counters["dedup_hits"] += 1
                reply = entry["reply"]
            else:
                reply = self._execute(req)
                entry["reply"] = reply
                entry["event"].set()
        else:
            reply = self._execute(req)
        self.counters["executions" if (key is None or owner) else "replays"] += 1
        if self.faults["drop_reply"] and self._rng.random() < self.faults["drop_reply"]:
            self.counters["dropped_replies"] += 1
            return None                                         # lost AFTER executing: the classic hard case
        return reply

    def dispatch(self, frame):
        if "batch" in frame:
            replies = []
            for r in frame["batch"]:
                rep = self.dispatch_one(r)
                if rep is None:
                    return None
                replies.append(rep)
            return {"batch": replies}
        return self.dispatch_one(frame)

    def configure_faults(self, drop_request=0.0, drop_reply=0.0):
        self.faults = {"drop_request": float(drop_request), "drop_reply": float(drop_reply)}
        return self.faults


class RpcServer:
    """Threaded TCP server speaking the RPC framing. One thread per connection; a connection serves many calls."""

    def __init__(self, host, port, skeleton):
        self.host, self.port, self.skeleton = host, port, skeleton
        self._sock, self._running = None, False

    def start(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.host, self.port))
        self._sock.listen(128)
        self._running = True
        threading.Thread(target=self._accept_loop, daemon=True).start()

    def _accept_loop(self):
        while self._running:
            try:
                self._sock.settimeout(1.0)
                try:
                    conn, _ = self._sock.accept()
                except socket.timeout:
                    continue
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                threading.Thread(target=self._serve_conn, args=(conn,), daemon=True).start()
            except OSError:
                break

    def _serve_conn(self, conn):
        with conn:
            while True:
                try:
                    frame, _ = read_frame(conn)
                except Exception:
                    return                                       # client closed (normal end of a pooled connection)
                codec = frame.pop("codec", "json") if isinstance(frame, dict) else "json"
                reply = self.skeleton.dispatch(frame)
                if reply is None:
                    return                                       # simulated loss: close WITHOUT replying
                try:
                    conn.sendall(encode_frame(reply, codec))
                except Exception:
                    return

    def stop(self):
        self._running = False
        if self._sock:
            self._sock.close()


# =============================================================================
# CLIENT STUB
# =============================================================================

class RpcClient:
    """
    semantics: "maybe" | "at_least_once" | "at_most_once"
    pooled:    reuse one TCP connection per calling thread (True) or connect for every call (False)
    codec:     "json" | "zjson"
    link:      optional LinkModel -- adds simulated distance to every attempt
    """

    _ids = itertools.count(1)

    def __init__(self, host, port, semantics="at_most_once", timeout=1.0, retries=3, pooled=True,
                 codec="json", link=None, backoff_s=0.01, client_id=None):
        self.host, self.port = host, port
        self.semantics, self.timeout, self.retries = semantics, timeout, retries
        self.pooled, self.codec, self.link, self.backoff_s = pooled, codec, link, backoff_s
        self.client_id = client_id or uuid.uuid4().hex[:10]
        self._tls = threading.local()
        self._socks, self._socks_lock = [], threading.Lock()
        self.stats = collections.Counter()
        self._slock = threading.Lock()

    # ---- connections ----
    def _connect(self):
        s = socket.create_connection((self.host, self.port), timeout=self.timeout)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.settimeout(self.timeout)
        self.__bump(connections_opened=1)
        _bump(connections_opened=1)
        return s

    def _get_sock(self):
        if not self.pooled:
            return self._connect()
        s = getattr(self._tls, "sock", None)
        if s is None:
            s = self._tls.sock = self._connect()
            with self._socks_lock:
                self._socks.append(s)
        return s

    def _drop_sock(self):
        s = getattr(self._tls, "sock", None)
        if s is not None:
            try:
                s.close()
            except Exception:
                pass
            self._tls.sock = None

    def close(self):
        with self._socks_lock:
            for s in self._socks:
                try:
                    s.close()
                except Exception:
                    pass
            self._socks.clear()

    def __bump(self, **kw):
        with self._slock:
            for k, v in kw.items():
                self.stats[k] += v

    # ---- one round trip (one attempt) ----
    def _roundtrip(self, frame):
        t0 = time.perf_counter()
        data = encode_frame(frame, self.codec)
        self.__bump(marshal_s=time.perf_counter() - t0)
        if self.link is not None:
            # simulated distance is split into the OUTBOUND half (before the server sees the request, so a
            # message really is "in flight" and other nodes can act meanwhile) and the INBOUND half (after the reply)
            pre = self.link.delay_s(len(data)) / 2 + (self.link.rtt_ms / 1000.0 if not self.pooled else 0.0)
            time.sleep(pre)
        s = self._get_sock()
        try:
            s.sendall(data)
            reply, nin = read_frame(s)
        except BaseException:
            if self.pooled:
                self._drop_sock()
            else:
                s.close()
            raise
        if not self.pooled:
            s.close()
        self.__bump(bytes_out=len(data), bytes_in=nin, round_trips=1)
        _bump(bytes_out=len(data), bytes_in=nin, round_trips=1)
        if self.link is not None:
            time.sleep(self.link.delay_s(nin) / 2)
        return reply

    def _with_retries(self, make_frame):
        attempts = 1 + (0 if self.semantics == "maybe" else self.retries)
        last = None
        for attempt in range(attempts):
            frame = make_frame(attempt)
            if attempt:
                self.__bump(retries=1)
                _bump(retries=1)
                time.sleep(self.backoff_s * attempt)
            try:
                self.__bump(attempts=1)
                return self._roundtrip(frame)
            except (socket.timeout, TimeoutError) as e:
                self.__bump(timeouts=1)
                last = RpcTimeout(f"{self.host}:{self.port} timed out")
            except (ConnectionRefusedError,) as e:
                last = RpcUnavailable(f"{self.host}:{self.port} refused the connection")
            except (ConnectionError, OSError) as e:                # reset / closed: a lost message or a crashed server
                last = RpcError(f"connection lost: {e}")
        if isinstance(last, RpcError) and not isinstance(last, (RpcTimeout, RpcUnavailable)):
            raise RpcTimeout(str(last))
        raise last

    # ---- the public calls ----
    def call(self, method, *args, **kwargs):
        self.__bump(calls=1)
        _bump(calls=1)
        base_id = next(self._ids)
        sem = {"at_most_once": "amo", "at_least_once": "alo", "maybe": "maybe"}[self.semantics]

        def make(attempt):
            # at-most-once: the SAME id on every retry (so the server can recognise it); otherwise a fresh id
            cid = base_id if sem == "amo" else base_id * 1000 + attempt
            return {"id": cid, "cid": self.client_id, "m": method, "a": list(args), "k": kwargs, "sem": sem,
                    "codec": self.codec}

        reply = self._with_retries(make)
        if not reply["ok"]:
            e = reply["e"]
            raise RpcRemoteError(e["t"], e["m"])
        return reply["r"]

    def call_batch(self, calls):
        """calls: [(method, args_list, kwargs_dict), ...] -> list of results (exceptions returned, not raised)."""
        self.__bump(calls=len(calls), batches=1)
        _bump(calls=len(calls), batches=1)
        sem = {"at_most_once": "amo", "at_least_once": "alo", "maybe": "maybe"}[self.semantics]
        base = next(self._ids)
        reqs = [{"id": base * 1000 + i, "cid": self.client_id, "m": m, "a": list(a), "k": k, "sem": sem}
                for i, (m, a, k) in enumerate(calls)]
        reply = self._with_retries(lambda attempt: {"batch": reqs, "codec": self.codec})
        out = []
        for r in reply["batch"]:
            out.append(r["r"] if r["ok"] else RpcRemoteError(r["e"]["t"], r["e"]["m"]))
        return out

    def proxy(self, service=""):
        return RpcProxy(self, service)

    def snapshot(self):
        with self._slock:
            return dict(self.stats)


class RpcProxy:
    """stub.kv.get('x')  ->  client.call('kv.get', 'x')"""

    def __init__(self, client, prefix):
        self._client, self._prefix = client, prefix

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        full = f"{self._prefix}.{name}" if self._prefix else name
        sub = RpcProxy(self._client, full)

        class _Callable(RpcProxy):
            def __call__(inner, *a, **k):
                return self._client.call(full, *a, **k)
        return _Callable(self._client, full)


# =============================================================================
# Node-to-node RPC (used inside node processes by the DSM and the storage layer)
# =============================================================================

SIM_RTT_MS = {"edge": 2.0, "ran": 5.0, "core": 10.0, "cloud": 25.0}        # same figures as Milestone 8
TIER_BW_MBPS = {"edge": 150.0, "ran": 500.0, "core": 1000.0, "cloud": 5000.0}  # same as the node capacities
NODE_TIER = {"EDGE": "edge", "RAN": "ran", "CORE": "core", "CLOUD": "cloud"}
TIER_ORDER = {"edge": 0, "ran": 1, "core": 2, "cloud": 3}


class NetConfig:
    """Global knobs for the simulated network (the capstone sweeps these)."""

    def __init__(self, rtt_scale=1.0, bandwidth_cap_mbps=None):
        self.rtt_scale, self.bandwidth_cap_mbps = rtt_scale, bandwidth_cap_mbps

    def link(self, tier_a, tier_b):
        """Simulated link between two tiers: the FARTHER tier sets the round-trip time, the slower sets the bandwidth."""
        if tier_a is None or tier_b is None:
            return None
        rtt = max(SIM_RTT_MS[tier_a], SIM_RTT_MS[tier_b]) * self.rtt_scale
        bw = min(TIER_BW_MBPS[tier_a], TIER_BW_MBPS[tier_b])
        if self.bandwidth_cap_mbps:
            bw = min(bw, self.bandwidth_cap_mbps)
        return LinkModel(rtt_ms=rtt, bandwidth_mbps=bw)


class PeerDirectory:
    """Cached RpcClient per peer, created from the node's `peers` list. Calls to SELF have no simulated distance."""

    def __init__(self, self_name, self_type, peers, net=None, semantics="at_most_once", timeout=1.5):
        self.self_name = self_name
        self.net = net or NetConfig()
        self.addr = {n: (h, p) for n, h, p, t in peers}
        self.tier = {n: NODE_TIER[t] for n, h, p, t in peers}
        self.names = sorted(self.addr)
        self.self_tier = NODE_TIER[self_type]
        self.semantics, self.timeout = semantics, timeout
        self._clients = {}
        self._lock = threading.Lock()

    def reset_clients(self):
        with self._lock:
            for c in self._clients.values():
                c.close()
            self._clients.clear()

    def client(self, name):
        with self._lock:
            c = self._clients.get(name)
            if c is None:
                h, p = self.addr[name]
                link = None if name == self.self_name else self.net.link(self.self_tier, self.tier[name])
                c = RpcClient(h, p, semantics=self.semantics, timeout=self.timeout, retries=1, link=link)
                self._clients[name] = c
            return c

    def call(self, name, method, *args, **kw):
        return self.client(name).call(method, *args, **kw)
