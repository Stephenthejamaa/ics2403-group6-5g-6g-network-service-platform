"""
dsm.py
------
[MILESTONE 11 - RPC and Distributed Shared Memory]

DISTRIBUTED SHARED MEMORY: every node can read and write the same named variables ("obj:17") as if they were
ordinary memory, although the variables live on different machines. In a 5G core this is the UE context /
session state that a handover needs on the NEW cell as well as the old one.

Design: HOME-BASED, PAGE-GRANULAR coherence (the classic software-DSM design):

  * Keys are grouped into PAGES (page_size keys per page). Each page has a HOME node (a hash of the page id).
    The home holds the master copy and a COPYSET (which nodes hold a cached copy).
  * Any node can cache a page it has read. Caching makes repeated reads local -- but then the copies must
    be kept coherent. Three protocols are implemented so they can be compared:

      "none"        NO caching. Every read and write is one RPC to the home. Always consistent, always slow.
                    (the BASELINE)
      "invalidate"  WRITE-INVALIDATE, strong consistency. Before a write completes, the home tells every
                    cached copy to discard the page and waits for the acknowledgements. A read after the
                    write can never see old data. Costs one extra round of messages per write.
      "update"      WRITE-UPDATE, eventual consistency. The home pushes the new value to the copies AFTER
                    acknowledging the writer. Writes are fast; a reader may see an old value for a short time.

  * SYNCHRONISATION: distributed locks live at the home of the lock's name and reuse the Milestone 6
    LockManager. A second primitive, fetch_add, is an ATOMIC read-modify-write executed AT the home in one
    RPC -- the proposed alternative to lock / read / write / unlock (4+ RPCs).

Race handled: a reader can fetch a page just before a write and install it just after the invalidation
arrives. Each invalidation therefore carries the page's NEW version; a fetched copy older than the newest
invalidation seen is not installed.

Everything below runs INSIDE each node process and talks to the other nodes over the Milestone 11 RPC layer.
"""

import collections
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor

MODES = ("none", "invalidate", "update")


def _crc(s):
    return zlib.crc32(str(s).encode("utf-8"))


class DsmAgent:
    def __init__(self, node, peerdir):
        self.node, self.peers = node, peerdir
        self.mode, self.page_size = "invalidate", 8
        self.pages = {}                         # HOME role:  page -> {"data","version","copyset","lock"}
        self._pages_lock = threading.Lock()
        self.cache = {}                         # CACHE role: page -> {"data","version"}
        self.min_valid = {}                     # page -> newest version an invalidation announced
        self._cache_lock = threading.Lock()
        self.counters = collections.Counter()
        self._pool = ThreadPoolExecutor(max_workers=16)

    # ------------------------------------------------------------------ placement
    def page_of(self, key):
        try:
            idx = int(str(key).rsplit(":", 1)[1])
            return f"p{idx // self.page_size}"
        except (IndexError, ValueError):
            return f"h{_crc(key) % 64}"

    def home_of(self, key_or_page, is_page=False):
        page = key_or_page if is_page else self.page_of(key_or_page)
        names = self.peers.names
        return names[_crc(page) % len(names)]

    def _page(self, page):
        with self._pages_lock:
            p = self.pages.get(page)
            if p is None:
                p = self.pages[page] = {"data": {}, "version": 0, "copyset": set(), "lock": threading.Lock()}
            return p

    def _call(self, name, method, *a):
        """Call a peer's DSM method; calls to ourselves are plain function calls (no network)."""
        if name == self.node.name:
            return getattr(self, method.split(".", 1)[1])(*a)
        self.counters["msgs_sent"] += 1
        return self.peers.call(name, method, *a)

    # ------------------------------------------------------------------ control
    def configure(self, mode="invalidate", page_size=8):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode, self.page_size = mode, int(page_size)
        self.reset()
        return {"mode": self.mode, "page_size": self.page_size}

    def reset(self):
        with self._pages_lock:
            self.pages.clear()
        with self._cache_lock:
            self.cache.clear()
            self.min_valid.clear()
        self.counters.clear()
        return True

    def stats(self):
        return dict(self.counters)

    # ------------------------------------------------------------------ application API (called on ANY node)
    def read(self, key):
        page = self.page_of(key)
        home = self.home_of(page, True)
        self.counters["reads"] += 1
        if self.mode == "none":
            self.counters["read_remote"] += 1
            return self._call(home, "dsm.h_read", key)
        with self._cache_lock:
            c = self.cache.get(page)
            if c is not None and key in c["data"]:
                self.counters["read_hits"] += 1
                return {"value": c["data"][key], "version": c["version"], "src": "cache"}
        if home == self.node.name:                     # we ARE the home: the master copy is always valid
            self.counters["read_local_home"] += 1
            return self.h_read(key)
        self.counters["read_misses"] += 1
        reply = self._call(home, "dsm.h_fetch", page, self.node.name)
        with self._cache_lock:
            if reply["version"] >= self.min_valid.get(page, 0):       # not made stale by a racing invalidation
                self.cache[page] = {"data": dict(reply["data"]), "version": reply["version"]}
            else:
                self.counters["fetch_discarded_stale"] += 1
        return {"value": reply["data"].get(key), "version": reply["version"], "src": "home"}

    def write(self, key, value):
        page = self.page_of(key)
        home = self.home_of(page, True)
        self.counters["writes"] += 1
        return self._call(home, "dsm.h_write", key, value, self.node.name)

    def fetch_add(self, key, delta=1):
        """ATOMIC read-modify-write at the home: one RPC, no lock, no lost updates."""
        page = self.page_of(key)
        self.counters["atomic_ops"] += 1
        return self._call(self.home_of(page, True), "dsm.h_fetch_add", key, delta)

    def acquire(self, name, owner, timeout=15.0):
        self.counters["lock_acquires"] += 1
        return self._call(self.home_of(name), "dsm.h_lock_acquire", name, owner, timeout)

    def release(self, name, owner):
        return self._call(self.home_of(name), "dsm.h_lock_release", name, owner)

    # ------------------------------------------------------------------ HOME role
    def h_read(self, key):
        p = self._page(self.page_of(key))
        with p["lock"]:
            return {"value": p["data"].get(key), "version": p["version"], "src": "home"}

    def h_fetch(self, page, requester):
        p = self._page(page)
        with p["lock"]:
            p["copyset"].add(requester)
            self.counters["pages_served"] += 1
            return {"data": dict(p["data"]), "version": p["version"]}

    def _apply(self, p, key, value):
        p["data"][key] = value
        p["version"] += 1

    def h_write(self, key, value, writer):
        page = self.page_of(key)
        p = self._page(page)
        with p["lock"]:
            self._apply(p, key, value)
            v = p["version"]
            targets = list(p["copyset"])
            if self.mode == "invalidate":
                # strong consistency: no write completes until every cached copy is gone
                futs = [self._pool.submit(self._safe_call, t, "dsm.invalidate", page, v) for t in targets]
                for f in futs:
                    f.result()
                self.counters["invalidations_sent"] += len(targets)
                p["copyset"].clear()
            elif self.mode == "update":
                for t in targets:                       # eventual consistency: push AFTER acknowledging the writer
                    self._pool.submit(self._safe_call, t, "dsm.update", page, key, value, v)
                self.counters["updates_sent"] += len(targets)
        return {"version": v, "copies_touched": len(targets) if self.mode != "none" else 0}

    def h_fetch_add(self, key, delta):
        page = self.page_of(key)
        p = self._page(page)
        with p["lock"]:
            new = (p["data"].get(key) or 0) + delta
            self._apply(p, key, new)
            v = p["version"]
            if self.mode == "invalidate":
                targets = list(p["copyset"])
                futs = [self._pool.submit(self._safe_call, t, "dsm.invalidate", page, v) for t in targets]
                for f in futs:
                    f.result()
                self.counters["invalidations_sent"] += len(targets)
                p["copyset"].clear()
            elif self.mode == "update":
                for t in list(p["copyset"]):
                    self._pool.submit(self._safe_call, t, "dsm.update", page, key, new, v)
        return new

    def _safe_call(self, name, method, *a):
        try:
            return self._call(name, method, *a)
        except Exception:
            self.counters["peer_unreachable"] += 1      # a dead cache holder must not block a write forever
            return None

    # ------------------------------------------------------------------ CACHE role (messages from a home)
    def invalidate(self, page, version):
        with self._cache_lock:
            self.cache.pop(page, None)
            self.min_valid[page] = max(self.min_valid.get(page, 0), version)
        self.counters["invalidations_received"] += 1
        return True

    def update(self, page, key, value, version):
        with self._cache_lock:
            c = self.cache.get(page)
            if c is not None and version > c["version"]:
                c["data"][key] = value
                c["version"] = version
        self.counters["updates_received"] += 1
        return True

    # ------------------------------------------------------------------ locks (Milestone 6 LockManager at the home)
    def h_lock_acquire(self, name, owner, timeout):
        return self.node.lock_manager.acquire(f"dsm:{name}", owner, timeout=timeout, poll_interval=0.002)

    def h_lock_release(self, name, owner):
        self.node.lock_manager.release(f"dsm:{name}", owner)
        return True
