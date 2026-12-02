"""
================================================================================
PRACTICAL 3 EXTENSION - Big Data Integration + Power BI Dashboard
================================================================================
System: Distributed 5G/6G Network Service Platform (Theme 1)
Extends: Milestone 11 (RPC and Distributed Shared Memory) and Milestone 12 (Distributed File System and Capstone)

Same framework and pattern as every earlier extension (common/spark_utils.py, common/big_data_layer.py,
common/powerbi_export.py), the same Lambda Architecture, files prefixed m11_ / m12_ in the ONE shared
results/powerbi/ folder, feeding the ONE growing Power BI dashboard.

    [BATCH LAYER]   Apache Spark (applyInPandas: Spark distributes the groups, one Python function per group)
                      * 100,000 RPC calls x 14 loss scenarios x 3 call semantics (M11)
                      * 300,000 DSM operations replayed under 3 coherence protocols (M11)
                      * 1.8 million block placements -> durability under node and tier failures (M12)
                      * 300,000 file reads replayed through 16 cache configurations (M12)
                          |
    [SPEED LAYER]    The live M11 and M12 experiments (their saved results are reused; re-run only if missing).
                     Their MEASURED per-operation costs calibrate the batch models.
                          |
    [SERVING LAYER]  Batch + live results merged into results/powerbi/m11_*.csv, m12_*.csv
                          |
    [PRESENTATION]   The SAME Power BI dashboard gains new pages (project-root POWERBI_DASHBOARD_GUIDE.md)

Engine: Spark when pyspark is installed and works; otherwise the identical per-group function runs in pandas
(the log says which). Force one with  --engine spark  or  --engine pandas.

Run:
    python -m practical3_m11_m12.practical3_bigdata_extension
================================================================================
"""

import sys
import os
import json

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from common.big_data_layer import run_rpc_dsm_batch_layer, run_storage_batch_layer
from common.powerbi_export import write_csv, POWERBI_DIR

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
M11_JSON = os.path.join(RESULTS_DIR, "milestone11_rpc_dsm.json")
M12S_JSON = os.path.join(RESULTS_DIR, "milestone12_storage.json")
M12C_JSON = os.path.join(RESULTS_DIR, "milestone12_capstone.json")
N_ROWS = 100_000


def clean(rows):
    """NaN -> blank, so no CSV column mixes numbers and the text 'nan' (Power BI would type it as text)."""
    return [{k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()} for r in rows]


def log(tag, msg):
    print(f"[{tag}] {msg}")


def load_or_run_live():
    if os.path.exists(M11_JSON):
        log("SPEED", "Using saved live Milestone 11 results.")
        m11 = json.load(open(M11_JSON))
    else:
        log("SPEED", "Milestone 11 results not found -- running the live RPC/DSM experiments now ...")
        from practical3_m11_m12.milestone11_rpc_dsm import run as run_m11
        m11 = run_m11()
    if os.path.exists(M12S_JSON):
        log("SPEED", "Using saved live Milestone 12 storage results.")
        m12s = json.load(open(M12S_JSON))
    else:
        log("SPEED", "Milestone 12 storage results not found -- running them now ...")
        from practical3_m11_m12.milestone12_dfs_capstone import storage_part
        m12s = storage_part()
        json.dump(m12s, open(M12S_JSON, "w"), indent=2, default=str)
    if os.path.exists(M12C_JSON):
        log("SPEED", "Using saved live Milestone 12 capstone results.")
        m12c = json.load(open(M12C_JSON))
    else:
        log("SPEED", "Milestone 12 capstone results not found -- running the quick capstone sweep now ...")
        from practical3_m11_m12.milestone12_dfs_capstone import run_sweeps, run_default_pair
        m12c = {"headline": run_default_pair(), "runs": run_sweeps(quick=True)}
        json.dump(m12c, open(M12C_JSON, "w"), indent=2, default=str)
    return m11, m12s, m12c


# ---------------------------------------------------------------------------
# [SERVING LAYER] Milestone 11
# ---------------------------------------------------------------------------

def export_m11(m11, batch):
    write_csv("m11_live_communication.csv", m11["communication"])
    write_csv("m11_live_call_semantics.csv", m11["semantics"])
    write_csv("m11_live_dsm_protocols.csv", m11["dsm_protocols"])
    write_csv("m11_live_dsm_staleness.csv", m11["dsm_staleness"])
    write_csv("m11_live_false_sharing.csv", m11["false_sharing"])
    write_csv("m11_live_synchronisation.csv", m11["synchronisation"])
    f = m11["failure"]
    write_csv("m11_live_rpc_failure.csv", [{"event": "server crashed", "outcome": f["error_after_crash"], "milliseconds": f["time_to_error_ms"]},
                                           {"event": "failover to a replica", "outcome": "answered", "milliseconds": f["failover_total_ms"]},
                                           {"event": "first call after restart", "outcome": "answered", "milliseconds": f["first_call_after_restart_ms"]}])
    write_csv("m11_batch_call_semantics.csv", clean(batch["call_semantics"]))
    write_csv("m11_batch_dsm_protocols.csv", batch["dsm_protocols"])
    log("SERVING", "Exported 9 Milestone 11 files (m11_live_communication, m11_live_call_semantics, m11_live_dsm_protocols, "
                    "m11_live_dsm_staleness, m11_live_false_sharing, m11_live_synchronisation, m11_live_rpc_failure, "
                    "m11_batch_call_semantics, m11_batch_dsm_protocols)")


# ---------------------------------------------------------------------------
# [SERVING LAYER] Milestone 12
# ---------------------------------------------------------------------------

def export_m12(m12s, m12c, batch):
    write_csv("m12_live_write_path.csv", m12s["write_path"])
    write_csv("m12_live_read_ablation.csv", m12s["read_ablation"])
    write_csv("m12_live_placement_r1.csv", [{"policy": r["policy"], "mean_ms": r["mean_ms"], "p95_ms": r["p95_ms"], "files": r["files"],
                                             **{f"served_{k}_percent": v for k, v in r["served_by_tier_percent"].items()}}
                                            for r in m12s["placement_r1"]])
    rows = []
    for r in m12s["replication_vs_loss"]:
        for scen in ("one_node_down", "two_nodes_down"):
            rows.append({"replication": r["replication"], "scenario": scen, "files": r["files"],
                         "unreadable": r[scen]["unreadable"], "readable": r[scen]["readable"],
                         "unreadable_percent": round(100 * r[scen]["unreadable"] / r["files"], 1)})
    write_csv("m12_live_replication_vs_loss.csv", rows)
    rr = m12s["re_replication"]
    write_csv("m12_live_re_replication.csv", [{k: v for k, v in rr.items() if not isinstance(v, dict)}])
    write_csv("m12_live_namenode_failover.csv", [{k: v for k, v in r.items() if not isinstance(v, dict)} for r in m12s["namenode_failover"]])
    a = m12s["atomicity"]
    k, c = a["kill_replica_midwrite"], a["silent_corruption"]
    write_csv("m12_live_atomicity.csv", [
        {"test": "replica killed mid-write", "attempted": k["files_attempted"], "succeeded": k["files_committed"],
         "aborted_rounds": k["aborted_2pc_rounds"], "leftover_staged_blocks": sum(k["staged_blocks_left_on_survivors"].values()),
         "partial_files_visible": k["any_partial_file_visible"]},
        {"test": "silent corruption of one replica", "attempted": 1, "succeeded": int(c["read_still_correct"]),
         "aborted_rounds": 0, "leftover_staged_blocks": 0, "partial_files_visible": False}])

    runs = m12c["runs"] + [dict(r, factor="default", level="default") for r in m12c["headline"].values()]
    flat, byc, fev = [], [], []
    for r in runs:
        base = {"factor": r["factor"], "level": str(r["level"]), "system": r["system"]}   # level is always text: it mixes numbers and labels
        u, cs, co = r["utilization_max"], r["consistency"], r["coordination"]
        flat.append({**base, "requests": r["requests"], "ok": r["ok"], "request_availability": r["request_availability"],
                     "throughput_ops_per_s": r["throughput_ops_per_s"], "goodput_mb_per_s": r["goodput_mb_per_s"],
                     "mean_latency_ms": r["mean_latency_ms"], "p50_latency_ms": r["p50_latency_ms"], "p95_latency_ms": r["p95_latency_ms"],
                     "p99_latency_ms": r["p99_latency_ms"], "jitter_ms": r["jitter_ms"],
                     "cpu_mean": u["cpu"]["mean_of_nodes"], "cpu_peak": u["cpu"]["peak_any_node"],
                     "memory_mean": u["memory"]["mean_of_nodes"], "memory_peak": u["memory"]["peak_any_node"],
                     "bandwidth_mean": u["bandwidth"]["mean_of_nodes"], "bandwidth_peak": u["bandwidth"]["peak_any_node"],
                     "edge_served_block_fraction": r["edge_served_block_fraction"],
                     "node_failures_injected": r["node_failures_injected"], "failures_recovered": r["failures_recovered"],
                     "mttr_s": r["mttr_s"], "redundancy_restored_s": r["redundancy_restored_s"], "node_availability": r["node_availability"],
                     "failure_rate_percent": round(100 * (1 - r["request_availability"]), 3),
                     "stale_session_read_rate": cs["stale_session_read_rate"], "corrupt_replicas": cs["corrupt_or_unreadable_replicas"],
                     "cdr_verified": cs["cdr_files_verified_readable"], "cdr_checked": cs["cdr_checked"],
                     "coordination_msgs_per_request": co["coordination_msgs_per_request"], "journal_msgs": co["namenode_journal_msgs"],
                     "twopc_messages": co["twopc_messages"], "dsm_msgs": co["dsm_internode_msgs"], "elections": co["elections"],
                     "write_aborts": co["write_aborts"], "wall_s": r["wall_s"]})
        for cls, m in r["by_class"].items():
            byc.append({**base, "request_class": cls, **m})
        for e in r["failure_events"]:
            fev.append({**base, **{k: (v if not isinstance(v, dict) else json.dumps(v)) for k, v in e.items()}})
    write_csv("m12_live_capstone_sweeps.csv", flat)
    write_csv("m12_live_capstone_by_class.csv", byc)
    fields = list(dict.fromkeys(k for row in fev for k in row))          # events carry different optional fields
    write_csv("m12_live_capstone_failure_events.csv", [{k: row.get(k) for k in fields} for row in fev], fieldnames=fields)
    write_csv("m12_batch_durability.csv", clean(batch["durability"]))
    write_csv("m12_batch_cache_model.csv", clean(batch["cache_model"]))
    log("SERVING", "Exported 12 Milestone 12 files (m12_live_write_path, m12_live_read_ablation, m12_live_placement_r1, "
                    "m12_live_replication_vs_loss, m12_live_re_replication, m12_live_namenode_failover, m12_live_atomicity, "
                    "m12_live_capstone_sweeps, m12_live_capstone_by_class, m12_live_capstone_failure_events, "
                    "m12_batch_durability, m12_batch_cache_model)")


def main():
    engine = "auto"
    if "--engine" in sys.argv:
        engine = sys.argv[sys.argv.index("--engine") + 1]
    m11, m12s, m12c = load_or_run_live()

    d90 = {r["mode"]: r for r in m11["dsm_protocols"] if r["read_ratio"] == 0.9}
    live11 = {"remote_read_ms": d90["none"]["mean_read_ms"], "cache_hit_ms": 0.1,
              "write_ms": {m: d90[m]["mean_write_ms"] for m in d90}}
    log("BATCH", f"[BIG DATA] {N_ROWS:,} RPC calls and 3 x {N_ROWS:,} DSM operations (M11), calibrated by the live per-operation costs "
                  f"(remote read {live11['remote_read_ms']} ms, write {live11['write_ms']}) ...")
    b11 = run_rpc_dsm_batch_layer(n_rows=N_ROWS, live=live11, engine=engine)
    log("BATCH", f"  engine(s): {', '.join(b11['engines_used'])};  {b11['semantics_evaluations']:,} call-semantics evaluations and "
                  f"{b11['dsm_evaluations']:,} DSM protocol evaluations")
    for r in b11["call_semantics"]:
        if r["fault"] == "reply_lost" and r["loss_rate"] in (0.1, 0.3):
            log("BATCH", f"    reply loss {r['loss_rate']*100:3.0f}%  {r['semantics']:13s}: effect happens twice for {r['overcount_rate']*100:5.1f}% of calls, "
                          f"mean {r['applied_per_call']:.3f} executions per call, {r['success_rate']*100:5.1f}% of calls answered")
    for r in b11["dsm_protocols"]:
        if r["read_ratio"] == 0.99:
            log("BATCH", f"    99% reads  {r['protocol']:10s}: hit rate {r['hit_rate']*100:5.1f}%  remote messages/op {r['remote_messages_per_op']:.3f}  "
                          f"mean latency {r['mean_latency_ms']} ms")

    wp = m12s["write_path"]
    ab = {r["configuration"]: r for r in m12s["read_ablation"]}
    nn_ms = sum(r["allocate_ms"] for r in wp) / len(wp)
    edge_hit = next(r for k, r in ab.items() if k.startswith("PROPOSED"))["mean_ms"]
    base_total = next(r for k, r in ab.items() if k.startswith("baseline"))["mean_ms"]
    live12 = {"nn_lookup_ms": round(nn_ms, 2), "edge_hit_ms": edge_hit, "block_miss_ms": round(max(0.5, base_total - nn_ms - edge_hit), 2)}
    log("BATCH", f"[BIG DATA] {N_ROWS:,} blocks x 18 placement configurations and 3 x {N_ROWS:,} reads (M12), calibrated by the live "
                  f"costs {live12} ...")
    b12 = run_storage_batch_layer(n_rows=N_ROWS, live=live12, engine=engine)
    log("BATCH", f"  engine(s): {', '.join(b12['engines_used'])};  {b12['durability_evaluations']:,} block placements, "
                  f"{b12['cache_evaluations']:,} cache evaluations")
    for r in b12["durability"]:
        if r["nodes"] == 50 and r["replication"] in (1, 2, 3) and r["scenario"].startswith("3 random"):
            log("BATCH", f"    50 nodes, r={r['replication']}, {r['policy']:10s}, {r['scenario']}: {r['loss_fraction']*100:7.4f}% of blocks lose every copy "
                          f"(formula {r['analytic_loss_fraction']*100:7.4f}%)")
    for r in b12["durability"]:
        if r["nodes"] == 50 and r["replication"] == 3 and r["scenario"] == "whole edge tier fails":
            log("BATCH", f"    50 nodes, r=3, {r['policy']:10s}: whole EDGE tier fails -> {r['loss_fraction']*100:.4f}% blocks lost")
    for r in b12["cache_model"]:
        if r["zipf_s"] == 1.1 and r["meta_ttl_s"] in (0.0, 5.0) and r["edge_cache_objects"] in (100, 1000):
            log("BATCH", f"    Zipf 1.1, cache {r['edge_cache_objects']:4d} objects, metadata TTL {r['meta_ttl_s']:4.0f}s: block hit "
                          f"{r['block_hit_rate']*100:5.1f}%  metadata hit {r['meta_hit_rate']*100:5.1f}%  mean {r['mean_latency_ms']:.2f} ms")

    export_m11(m11, b11)
    export_m12(m12s, m12c, b12)
    with open(os.path.join(RESULTS_DIR, "bigdata_extension_summary.json"), "w") as f:
        json.dump({"n_rows": N_ROWS, "m11_batch": b11, "m12_batch": b12}, f, indent=2, default=str)
    log("SERVING", f"All Power BI CSVs written to: {POWERBI_DIR}")
    log("SERVING", "PRACTICAL 3 BIG DATA + POWER BI EXTENSION COMPLETE.")


if __name__ == "__main__":
    main()
