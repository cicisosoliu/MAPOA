"""
Experiment: Full MAPOA Evaluation
===================================
Runs the end-to-end MAPOA pipeline on FinalDataSet.csv and
saves a detailed results JSON to results/mapoa_experiment.json.

Usage:
    python experiments/run_mapoa.py [--data PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mapoa.config import DEFAULT_DATASET, RESULTS_DIR
from mapoa.pipeline import MAPOAPipeline
from mapoa.utils import load_dataset, get_logger

logger = get_logger("EXP-MAPOA")


def main(data_path: str = DEFAULT_DATASET):
    logger.info("Loading dataset from: %s", data_path)
    df = load_dataset(data_path)
    logger.info("Dataset: %d records (REAL=%d, FAKE=%d)",
                len(df), (df.label == 0).sum(), (df.label == 1).sum())

    t0 = time.perf_counter()
    pipeline = MAPOAPipeline(verbose=True)
    results = pipeline.run(df)
    elapsed = time.perf_counter() - t0

    # ── Build output record ────────────────────────────────────────────────
    output = {
        "experiment": "MAPOA Full Pipeline",
        "dataset": os.path.basename(data_path),
        "n_records": len(df),
        "runtime_seconds": round(elapsed, 3),
        "metrics": {
            "alert_precision":    round(results["precision"], 4),
            "alert_recall":       round(results["recall"], 4),
            "alert_f1":           round(results["alert_f1"], 4),
            "false_alert_rate":   round(results["false_alert_rate"], 6),
            "entity_linkage_f1":  round(results["entity_f1"], 4),
            "brier_score":        round(results["brier_score"], 4),
            "ece":                round(results["ece"], 4),
        },
        "verification": {
            "n_accepted":  results["n_accepted"],
            "n_rejected":  results["n_rejected"],
            "n_deferred":  results["n_deferred"],
        },
        "governance": {
            "provenance_entries": results["provenance_entries"],
            "compliance_status":  results.get("compliance_report", {}).get("overall_status", "N/A"),
        },
        "dca_stats":  results.get("train_output", {}).get("stats", {}),
        "pipeline_report": results.get("pipeline_report", {}),
    }

    # ── Save ───────────────────────────────────────────────────────────────
    out_path = os.path.join(RESULTS_DIR, "mapoa_experiment.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    logger.info("Results saved to: %s", out_path)

    # ── Print key metrics ──────────────────────────────────────────────────
    print("\n" + "━" * 52)
    print("  MAPOA Experiment Results")
    print("━" * 52)
    for k, v in output["metrics"].items():
        print(f"  {k:<25}: {v}")
    print("━" * 52)
    print(f"  Runtime: {elapsed:.2f}s  |  Provenance: {results['provenance_entries']} entries")
    print("━" * 52)

    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MAPOA pipeline experiment")
    parser.add_argument("--data", default=DEFAULT_DATASET, help="Path to dataset CSV")
    args = parser.parse_args()
    main(args.data)
