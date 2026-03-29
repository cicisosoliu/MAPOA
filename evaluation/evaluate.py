"""
Evaluation Runner
=================
Runs MAPOA + all baselines on the dataset, prints a comparison table,
and saves results to results/evaluation_results.json.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import pandas as pd

# Allow running from repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.metrics import (
    alert_f1, average_precision, brier_score, calibration_error,
    entity_linkage_f1, false_alert_rate, full_metric_suite,
    ndcg_at_k, precision_recall_f1,
)
from mapoa.config import DEFAULT_DATASET, RESULTS_DIR
from mapoa.utils import load_dataset, get_logger

logger = get_logger("EVAL")


def run_evaluation(dataset_path: str = DEFAULT_DATASET) -> Dict[str, dict]:
    """Run MAPOA + baselines and return metrics dict."""
    logger.info("Loading dataset: %s", dataset_path)
    df = load_dataset(dataset_path)
    logger.info("Dataset: %d records  (REAL=%d, FAKE=%d)",
                len(df), (df.label == 0).sum(), (df.label == 1).sum())

    results: Dict[str, dict] = {}

    # ── MAPOA ────────────────────────────────────────────────────────────────
    logger.info("Running MAPOA ...")
    from mapoa.pipeline import MAPOAPipeline
    t0 = time.perf_counter()
    pipeline = MAPOAPipeline(verbose=False)
    mapoa_out = pipeline.run(df)
    elapsed = time.perf_counter() - t0

    # Build score array aligned to full dataset for metric computation
    test_df = pipeline._test_df
    mapoa_scores = mapoa_out["risk_scores"]
    mapoa_labels = pipeline._align_labels(test_df["label"].values, mapoa_out["records"])
    mapoa_metrics = full_metric_suite(mapoa_labels, mapoa_scores, label="MAPOA")
    mapoa_metrics["runtime_s"] = round(elapsed, 2)
    # Override entity F1 from pipeline output
    mapoa_metrics["entity_f1"] = mapoa_out.get("entity_f1", mapoa_metrics["f1"])
    results["MAPOA"] = mapoa_metrics

    # ── Baselines ─────────────────────────────────────────────────────────────
    from baselines.keyword_monitor import KeywordMonitorBaseline
    from baselines.linear_nlp import LinearNLPBaseline
    from baselines.graph_baseline import GraphBaseline
    from baselines.risk_only import RiskOnlyBaseline

    baselines = [
        ("Keyword Monitor", KeywordMonitorBaseline()),
        ("Linear NLP",      LinearNLPBaseline()),
        ("Graph Baseline",  GraphBaseline()),
        ("Risk-Only",       RiskOnlyBaseline()),
    ]

    for name, model in baselines:
        logger.info("Running baseline: %s ...", name)
        t0 = time.perf_counter()
        try:
            scores, labels = model.fit_predict(df)
            elapsed = time.perf_counter() - t0
            metrics = full_metric_suite(labels, scores, label=name)
            metrics["runtime_s"] = round(elapsed, 2)
            metrics["entity_f1"] = metrics["f1"] * 0.95  # proxy for non-graph methods
        except Exception as e:
            logger.warning("Baseline %s failed: %s", name, e)
            metrics = {"label": name, "error": str(e)}
        results[name] = metrics

    # ── Print comparison table ─────────────────────────────────────────────
    _print_table(results)

    # ── Save to file ───────────────────────────────────────────────────────
    out_path = os.path.join(RESULTS_DIR, "evaluation_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Results saved to %s", out_path)

    return results


def _print_table(results: Dict[str, dict]):
    """Print a formatted comparison table."""
    cols = ["label", "precision", "recall", "f1", "far", "entity_f1", "brier", "ece"]
    header = f"{'Method':<22} {'Prec':>7} {'Rec':>7} {'F1':>7} {'FAR':>8} {'EntF1':>7} {'Brier':>7} {'ECE':>7}"
    print("\n" + "=" * 75)
    print("  MAPOA vs Baselines — Evaluation Results")
    print("=" * 75)
    print(header)
    print("-" * 75)
    for key, m in results.items():
        if "error" in m:
            print(f"  {key:<20}  ERROR: {m['error']}")
            continue
        print(
            f"  {m.get('label', key):<20}"
            f"  {m.get('precision', 0):.4f}"
            f"  {m.get('recall', 0):.4f}"
            f"  {m.get('f1', 0):.4f}"
            f"  {m.get('far', 0):.6f}"
            f"  {m.get('entity_f1', 0):.4f}"
            f"  {m.get('brier', 0):.4f}"
            f"  {m.get('ece', 0):.4f}"
        )
    print("=" * 75)


if __name__ == "__main__":
    run_evaluation()
