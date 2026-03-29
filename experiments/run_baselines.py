"""
Experiment: Baselines Comparison
==================================
Runs all four baselines and MAPOA, then prints and saves a comparison table.

Usage:
    python experiments/run_baselines.py [--data PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from baselines.graph_baseline import GraphBaseline
from baselines.keyword_monitor import KeywordMonitorBaseline
from baselines.linear_nlp import LinearNLPBaseline
from baselines.risk_only import RiskOnlyBaseline
from evaluation.metrics import bootstrap_significance, full_metric_suite, alert_f1
from mapoa.config import DEFAULT_DATASET, RESULTS_DIR
from mapoa.pipeline import MAPOAPipeline
from mapoa.utils import get_logger, load_dataset

logger = get_logger("EXP-BASELINES")

COLUMNS = ["precision", "recall", "f1", "far", "brier", "ece", "ap"]


def main(data_path: str = DEFAULT_DATASET):
    df = load_dataset(data_path)
    logger.info("Dataset loaded: %d records", len(df))

    all_results: Dict[str, dict] = {}
    all_scores: Dict[str, tuple] = {}   # {name: (scores, labels)}

    # ── MAPOA ────────────────────────────────────────────────────────────────
    logger.info("Running MAPOA ...")
    t0 = time.perf_counter()
    pipeline = MAPOAPipeline(verbose=False)
    mapoa_out = pipeline.run(df)
    elapsed = time.perf_counter() - t0

    scores_mapoa = mapoa_out["risk_scores"]
    labels_mapoa = pipeline._align_labels(
        pipeline._test_df["label"].values, mapoa_out["records"]
    )
    all_scores["MAPOA"] = (scores_mapoa, labels_mapoa)
    m = full_metric_suite(labels_mapoa, scores_mapoa, label="MAPOA")
    m["runtime_s"] = round(elapsed, 2)
    all_results["MAPOA"] = m

    # ── Baselines ────────────────────────────────────────────────────────────
    baselines = {
        "Keyword Monitor": KeywordMonitorBaseline(),
        "Linear NLP":      LinearNLPBaseline(),
        "Graph Baseline":  GraphBaseline(),
        "Risk-Only":       RiskOnlyBaseline(),
    }

    for name, model in baselines.items():
        logger.info("Running: %s ...", name)
        t0 = time.perf_counter()
        try:
            scores, labels = model.fit_predict(df)
            elapsed = time.perf_counter() - t0
            all_scores[name] = (scores, labels)
            m = full_metric_suite(labels, scores, label=name)
            m["runtime_s"] = round(elapsed, 2)
            all_results[name] = m
        except Exception as e:
            logger.warning("%s error: %s", name, e)
            all_results[name] = {"label": name, "error": str(e)}

    # ── Bootstrap significance vs. Graph Baseline ────────────────────────────
    if "Graph Baseline" in all_scores and "MAPOA" in all_scores:
        graph_scores, graph_labels = all_scores["Graph Baseline"]
        mapoa_scores, mapoa_labels = all_scores["MAPOA"]

        # Use shared labels (same test set size may differ slightly)
        min_n = min(len(graph_labels), len(mapoa_labels))
        p_val, sig = bootstrap_significance(
            lambda y, s: alert_f1(y, s),
            mapoa_labels[:min_n],
            mapoa_scores[:min_n],
            graph_scores[:min_n],
            n_resamples=1000,
        )
        all_results["MAPOA"]["vs_graph_p_value"] = round(p_val, 4)
        all_results["MAPOA"]["vs_graph_significant"] = sig
        logger.info(
            "Bootstrap test MAPOA vs Graph: p=%.4f  significant=%s", p_val, sig
        )

    # ── Print table ───────────────────────────────────────────────────────────
    _print_comparison(all_results)

    # ── Save ──────────────────────────────────────────────────────────────────
    out_path = os.path.join(RESULTS_DIR, "baselines_comparison.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info("Saved to %s", out_path)
    return all_results


def _print_comparison(results: Dict[str, dict]):
    header = (
        f"{'Method':<22} {'Prec':>7} {'Rec':>7} {'F1':>7} "
        f"{'FAR':>9} {'Brier':>7} {'ECE':>7} {'Time(s)':>8}"
    )
    print("\n" + "═" * 75)
    print("  Baselines Comparison")
    print("═" * 75)
    print(header)
    print("─" * 75)
    for key, m in results.items():
        if "error" in m:
            print(f"  {key:<20}  ERROR: {m['error']}")
            continue
        print(
            f"  {m.get('label', key):<20}"
            f"  {m.get('precision', 0):.4f}"
            f"  {m.get('recall', 0):.4f}"
            f"  {m.get('f1', 0):.4f}"
            f"  {m.get('far', 0):.7f}"
            f"  {m.get('brier', 0):.4f}"
            f"  {m.get('ece', 0):.4f}"
            f"  {m.get('runtime_s', 0):>8.2f}"
        )
    print("═" * 75)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DEFAULT_DATASET)
    args = parser.parse_args()
    main(args.data)
