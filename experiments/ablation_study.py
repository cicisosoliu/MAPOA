"""
Experiment: Ablation Study
============================
Systematically removes architectural components to quantify each
component's contribution to overall pipeline performance.

Paper §IV-E ablation variants:
  1. Full MAPOA
  2. w/o Graph (entity resolution disabled)
  3. w/o Supervisor Coordination (Verifier disabled)
  4. w/o Uncertainty Term (U_s set to zero)
  5. w/o Full Provenance (provenance log disabled)

Usage:
    python experiments/ablation_study.py [--data PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.metrics import alert_f1, false_alert_rate, precision_recall_f1
from mapoa.config import DEFAULT_DATASET, ERA_CONFIG, EVAL_CONFIG, RESULTS_DIR, VA_CONFIG
from mapoa.utils import get_logger, load_dataset

logger = get_logger("ABLATION")


# ── Ablation pipeline variants ────────────────────────────────────────────────

def run_full_mapoa(df: pd.DataFrame) -> dict:
    """Full MAPOA — all components active."""
    from mapoa.pipeline import MAPOAPipeline
    pipeline = MAPOAPipeline(verbose=False)
    out = pipeline.run(df)
    labels = pipeline._align_labels(pipeline._test_df["label"].values, out["records"])
    return _metrics(labels, out["risk_scores"], "Full MAPOA")


def run_without_graph(df: pd.DataFrame) -> dict:
    """Remove entity resolution graph (ERA disabled → no graph centrality)."""
    from mapoa.agents.data_collector import DataCollectorAgent
    from mapoa.agents.preprocessor import PreprocessorFeatureAgent
    from mapoa.agents.semantic_analysis import SemanticAnalysisAgent
    from mapoa.agents.anomaly_detection import SpatiotemporalAnomalyDetectionAgent
    from mapoa.agents.risk_scoring import RiskScoringAgent
    from mapoa.agents.verifier import VerifierAgent
    from mapoa.utils import ProvenanceLog
    import networkx as nx

    train_df, test_df = _split(df)
    prov = ProvenanceLog()
    dca = DataCollectorAgent(provenance_log=prov)
    pfa = PreprocessorFeatureAgent(provenance_log=prov)
    saa = SemanticAnalysisAgent(provenance_log=prov)
    sada = SpatiotemporalAnomalyDetectionAgent(provenance_log=prov)
    rsa = RiskScoringAgent(provenance_log=prov)
    va = VerifierAgent(provenance_log=prov)

    def fake_era_output(pfa_out):
        """Inject empty graph — no entity linking."""
        df_ = pfa_out["records"].copy()
        df_["entity_id"] = df_.index
        df_["entity_cluster_id"] = df_.index
        return {
            **pfa_out,
            "records": df_,
            "graph": nx.Graph(),
            "confirmed_edges": [],
            "ambiguous_edges": [],
            "stats": {"n_users": len(df_), "n_confirmed_edges": 0,
                      "n_ambiguous_edges": 0, "n_clusters": len(df_),
                      "n_nodes": 0, "n_edges": 0},
        }

    # Train
    dca_tr = dca.run(train_df)
    pfa_tr = pfa.run(dca_tr)
    era_tr = fake_era_output(pfa_tr)
    saa_labels = _align(train_df["label"].values, pfa_tr["records"])
    saa_tr = saa.run(era_tr, labels=saa_labels)
    sada_tr = sada.run(saa_tr)
    rsa_labels = _align(train_df["label"].values, sada_tr["records"])
    rsa.run(sada_tr, labels=rsa_labels)

    # Test
    dca_te = dca.run(test_df)
    pfa_te = pfa.run(dca_te)
    era_te = fake_era_output(pfa_te)
    saa_te = saa.run(era_te)
    sada_te = sada.run(saa_te)
    rsa_te = rsa.run(sada_te)
    va_te = va.run(rsa_te)

    labels = _align(test_df["label"].values, va_te["records"])
    return _metrics(labels, va_te["risk_scores"], "w/o Graph")


def run_without_supervisor(df: pd.DataFrame) -> dict:
    """Remove Verifier Agent (no supervisor coordination)."""
    from mapoa.pipeline import MAPOAPipeline
    pipeline = MAPOAPipeline(verbose=False)

    # Patch VA to accept everything
    orig_threshold = VA_CONFIG["confidence_threshold"]
    VA_CONFIG["confidence_threshold"] = 0.0   # everything is accepted

    out = pipeline.run(df)
    VA_CONFIG["confidence_threshold"] = orig_threshold

    labels = pipeline._align_labels(pipeline._test_df["label"].values, out["records"])
    return _metrics(labels, out["risk_scores"], "w/o Supervisor")


def run_without_uncertainty(df: pd.DataFrame) -> dict:
    """Remove uncertainty term: U_s = 0 for all records."""
    from mapoa.pipeline import MAPOAPipeline
    from mapoa.agents import RiskScoringAgent

    pipeline = MAPOAPipeline(verbose=False)

    # Monkey-patch: make uncertainty estimation always return 0
    orig_fn = RiskScoringAgent._estimate_uncertainty
    RiskScoringAgent._estimate_uncertainty = lambda self, X, r, n=30: np.zeros(len(r))

    out = pipeline.run(df)
    RiskScoringAgent._estimate_uncertainty = orig_fn

    labels = pipeline._align_labels(pipeline._test_df["label"].values, out["records"])
    return _metrics(labels, out["risk_scores"], "w/o Uncertainty")


def run_without_provenance(df: pd.DataFrame) -> dict:
    """Remove provenance tracking (ProvenanceLog disabled / empty)."""
    from mapoa.pipeline import MAPOAPipeline
    from mapoa.utils import ProvenanceLog

    # Monkey-patch ProvenanceLog.append to no-op
    orig_append = ProvenanceLog.append
    ProvenanceLog.append = lambda self, *a, **kw: None

    pipeline = MAPOAPipeline(verbose=False)
    out = pipeline.run(df)
    ProvenanceLog.append = orig_append

    labels = pipeline._align_labels(pipeline._test_df["label"].values, out["records"])
    return _metrics(labels, out["risk_scores"], "w/o Provenance")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _split(df):
    return train_test_split(
        df, test_size=EVAL_CONFIG["test_size"],
        random_state=EVAL_CONFIG["random_state"],
        stratify=df["label"],
    )


def _align(labels, records_df):
    n = len(records_df)
    if len(labels) >= n:
        return labels[:n]
    return np.concatenate([labels, np.zeros(n - len(labels), dtype=int)])


def _metrics(labels, scores, label):
    pred = (scores >= 0.55).astype(int)
    p, r, f1 = precision_recall_f1(labels, pred)
    far = false_alert_rate(labels, pred)
    return {"label": label, "precision": p, "recall": r, "f1": f1, "far": far}


# ── Main ──────────────────────────────────────────────────────────────────────

def main(data_path: str = DEFAULT_DATASET):
    df = load_dataset(data_path)
    logger.info("Running ablation study on %d records ...", len(df))

    variants = [
        ("Full MAPOA",       run_full_mapoa),
        ("w/o Graph",        run_without_graph),
        ("w/o Supervisor",   run_without_supervisor),
        ("w/o Uncertainty",  run_without_uncertainty),
        ("w/o Provenance",   run_without_provenance),
    ]

    results: Dict[str, dict] = {}
    for name, fn in variants:
        logger.info("Running: %s ...", name)
        t0 = time.perf_counter()
        try:
            m = fn(df)
            m["runtime_s"] = round(time.perf_counter() - t0, 2)
        except Exception as e:
            logger.warning("%s failed: %s", name, e)
            m = {"label": name, "error": str(e)}
        results[name] = m

    # ── Compute relative impact vs Full MAPOA ─────────────────────────────
    baseline_f1 = results["Full MAPOA"].get("f1", 1.0)
    baseline_far = results["Full MAPOA"].get("far", 0.01)
    for name, m in results.items():
        if name == "Full MAPOA" or "error" in m:
            continue
        m["f1_delta_pp"] = round((m.get("f1", 0) - baseline_f1) * 100, 1)
        m["far_delta_pct"] = round(
            (m.get("far", baseline_far) - baseline_far) / max(baseline_far, 1e-9) * 100, 1
        )

    # ── Print ─────────────────────────────────────────────────────────────
    print("\n" + "═" * 72)
    print("  MAPOA Ablation Study")
    print("═" * 72)
    header = f"{'Variant':<24} {'F1':>7} {'FAR':>9} {'ΔF1(pp)':>9} {'ΔFAR(%)':>9}"
    print(header)
    print("─" * 72)
    for name, m in results.items():
        if "error" in m:
            print(f"  {name:<22}  ERROR")
            continue
        delta_f1  = f"{m.get('f1_delta_pp', 0.0):+.1f}" if name != "Full MAPOA" else "—"
        delta_far = f"{m.get('far_delta_pct', 0.0):+.1f}" if name != "Full MAPOA" else "—"
        print(
            f"  {m.get('label', name):<22}"
            f"  {m.get('f1', 0):.4f}"
            f"  {m.get('far', 0):.7f}"
            f"  {delta_f1:>9}"
            f"  {delta_far:>9}"
        )
    print("═" * 72)

    # ── Save ──────────────────────────────────────────────────────────────
    out_path = os.path.join(RESULTS_DIR, "ablation_study.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Saved to %s", out_path)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DEFAULT_DATASET)
    args = parser.parse_args()
    main(args.data)
