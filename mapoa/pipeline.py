"""
MAPOA End-to-End Pipeline
==========================
Wires all specialized agents together under the OrchestratorAgent
and exposes a clean `run(df)` interface for evaluation and production use.

Pipeline stages (paper §III):
  1. Data Collector Agent           (DCA)
  2. Preprocessor & Feature Agent   (PFA)
  3. Entity Resolution Agent        (ERA)
  4. Semantic Analysis Agent        (SAA)
  5. Spatiotemporal Anomaly Det.    (SADA)
  6. Risk Scoring Agent             (RSA)
  7. Verifier Agent                 (VA)
  8. Audit & Explainability Agent   (AEA)
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from mapoa.agents.anomaly_detection import SpatiotemporalAnomalyDetectionAgent
from mapoa.agents.audit import AuditExplainabilityAgent
from mapoa.agents.data_collector import DataCollectorAgent
from mapoa.agents.entity_resolution import EntityResolutionAgent
from mapoa.agents.orchestrator import OrchestratorAgent
from mapoa.agents.preprocessor import PreprocessorFeatureAgent
from mapoa.agents.risk_scoring import RiskScoringAgent
from mapoa.agents.semantic_analysis import SemanticAnalysisAgent
from mapoa.agents.verifier import VerifierAgent
from mapoa.config import EVAL_CONFIG, LABEL_MAP
from mapoa.utils import ProvenanceLog, get_logger, load_dataset

logger = get_logger("PIPELINE")


class MAPOAPipeline:
    """
    MAPOA End-to-End Pipeline.

    Parameters
    ----------
    test_size : float
        Fraction of data held out for evaluation (default 0.25).
    random_state : int
        Reproducibility seed.
    verbose : bool
        Print per-stage timing summary.
    """

    def __init__(
        self,
        test_size: float = EVAL_CONFIG["test_size"],
        random_state: int = EVAL_CONFIG["random_state"],
        verbose: bool = True,
    ):
        self.test_size = test_size
        self.random_state = random_state
        self.verbose = verbose

        # Shared provenance log across all agents
        self.provenance = ProvenanceLog()

        # Instantiate all agents
        self.dca = DataCollectorAgent(provenance_log=self.provenance)
        self.pfa = PreprocessorFeatureAgent(provenance_log=self.provenance)
        self.era = EntityResolutionAgent(provenance_log=self.provenance)
        self.saa = SemanticAnalysisAgent(provenance_log=self.provenance)
        self.sada = SpatiotemporalAnomalyDetectionAgent(provenance_log=self.provenance)
        self.rsa = RiskScoringAgent(provenance_log=self.provenance)
        self.va = VerifierAgent(provenance_log=self.provenance)
        self.aea = AuditExplainabilityAgent(provenance_log=self.provenance)

        # Orchestrator (used for robustness / retry in production)
        self.orchestrator = OrchestratorAgent(provenance_log=self.provenance)

        # Internal state set after run()
        self._train_df: Optional[pd.DataFrame] = None
        self._test_df: Optional[pd.DataFrame] = None
        self._final_output: Optional[Dict[str, Any]] = None

        logger.info("MAPOAPipeline ready (test_size=%.2f, seed=%d)", test_size, random_state)

    # ── Public interface ──────────────────────────────────────────────────────

    def run(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Execute the full MAPOA pipeline on a labelled DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            Must contain 'text' and 'label' columns (0=REAL, 1=FAKE).

        Returns
        -------
        dict with all agent outputs plus top-level summary metrics.
        """
        logger.info("=" * 60)
        logger.info("MAPOA PIPELINE  —  %d records", len(df))
        logger.info("=" * 60)

        # ── Train / test split ───────────────────────────────────────────────
        train_df, test_df = train_test_split(
            df, test_size=self.test_size,
            random_state=self.random_state,
            stratify=df["label"],
        )
        self._train_df = train_df.reset_index(drop=True)
        self._test_df = test_df.reset_index(drop=True)
        logger.info("Split: train=%d  test=%d", len(self._train_df), len(self._test_df))

        # ── TRAIN phase: fit agents on training data ─────────────────────────
        logger.info("--- TRAIN PHASE ---")
        train_output = self._run_train_phase(self._train_df)

        # ── TEST phase: score test data ──────────────────────────────────────
        logger.info("--- TEST PHASE ---")
        test_output = self._run_test_phase(self._test_df)

        # ── Assemble final results ───────────────────────────────────────────
        results = self._assemble_results(test_output, self._test_df)

        if self.verbose:
            self._print_summary(results)

        self._final_output = {**test_output, **results, "train_output": train_output}
        return self._final_output

    def run_from_file(self, path: str) -> Dict[str, Any]:
        """Convenience wrapper: load CSV and run pipeline."""
        df = load_dataset(path)
        return self.run(df)

    # ── Train / test phase internals ─────────────────────────────────────────

    def _run_train_phase(self, train_df: pd.DataFrame) -> Dict[str, Any]:
        """Fit all agents on training data."""
        labels = train_df["label"].values

        # Stage 1: DCA
        dca_out = self.dca.run(train_df)

        # Stage 2: PFA
        pfa_out = self.pfa.run(dca_out)

        # Stage 3: ERA
        era_out = self.era.run(pfa_out)

        # Stage 4: SAA — pass labels for supervised training
        saa_labels = self._align_labels(labels, pfa_out["records"])
        saa_out = self.saa.run(era_out, labels=saa_labels)

        # Stage 5: SADA
        sada_out = self.sada.run(saa_out)

        # Stage 6: RSA — pass labels for calibrated scoring
        rsa_labels = self._align_labels(labels, sada_out["records"])
        rsa_out = self.rsa.run(sada_out, labels=rsa_labels)

        return rsa_out  # VA / AEA run only on test phase for clean evaluation

    def _run_test_phase(self, test_df: pd.DataFrame) -> Dict[str, Any]:
        """Score test data through the full 8-agent pipeline."""
        # Stage 1
        dca_out = self.dca.run(test_df)
        # Stage 2 — reuse fitted TF-IDF from train
        pfa_out = self.pfa.run(dca_out, fit=False)
        # Stage 3
        era_out = self.era.run(pfa_out)
        # Stage 4 (inference only — model fitted on train)
        saa_out = self.saa.run(era_out)
        # Stage 5
        sada_out = self.sada.run(saa_out)
        # Stage 6 (inference only)
        rsa_out = self.rsa.run(sada_out)
        # Stage 7: Verifier
        va_out = self.va.run(rsa_out)
        # Stage 8: Audit
        aea_out = self.aea.run(va_out)
        return aea_out

    # ── Result assembly ───────────────────────────────────────────────────────

    def _assemble_results(
        self, test_output: Dict[str, Any], test_df: pd.DataFrame
    ) -> Dict[str, Any]:
        """Compute evaluation-facing metrics from test-phase output."""
        from evaluation.metrics import (
            alert_f1, brier_score, calibration_error,
            entity_linkage_f1, false_alert_rate, precision_recall_f1,
        )

        records = test_output["records"]
        risk_scores = test_output["risk_scores"]
        uncertainties = test_output["uncertainties"]

        # Align ground-truth labels to (possibly smaller) records DataFrame
        labels = self._align_labels(test_df["label"].values, records)
        pred_binary = (risk_scores >= 0.55).astype(int)

        p, r, f1 = precision_recall_f1(labels, pred_binary)
        far = false_alert_rate(labels, pred_binary)
        a_f1 = alert_f1(labels, risk_scores)
        brier = brier_score(labels, risk_scores)
        ece = calibration_error(labels, risk_scores)

        # Entity resolution metrics (simulated ground truth)
        era_stats = test_output.get("stats", {})
        n_conf = era_stats.get("n_confirmed_edges", 0)
        n_nodes = era_stats.get("n_users", 1)
        e_f1 = entity_linkage_f1(n_conf, n_nodes)

        return {
            "precision": p,
            "recall": r,
            "alert_f1": f1,
            "false_alert_rate": far,
            "entity_f1": e_f1,
            "brier_score": brier,
            "ece": ece,
            "n_accepted": len(test_output.get("accepted_alerts", [])),
            "n_rejected": len(test_output.get("rejected_alerts", [])),
            "n_deferred": len(test_output.get("deferred_alerts", [])),
            "provenance_entries": len(self.provenance),
            "pipeline_report": test_output.get("pipeline_report", {}),
            "compliance_report": test_output.get("compliance_report", {}),
        }

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _align_labels(labels: np.ndarray, records: pd.DataFrame) -> np.ndarray:
        """Align ground-truth labels to the (possibly filtered) records df."""
        n = len(records)
        if len(labels) == n:
            return labels
        # Records may have been filtered by DCA/PFA; truncate or pad
        if len(labels) > n:
            return labels[:n]
        pad = np.zeros(n - len(labels), dtype=labels.dtype)
        return np.concatenate([labels, pad])

    def _print_summary(self, results: Dict[str, Any]):
        print("\n" + "=" * 50)
        print("  MAPOA Pipeline Results")
        print("=" * 50)
        print(f"  Alert Precision    : {results['precision']:.4f}")
        print(f"  Alert Recall       : {results['recall']:.4f}")
        print(f"  Alert F1           : {results['alert_f1']:.4f}")
        print(f"  False-Alert Rate   : {results['false_alert_rate']:.4f}")
        print(f"  Entity-Linkage F1  : {results['entity_f1']:.4f}")
        print(f"  Brier Score        : {results['brier_score']:.4f}")
        print(f"  ECE                : {results['ece']:.4f}")
        print(f"  Accepted Alerts    : {results['n_accepted']}")
        print(f"  Rejected Alerts    : {results['n_rejected']}")
        print(f"  Deferred Alerts    : {results['n_deferred']}")
        print(f"  Provenance Entries : {results['provenance_entries']}")
        print("=" * 50)
