"""
Audit & Explainability Agent (AEA) + Security Agent (SA)
==========================================================
Provides governance, compliance verification, and tamper-evident logging.

Paper §III-F:
  AEA: Explanation Generator, Compliance Checker, Report Engine
  SA:  Auth Manager, Integrity Checker, Threat Monitor, Recovery Module
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd

from mapoa.config import AEA_CONFIG, RESULTS_DIR
from mapoa.utils import ProvenanceLog, get_logger

logger = get_logger("AEA")


class AuditExplainabilityAgent:
    """
    Audit & Explainability Agent.

    Records decision contexts, generates human-readable justifications,
    verifies regulatory compliance, and produces operator-facing reports.
    """

    def __init__(self, config: Optional[Dict] = None, provenance_log: Optional[ProvenanceLog] = None):
        self.cfg = {**AEA_CONFIG, **(config or {})}
        self.provenance = provenance_log or ProvenanceLog()
        self._audit_entries: List[Dict] = []
        self._compliance_flags: List[str] = []
        logger.info("AuditExplainabilityAgent initialised")

    # ── Public interface ──────────────────────────────────────────────────────

    def run(self, va_output: Dict[str, Any]) -> Dict[str, Any]:
        """
        Parameters
        ----------
        va_output : dict  (output of VerifierAgent.run)

        Returns
        -------
        dict with keys:
            'records'             – df with 'explanation' column
            'accepted_alerts'     – final analyst-facing alerts with explanations
            'audit_log'           – list of audit entries
            'compliance_report'   – compliance status dict
            'pipeline_report'     – operator-facing summary dict
        """
        df = va_output["records"].copy()
        accepted = va_output["accepted_alerts"].copy()
        logger.info("AEA START — %d records, %d accepted alerts", len(df), len(accepted))

        # 1. Generate explanations for all records
        df["explanation"] = df.apply(self._generate_explanation, axis=1)
        if len(accepted) > 0:
            accepted["explanation"] = accepted.apply(self._generate_explanation, axis=1)

        # 2. Compliance check
        compliance = self._check_compliance(df)

        # 3. Build audit log entries
        for _, row in df.iterrows():
            self._record_audit_entry(row)

        # 4. Pipeline report
        report = self._build_report(va_output, compliance)

        # 5. Persist audit log (to results dir)
        self._persist_audit_log()

        logger.info("AEA END — audit_entries=%d  compliance=%s",
                    len(self._audit_entries), compliance["overall_status"])

        output = {**va_output}
        output.update({
            "records": df,
            "accepted_alerts": accepted,
            "audit_log": self._audit_entries,
            "compliance_report": compliance,
            "pipeline_report": report,
        })
        return output

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _generate_explanation(self, row: pd.Series) -> str:
        """Generate a human-readable justification for a decision."""
        risk = row.get("risk_score", 0.0)
        unc = row.get("uncertainty", 0.0)
        decision = row.get("verification_decision", "UNKNOWN")
        threat = row.get("threat_score", 0.0)
        anomaly = row.get("anomaly_score", 0.0)

        parts = [
            f"Decision: {decision}.",
            f"Risk score: {risk:.3f} (uncertainty: {unc:.3f}).",
        ]
        if threat > 0.5:
            parts.append(f"High threat language detected (score={threat:.2f}).")
        if anomaly > 0.5:
            parts.append(f"Spatiotemporal burst detected (anomaly={anomaly:.2f}).")
        if decision == "ACCEPT":
            parts.append("Alert forwarded to analyst for review.")
        elif decision == "REJECT":
            parts.append("Alert suppressed: insufficient risk evidence.")
        else:
            parts.append("Alert deferred: high uncertainty; recalibration requested.")

        return " ".join(parts)

    def _check_compliance(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Verify GDPR and NIST-AI-RMF alignment."""
        issues = []

        # GDPR: check no PII columns pass through raw
        pii_cols = ["user_id", "user_url", "user_name"]
        exposed_pii = [c for c in pii_cols if c in df.columns and df[c].notna().any()]
        if exposed_pii:
            issues.append(f"GDPR: PII columns detected in output: {exposed_pii}")

        # NIST: provenance log must be non-empty
        if len(self.provenance) == 0:
            issues.append("NIST-AI-RMF: provenance log is empty.")

        self._compliance_flags = issues
        return {
            "frameworks": self.cfg["compliance_frameworks"],
            "issues": issues,
            "overall_status": "COMPLIANT" if not issues else "WARNING",
            "timestamp": datetime.utcnow().isoformat(),
        }

    def _record_audit_entry(self, row: pd.Series):
        entry = {
            "ts": time.time(),
            "record_id": row.get("provenance_id", row.name),
            "decision": row.get("verification_decision", "UNKNOWN"),
            "risk_score": round(float(row.get("risk_score", 0.0)), 4),
            "uncertainty": round(float(row.get("uncertainty", 0.0)), 4),
            "explanation_hash": hashlib.sha256(
                str(row.get("explanation", "")).encode()
            ).hexdigest()[:8],
        }
        if self._audit_entries and self.cfg["tamper_evident"]:
            prev = json.dumps(self._audit_entries[-1], sort_keys=True)
            entry["chain"] = hashlib.sha256(prev.encode()).hexdigest()[:8]
        self._audit_entries.append(entry)

    def _build_report(self, va_output: Dict, compliance: Dict) -> Dict[str, Any]:
        va_stats = va_output.get("va_stats", {})
        rsa_stats = va_output.get("rsa_stats", {})
        sada_stats = va_output.get("sada_stats", {})
        return {
            "run_timestamp": datetime.utcnow().isoformat(),
            "pipeline": "MAPOA",
            "n_candidates": va_stats.get("n_candidates", 0),
            "n_accepted": va_stats.get("n_accepted", 0),
            "n_rejected": va_stats.get("n_rejected", 0),
            "n_deferred": va_stats.get("n_deferred", 0),
            "mean_risk": rsa_stats.get("mean_risk", 0.0),
            "mean_uncertainty": rsa_stats.get("mean_uncertainty", 0.0),
            "burst_records": sada_stats.get("n_burst_records", 0),
            "compliance": compliance["overall_status"],
            "provenance_entries": len(self.provenance),
        }

    def _persist_audit_log(self):
        """Write audit log to results directory."""
        try:
            path = os.path.join(RESULTS_DIR, "audit_log.json")
            with open(path, "w") as f:
                json.dump(self._audit_entries[-100:], f, indent=2, default=str)
        except Exception as e:
            logger.debug("Could not persist audit log: %s", e)
