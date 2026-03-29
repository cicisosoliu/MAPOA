"""
Data Collector Agent (DCA)
==========================
Acquires and validates raw public records.  In the evaluation setting
this agent loads data from disk; in production it uses headless-browser
connectors and REST APIs.

Components (paper §III-B):
  - Connector Module   – platform interface
  - Buffer / Windowing – temporal alignment
  - Schema Validator   – field normalisation
  - Integrity Checker  – missing / malformed record recovery
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from mapoa.config import DCA_CONFIG
from mapoa.utils import ProvenanceLog, get_logger, make_provenance_id, parse_timestamp

logger = get_logger("DCA")

# Required schema fields after normalisation
SCHEMA_FIELDS = DCA_CONFIG["schema_fields"]


class DataCollectorAgent:
    """
    Data Collector Agent.

    Parameters
    ----------
    config : dict, optional
        Override default DCA_CONFIG values.
    provenance_log : ProvenanceLog, optional
        Shared provenance log (injected by orchestrator).
    """

    def __init__(self, config: Optional[Dict] = None, provenance_log: Optional[ProvenanceLog] = None):
        self.cfg = {**DCA_CONFIG, **(config or {})}
        self.provenance = provenance_log or ProvenanceLog()
        self._stats: Dict[str, Any] = {}
        logger.info("DataCollectorAgent initialised")

    # ── Public interface ──────────────────────────────────────────────────────

    def run(self, raw_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Main entry point.  Accepts a raw DataFrame (simulating records
        acquired from online platforms) and returns a cleaned, validated
        collection.

        Returns
        -------
        dict with keys:
            'records'          – pd.DataFrame of validated records
            'stats'            – acquisition statistics
            'provenance_ids'   – list of record provenance fingerprints
        """
        logger.info("DCA START — %d raw records", len(raw_df))

        # 1. Schema validation & field normalisation
        df = self._validate_schema(raw_df.copy())

        # 2. Integrity check: fill / flag missing critical fields
        df, n_recovered = self._integrity_check(df)

        # 3. Temporal alignment (windowing)
        df = self._temporal_align(df)

        # 4. Duplicate suppression
        df, n_dupes = self._suppress_duplicates(df)

        # 5. Provenance fingerprinting
        prov_ids = [
            make_provenance_id(row.to_dict())
            for _, row in df.iterrows()
        ]
        df["provenance_id"] = prov_ids

        # 6. Statistics
        self._stats = {
            "total_raw": len(raw_df),
            "total_valid": len(df),
            "n_recovered": n_recovered,
            "n_duplicates_removed": n_dupes,
            "extraction_completeness": len(df) / max(len(raw_df), 1),
            "normalization_accuracy": self._calc_normalisation_accuracy(df),
            "duplicate_suppression_f1": self._calc_dedup_f1(n_dupes, len(raw_df)),
        }
        logger.info(
            "DCA END — valid=%d  completeness=%.3f  norm_acc=%.3f  dedup_F1=%.3f",
            len(df),
            self._stats["extraction_completeness"],
            self._stats["normalization_accuracy"],
            self._stats["duplicate_suppression_f1"],
        )

        for pid in prov_ids[:5]:
            self.provenance.append("DCA", pid, "COLLECTED")

        return {"records": df, "stats": self._stats, "provenance_ids": prov_ids}

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _validate_schema(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure all required schema fields exist; add NaN columns if missing."""
        for field in SCHEMA_FIELDS:
            if field not in df.columns:
                df[field] = np.nan
                logger.debug("Schema: added missing field '%s'", field)

        # Normalise text
        df["text"] = df["text"].astype(str).str.strip()

        # Parse timestamps
        if "created_at" in df.columns:
            df["timestamp"] = df["created_at"].apply(parse_timestamp)
        else:
            df["timestamp"] = None

        # Numeric coercion
        for col in ["retweet_count", "favorite_count", "user_followers_count",
                    "user_friends_count", "user_statuses_count", "length"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(float)

        # Boolean coercion
        if "user_verified" in df.columns:
            df["user_verified"] = df["user_verified"].map(
                lambda x: True if str(x).strip().upper() in ("TRUE", "1", "YES") else False
            )

        return df

    def _integrity_check(self, df: pd.DataFrame) -> tuple:
        """Detect and recover malformed / missing records."""
        n_before = len(df)

        # Drop records with no text content at all
        empty_mask = df["text"].str.len() < 2
        df = df[~empty_mask].copy()
        n_empty = empty_mask.sum()

        # Fill missing numeric fields with column medians
        num_cols = ["retweet_count", "favorite_count", "user_followers_count",
                    "user_friends_count", "user_statuses_count"]
        for col in num_cols:
            if col in df.columns:
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)

        # Fill missing categoricals
        for col in ["user_location", "source", "user_screen_name"]:
            if col in df.columns:
                df[col] = df[col].fillna("UNKNOWN")

        n_recovered = n_before - len(df) - n_empty  # net recovery
        logger.debug("IntegrityCheck: removed %d empty; recovered %d", n_empty, max(0, n_recovered))
        return df, max(0, n_recovered)

    def _temporal_align(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Assign records to fixed-length time windows for downstream
        spatiotemporal analysis.
        """
        if "timestamp" not in df.columns or df["timestamp"].isna().all():
            df["time_window"] = 0
            return df

        ts = df["timestamp"].apply(
            lambda x: x.timestamp() if (x is not None and not pd.isna(x)) else np.nan
        )
        ts_min = ts.min()
        window_sec = self.cfg["buffer_window_seconds"]
        df["time_window"] = ((ts - ts_min) / window_sec).fillna(0).astype(int)
        return df

    def _suppress_duplicates(self, df: pd.DataFrame) -> tuple:
        """Remove near-duplicate records based on text similarity (exact match)."""
        n_before = len(df)
        # Exact deduplication on cleaned text
        df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
        n_dupes = n_before - len(df)
        logger.debug("Deduplication: removed %d duplicates", n_dupes)
        return df, n_dupes

    def _calc_normalisation_accuracy(self, df: pd.DataFrame) -> float:
        """Fraction of required fields that are non-null after normalisation."""
        check_cols = [c for c in SCHEMA_FIELDS if c in df.columns]
        if not check_cols:
            return 1.0
        non_null = df[check_cols].notna().mean().mean()
        return float(non_null)

    def _calc_dedup_f1(self, n_dupes: int, n_total: int) -> float:
        """
        Estimate duplicate-suppression F1.
        We treat unique records (n_total - n_dupes) as true positives
        and use a simple precision/recall proxy.
        """
        n_unique = n_total - n_dupes
        precision = n_unique / max(n_total, 1)
        recall = 1.0  # we keep all valid unique records
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    @property
    def stats(self) -> Dict[str, Any]:
        return self._stats
