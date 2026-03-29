"""
Preprocessor & Feature Agent (PFA)
====================================
Cleans raw records and engineers features for downstream agents.

Components (paper §III-B):
  - Cleaner          – noise removal and text normalisation
  - Feature Extractor – TF-IDF, entity mentions, temporal gradients
  - Window Manager   – fixed-length time-window alignment
  - Anomaly Tagger   – distributional outlier flagging
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler

from mapoa.config import PFA_CONFIG
from mapoa.utils import ProvenanceLog, clean_text, get_logger, keyword_score, safe_zscore
from mapoa.config import SAA_CONFIG

logger = get_logger("PFA")

THREAT_KEYWORDS = SAA_CONFIG["threat_keywords"]


class PreprocessorFeatureAgent:
    """
    Preprocessor & Feature Agent.

    Transforms validated DCA records into a feature-rich DataFrame
    ready for entity resolution and semantic analysis.
    """

    def __init__(self, config: Optional[Dict] = None, provenance_log: Optional[ProvenanceLog] = None):
        self.cfg = {**PFA_CONFIG, **(config or {})}
        self.provenance = provenance_log or ProvenanceLog()
        self.tfidf: Optional[TfidfVectorizer] = None
        self.scaler = MinMaxScaler()
        logger.info("PreprocessorFeatureAgent initialised")

    # ── Public interface ──────────────────────────────────────────────────────

    def run(self, dca_output: Dict[str, Any], fit: bool = True) -> Dict[str, Any]:
        """
        Parameters
        ----------
        dca_output : dict  (output of DataCollectorAgent.run)

        Returns
        -------
        dict with keys:
            'records'        – pd.DataFrame with added feature columns
            'tfidf_matrix'   – sparse TF-IDF matrix (n_records × vocab)
            'feature_names'  – list of TF-IDF feature names
            'stats'          – processing statistics
        """
        df = dca_output["records"].copy()
        logger.info("PFA START — %d records", len(df))

        # 1. Text cleaning
        df = self._clean(df)

        # 2. Feature extraction
        df, tfidf_matrix, feature_names = self._extract_features(df, fit=fit)

        # 3. Window alignment (already done by DCA; ensure column exists)
        df = self._window_align(df)

        # 4. Anomaly tagging
        df = self._tag_anomalies(df)

        stats = {
            "n_records": len(df),
            "vocab_size": len(feature_names),
            "n_anomaly_tagged": int(df["is_distributional_outlier"].sum()),
        }
        logger.info(
            "PFA END — vocab=%d  outlier_tagged=%d",
            stats["vocab_size"],
            stats["n_anomaly_tagged"],
        )

        return {
            "records": df,
            "tfidf_matrix": tfidf_matrix,
            "feature_names": feature_names,
            "stats": stats,
        }

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        df["clean_text"] = df["text"].apply(clean_text)
        # Remove records that become empty after cleaning
        mask = df["clean_text"].str.len() > 2
        n_dropped = (~mask).sum()
        if n_dropped:
            logger.debug("Cleaner: dropped %d empty-after-clean records", n_dropped)
        df = df[mask].copy().reset_index(drop=True)
        return df

    def _extract_features(self, df: pd.DataFrame, fit: bool = True):
        """Compute TF-IDF + hand-crafted signal features."""
        # TF-IDF
        if fit or self.tfidf is None:
            self.tfidf = TfidfVectorizer(
                max_features=self.cfg["tfidf_max_features"],
                ngram_range=self.cfg["tfidf_ngram_range"],
                sublinear_tf=True,
                min_df=1,
            )
            tfidf_matrix = self.tfidf.fit_transform(df["clean_text"].fillna(""))
        else:
            tfidf_matrix = self.tfidf.transform(df["clean_text"].fillna(""))
        feature_names = self.tfidf.get_feature_names_out().tolist()

        # -- Entity-mention features --
        df["mention_count"] = df["text"].str.count(r"@\w+").fillna(0)
        df["url_count"] = df["text"].str.count(r"http\S+").fillna(0)
        df["hashtag_count"] = df["text"].str.count(r"#\w+").fillna(0)

        # -- Threat keyword score --
        df["threat_keyword_score"] = df["clean_text"].apply(
            lambda t: keyword_score(t, THREAT_KEYWORDS)
        )

        # -- User credibility proxy --
        if "user_followers_count" in df.columns and "user_friends_count" in df.columns:
            df["followers_friends_ratio"] = (
                df["user_followers_count"] / (df["user_friends_count"] + 1)
            ).clip(0, 1000)
            df["is_verified"] = df.get("user_verified", pd.Series(False)).astype(float)
        else:
            df["followers_friends_ratio"] = 0.0
            df["is_verified"] = 0.0

        # -- Engagement features --
        for col in ["retweet_count", "favorite_count"]:
            if col in df.columns:
                df[col] = df[col].fillna(0)

        # -- Text length gradient --
        df["text_length"] = df["clean_text"].str.len().fillna(0).astype(float)

        # Normalise numeric features
        numeric_cols = [
            "threat_keyword_score", "mention_count", "url_count",
            "hashtag_count", "followers_friends_ratio", "text_length",
        ]
        existing = [c for c in numeric_cols if c in df.columns]
        if fit:
            df[existing] = self.scaler.fit_transform(df[existing].fillna(0))
        else:
            df[existing] = self.scaler.transform(df[existing].fillna(0))

        return df, tfidf_matrix, feature_names

    def _window_align(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure time_window column is present."""
        if "time_window" not in df.columns:
            df["time_window"] = 0
        return df

    def _tag_anomalies(self, df: pd.DataFrame) -> pd.DataFrame:
        """Flag distributional outliers using a Z-score on text_length."""
        zscores = safe_zscore(df["text_length"].values)
        threshold = self.cfg["anomaly_zscore_threshold"]
        df["distributional_zscore"] = zscores
        df["is_distributional_outlier"] = np.abs(zscores) > threshold
        return df
