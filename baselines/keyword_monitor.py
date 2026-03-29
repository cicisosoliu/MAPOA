"""
Baseline 1: Keyword Monitor
============================
Rule-based keyword matching without semantic reasoning or relational modelling.
Paper §IV-C: "applies rule-based keyword matching without semantic reasoning
or relational modeling."

This represents the simplest possible approach: flag a post as high-risk
if it contains one or more threat keywords.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from mapoa.config import EVAL_CONFIG, SAA_CONFIG
from mapoa.utils import clean_text, keyword_score, load_dataset

THREAT_KEYWORDS: List[str] = SAA_CONFIG["threat_keywords"]


class KeywordMonitorBaseline:
    """
    Rule-Based Keyword Monitoring Baseline.

    Scores each post as the fraction of threat keywords it contains.
    No learning, no graph, no uncertainty.
    """

    def __init__(self, keywords: List[str] = THREAT_KEYWORDS, threshold: float = 0.05):
        self.keywords = keywords
        self.threshold = threshold

    def fit_predict(
        self,
        df: pd.DataFrame,
        test_size: float = EVAL_CONFIG["test_size"],
        random_state: int = EVAL_CONFIG["random_state"],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns
        -------
        scores : np.ndarray   risk scores ∈ [0,1]
        labels : np.ndarray   ground-truth binary labels
        """
        _, test_df = train_test_split(
            df, test_size=test_size, random_state=random_state, stratify=df["label"]
        )
        test_df = test_df.reset_index(drop=True)

        cleaned = test_df["text"].apply(clean_text)
        scores = cleaned.apply(lambda t: keyword_score(t, self.keywords)).values
        labels = test_df["label"].values.astype(int)
        return scores.astype(float), labels

    def predict(self, texts: List[str]) -> np.ndarray:
        """Score a list of texts."""
        return np.array([keyword_score(clean_text(t), self.keywords) for t in texts])
