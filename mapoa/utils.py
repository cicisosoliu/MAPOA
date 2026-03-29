"""
MAPOA Utilities
===============
Shared helpers used across agents and baselines.
"""

import hashlib
import json
import logging
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

# ── Logging ──────────────────────────────────────────────────────────────────

def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "[%(asctime)s] %(levelname)s %(name)s — %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger


# ── Data loading ─────────────────────────────────────────────────────────────

def load_dataset(path: str) -> pd.DataFrame:
    """Load and lightly validate the MAPOA dataset."""
    df = pd.read_csv(path, encoding="latin1")
    # Normalise column names
    df.columns = [c.strip() for c in df.columns]
    required = ["text", "Final Label"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing columns: {missing}")
    df["label"] = df["Final Label"].str.upper().map({"REAL": 0, "FAKE": 1})
    df = df.dropna(subset=["text", "label"]).reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    return df


def parse_timestamp(ts_str: Any) -> Optional[datetime]:
    """Try multiple common timestamp formats."""
    if pd.isna(ts_str):
        return None
    for fmt in ("%d-%m-%Y %H:%M", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(str(ts_str), fmt)
        except ValueError:
            continue
    return None


# ── Provenance ────────────────────────────────────────────────────────────────

def make_provenance_id(record: Dict[str, Any]) -> str:
    """Deterministic SHA-256 fingerprint for a record."""
    blob = json.dumps(record, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


class ProvenanceLog:
    """Lightweight tamper-evident provenance log (in-memory for evaluation)."""

    def __init__(self):
        self._entries: List[Dict[str, Any]] = []

    def append(self, agent: str, record_id: str, action: str, detail: Any = None):
        entry = {
            "ts": time.time(),
            "agent": agent,
            "record_id": record_id,
            "action": action,
            "detail": detail,
        }
        entry["chain"] = hashlib.sha256(
            (json.dumps(self._entries[-1]) if self._entries else "" + json.dumps(entry, default=str)).encode()
        ).hexdigest()[:16]
        self._entries.append(entry)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self._entries)

    def __len__(self):
        return len(self._entries)


# ── Numerical helpers ─────────────────────────────────────────────────────────

def safe_zscore(values: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    mu = np.mean(values)
    sigma = np.std(values) + eps
    return (values - mu) / sigma


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


# ── Text helpers ──────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Basic text normalisation."""
    import re
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+", " URL ", text)
    text = re.sub(r"@\w+", " USER ", text)
    text = re.sub(r"#\w+", lambda m: " " + m.group()[1:] + " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def keyword_score(text: str, keywords: List[str]) -> float:
    """Fraction of threat keywords present in text."""
    if not text:
        return 0.0
    lower = text.lower()
    hits = sum(1 for kw in keywords if kw in lower)
    return hits / max(len(keywords), 1)
