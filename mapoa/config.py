"""
MAPOA Configuration
===================
Central configuration for all agents and pipeline components.
"""

import os

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

DEFAULT_DATASET = os.path.join(DATA_DIR, "FinalDataSet.csv")

# ── Data Collector Agent ────────────────────────────────────────────────────
DCA_CONFIG = {
    "platforms": ["twitter", "reddit", "forum"],
    "throughput_target": 600,          # records/second (paper: 601)
    "buffer_window_seconds": 300,
    "schema_fields": [
        "text", "created_at", "retweet_count", "favorite_count",
        "source", "user_id", "user_screen_name", "user_followers_count",
        "user_friends_count", "user_location", "user_verified",
    ],
}

# ── Preprocessor & Feature Agent ────────────────────────────────────────────
PFA_CONFIG = {
    "tfidf_max_features": 5000,
    "tfidf_ngram_range": (1, 2),
    "window_size": 50,                 # time-window alignment (rows)
    "anomaly_zscore_threshold": 2.5,
}

# ── Entity Resolution Agent ──────────────────────────────────────────────────
ERA_CONFIG = {
    "username_weight": 0.4,
    "profile_weight": 0.35,
    "temporal_weight": 0.25,
    "edge_threshold": 0.65,           # τ_e in the paper
    "min_cluster_size": 1,
}

# ── Semantic Analysis Agent ──────────────────────────────────────────────────
SAA_CONFIG = {
    "threat_keywords": [
        "attack", "bomb", "terror", "kill", "shoot", "explosion",
        "flood", "fire", "storm", "hurricane", "tsunami", "earthquake",
        "fake", "hoax", "lie", "false", "mislead", "propaganda",
    ],
    "sentiment_bins": 5,
}

# ── Spatiotemporal Anomaly Detection Agent ───────────────────────────────────
SADA_CONFIG = {
    "burst_zscore_threshold": 2.0,
    "exponential_alpha": 0.1,         # smoothing factor
    "location_granularity": "city",   # city / state / country
}

# ── Risk Scoring Agent ───────────────────────────────────────────────────────
RSA_CONFIG = {
    "graph_centrality_weight": 0.35,
    "anomaly_score_weight": 0.30,
    "threat_score_weight": 0.35,
    "uncertainty_n_estimators": 50,   # bootstrap estimators
    "calibration_method": "isotonic",
}

# ── Verifier Agent ───────────────────────────────────────────────────────────
VA_CONFIG = {
    "confidence_threshold": 0.55,
    "uncertainty_threshold": 0.40,
    "historical_prior_alpha": 0.05,
    "defer_label": "DEFER",
    "accept_label": "ACCEPT",
    "reject_label": "REJECT",
}

# ── Audit Agent ──────────────────────────────────────────────────────────────
AEA_CONFIG = {
    "log_level": "INFO",
    "compliance_frameworks": ["GDPR", "NIST-AI-RMF"],
    "tamper_evident": True,
}

# ── Evaluation ───────────────────────────────────────────────────────────────
EVAL_CONFIG = {
    "test_size": 0.25,
    "random_state": 42,
    "n_bootstrap": 1000,
    "alpha": 0.05,
    "ndcg_k": 10,
}

# ── Label mapping ────────────────────────────────────────────────────────────
LABEL_MAP = {"REAL": 0, "FAKE": 1}
INV_LABEL_MAP = {0: "REAL", 1: "FAKE"}
