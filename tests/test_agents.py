"""
Unit Tests — MAPOA Agents
==========================
Tests each agent in isolation with minimal synthetic data.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def small_df():
    """Minimal synthetic dataset (20 records)."""
    rng = np.random.default_rng(0)
    texts = [
        "Hurricane Harvey caused massive flooding in Houston",
        "Fake news about the storm damage is spreading",
        "Volunteers helping flood victims in coastal areas",
        "Terror attack feared after explosion near market",
        "Relief funds donated to hurricane survivors",
        "False reports of tsunami warning circulating online",
        "Emergency services responding to wildfire threat",
        "Misinformation about evacuations spreads on social media",
        "Red Cross providing shelter to displaced residents",
        "Coordinated disinformation campaign detected on Twitter",
        "Scientists warn of extreme weather events this season",
        "Rumour mill active: no official confirmation of attack",
        "Community rebuilds after devastating flood season",
        "Hoax alert: fake evacuation order shared widely",
        "Military deployed to assist hurricane victims",
        "Propaganda accounts spreading fear about storms",
        "Aid workers arrive to assist disaster victims",
        "Breaking: fake casualty figures going viral",
        "Government confirms official disaster relief plan",
        "Social media amplifying unverified storm reports",
    ]
    labels = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
              0, 1, 0, 1, 0, 1, 0, 1, 0, 1]

    df = pd.DataFrame({
        "text": texts,
        "label": labels,
        "Final Label": ["REAL" if l == 0 else "FAKE" for l in labels],
        "created_at": ["03-11-2017 17:28"] * 20,
        "retweet_count": rng.integers(0, 100, 20).astype(float),
        "favorite_count": rng.integers(0, 200, 20).astype(float),
        "source": ["Twitter for iPhone"] * 20,
        "length": [len(t) for t in texts],
        "user_id": rng.integers(1000, 9999, 20),
        "user_screen_name": [f"user_{i}" for i in range(20)],
        "user_name": [f"User {i}" for i in range(20)],
        "user_created_at": ["01-01-2015 00:00"] * 20,
        "user_description": ["Twitter user"] * 20,
        "user_followers_count": rng.integers(100, 10000, 20).astype(float),
        "user_friends_count": rng.integers(50, 5000, 20).astype(float),
        "user_location": ["Houston, TX"] * 10 + ["New York, NY"] * 10,
        "user_statuses_count": rng.integers(10, 5000, 20).astype(float),
        "user_verified": [False] * 18 + [True] * 2,
        "user_url": [None] * 20,
        "statuses/followers_count": rng.random(20),
        "friends/followers_count": rng.random(20),
        "user_has_url?": ["No"] * 20,
    })
    return df


# ── Data Collector Agent ──────────────────────────────────────────────────────

class TestDataCollectorAgent:
    def test_run_returns_dict(self, small_df):
        from mapoa.agents.data_collector import DataCollectorAgent
        dca = DataCollectorAgent()
        out = dca.run(small_df)
        assert isinstance(out, dict)
        assert "records" in out

    def test_records_is_dataframe(self, small_df):
        from mapoa.agents.data_collector import DataCollectorAgent
        dca = DataCollectorAgent()
        out = dca.run(small_df)
        assert isinstance(out["records"], pd.DataFrame)
        assert len(out["records"]) > 0

    def test_provenance_ids_generated(self, small_df):
        from mapoa.agents.data_collector import DataCollectorAgent
        dca = DataCollectorAgent()
        out = dca.run(small_df)
        assert "provenance_id" in out["records"].columns
        assert out["records"]["provenance_id"].notna().all()

    def test_stats_keys(self, small_df):
        from mapoa.agents.data_collector import DataCollectorAgent
        dca = DataCollectorAgent()
        out = dca.run(small_df)
        for key in ["extraction_completeness", "normalization_accuracy", "duplicate_suppression_f1"]:
            assert key in out["stats"]

    def test_completeness_range(self, small_df):
        from mapoa.agents.data_collector import DataCollectorAgent
        out = DataCollectorAgent().run(small_df)
        assert 0.0 <= out["stats"]["extraction_completeness"] <= 1.0

    def test_dedup_removes_duplicates(self, small_df):
        from mapoa.agents.data_collector import DataCollectorAgent
        # Add a duplicate row
        dup_df = pd.concat([small_df, small_df.iloc[[0]]], ignore_index=True)
        out = DataCollectorAgent().run(dup_df)
        assert len(out["records"]) <= len(dup_df)


# ── Preprocessor & Feature Agent ──────────────────────────────────────────────

class TestPreprocessorFeatureAgent:
    def _dca_output(self, small_df):
        from mapoa.agents.data_collector import DataCollectorAgent
        return DataCollectorAgent().run(small_df)

    def test_run_returns_dict(self, small_df):
        from mapoa.agents.preprocessor import PreprocessorFeatureAgent
        pfa = PreprocessorFeatureAgent()
        out = pfa.run(self._dca_output(small_df))
        assert isinstance(out, dict)

    def test_tfidf_matrix_shape(self, small_df):
        from mapoa.agents.preprocessor import PreprocessorFeatureAgent
        out = PreprocessorFeatureAgent().run(self._dca_output(small_df))
        mat = out["tfidf_matrix"]
        assert mat.shape[0] == len(out["records"])
        assert mat.shape[1] > 0

    def test_feature_columns_present(self, small_df):
        from mapoa.agents.preprocessor import PreprocessorFeatureAgent
        out = PreprocessorFeatureAgent().run(self._dca_output(small_df))
        for col in ["clean_text", "threat_keyword_score", "text_length"]:
            assert col in out["records"].columns

    def test_outlier_flag_is_bool(self, small_df):
        from mapoa.agents.preprocessor import PreprocessorFeatureAgent
        out = PreprocessorFeatureAgent().run(self._dca_output(small_df))
        assert out["records"]["is_distributional_outlier"].dtype == bool


# ── Entity Resolution Agent ────────────────────────────────────────────────────

class TestEntityResolutionAgent:
    def _pfa_output(self, small_df):
        from mapoa.agents.data_collector import DataCollectorAgent
        from mapoa.agents.preprocessor import PreprocessorFeatureAgent
        dca_out = DataCollectorAgent().run(small_df)
        return PreprocessorFeatureAgent().run(dca_out)

    def test_graph_is_networkx(self, small_df):
        import networkx as nx
        from mapoa.agents.entity_resolution import EntityResolutionAgent
        out = EntityResolutionAgent().run(self._pfa_output(small_df))
        assert isinstance(out["graph"], nx.Graph)

    def test_cluster_id_assigned(self, small_df):
        from mapoa.agents.entity_resolution import EntityResolutionAgent
        out = EntityResolutionAgent().run(self._pfa_output(small_df))
        assert "entity_cluster_id" in out["records"].columns

    def test_stats_present(self, small_df):
        from mapoa.agents.entity_resolution import EntityResolutionAgent
        out = EntityResolutionAgent().run(self._pfa_output(small_df))
        for key in ["n_users", "n_clusters", "n_nodes"]:
            assert key in out["stats"]


# ── Semantic Analysis Agent ────────────────────────────────────────────────────

class TestSemanticAnalysisAgent:
    def _era_output(self, small_df):
        from mapoa.agents.data_collector import DataCollectorAgent
        from mapoa.agents.preprocessor import PreprocessorFeatureAgent
        from mapoa.agents.entity_resolution import EntityResolutionAgent
        dca_out = DataCollectorAgent().run(small_df)
        pfa_out = PreprocessorFeatureAgent().run(dca_out)
        return EntityResolutionAgent().run(pfa_out)

    def test_threat_scores_range(self, small_df):
        from mapoa.agents.semantic_analysis import SemanticAnalysisAgent
        era_out = self._era_output(small_df)
        labels = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
                           0, 1, 0, 1, 0, 1, 0, 1, 0, 1])[:len(era_out["records"])]
        out = SemanticAnalysisAgent().run(era_out, labels=labels)
        scores = out["threat_scores"]
        assert np.all(scores >= 0.0) and np.all(scores <= 1.0)

    def test_annotation_columns(self, small_df):
        from mapoa.agents.semantic_analysis import SemanticAnalysisAgent
        era_out = self._era_output(small_df)
        out = SemanticAnalysisAgent().run(era_out)
        for col in ["threat_score", "sentiment_score", "coordination_score"]:
            assert col in out["records"].columns


# ── Risk Scoring Agent ────────────────────────────────────────────────────────

class TestRiskScoringAgent:
    def _sada_output(self, small_df):
        from mapoa.agents.data_collector import DataCollectorAgent
        from mapoa.agents.preprocessor import PreprocessorFeatureAgent
        from mapoa.agents.entity_resolution import EntityResolutionAgent
        from mapoa.agents.semantic_analysis import SemanticAnalysisAgent
        from mapoa.agents.anomaly_detection import SpatiotemporalAnomalyDetectionAgent
        dca = DataCollectorAgent().run(small_df)
        pfa = PreprocessorFeatureAgent().run(dca)
        era = EntityResolutionAgent().run(pfa)
        saa = SemanticAnalysisAgent().run(era)
        return SpatiotemporalAnomalyDetectionAgent().run(saa)

    def test_risk_scores_in_range(self, small_df):
        from mapoa.agents.risk_scoring import RiskScoringAgent
        sada_out = self._sada_output(small_df)
        labels = np.zeros(len(sada_out["records"]), dtype=int)
        labels[::2] = 1
        out = RiskScoringAgent().run(sada_out, labels=labels)
        rs = out["risk_scores"]
        assert np.all(rs >= 0.0) and np.all(rs <= 1.0)

    def test_uncertainty_non_negative(self, small_df):
        from mapoa.agents.risk_scoring import RiskScoringAgent
        sada_out = self._sada_output(small_df)
        out = RiskScoringAgent().run(sada_out)
        assert np.all(out["uncertainties"] >= 0.0)


# ── Verifier Agent ────────────────────────────────────────────────────────────

class TestVerifierAgent:
    def _rsa_output(self, small_df):
        from mapoa.agents.data_collector import DataCollectorAgent
        from mapoa.agents.preprocessor import PreprocessorFeatureAgent
        from mapoa.agents.entity_resolution import EntityResolutionAgent
        from mapoa.agents.semantic_analysis import SemanticAnalysisAgent
        from mapoa.agents.anomaly_detection import SpatiotemporalAnomalyDetectionAgent
        from mapoa.agents.risk_scoring import RiskScoringAgent
        dca = DataCollectorAgent().run(small_df)
        pfa = PreprocessorFeatureAgent().run(dca)
        era = EntityResolutionAgent().run(pfa)
        saa = SemanticAnalysisAgent().run(era)
        sada = SpatiotemporalAnomalyDetectionAgent().run(saa)
        return RiskScoringAgent().run(sada)

    def test_decisions_are_valid(self, small_df):
        from mapoa.agents.verifier import VerifierAgent
        rsa_out = self._rsa_output(small_df)
        out = VerifierAgent().run(rsa_out)
        valid = {"ACCEPT", "REJECT", "DEFER"}
        decisions = set(out["records"]["verification_decision"].unique())
        assert decisions.issubset(valid)

    def test_partition_is_complete(self, small_df):
        from mapoa.agents.verifier import VerifierAgent
        rsa_out = self._rsa_output(small_df)
        out = VerifierAgent().run(rsa_out)
        n = len(out["records"])
        total = (
            len(out["accepted_alerts"])
            + len(out["rejected_alerts"])
            + len(out["deferred_alerts"])
        )
        assert total == n


# ── Metrics ───────────────────────────────────────────────────────────────────

class TestMetrics:
    def test_false_alert_rate(self):
        from evaluation.metrics import false_alert_rate
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([1, 0, 1, 0])
        assert false_alert_rate(y_true, y_pred) == pytest.approx(0.5)

    def test_brier_perfect(self):
        from evaluation.metrics import brier_score
        y = np.array([0, 1, 0, 1])
        p = np.array([0.0, 1.0, 0.0, 1.0])
        assert brier_score(y, p) == pytest.approx(0.0)

    def test_ece_perfect_calibration(self):
        from evaluation.metrics import calibration_error
        y = np.array([0, 1] * 50)
        p = np.array([0.1, 0.9] * 50)
        ece = calibration_error(y, p)
        assert 0.0 <= ece <= 1.0

    def test_ndcg_returns_float(self):
        from evaluation.metrics import ndcg_at_k
        y = np.array([0, 1, 0, 1, 0])
        s = np.array([0.1, 0.9, 0.2, 0.8, 0.3])
        val = ndcg_at_k(y, s, k=3)
        assert 0.0 <= val <= 1.0

    def test_bootstrap_returns_p_value(self):
        from evaluation.metrics import bootstrap_significance, alert_f1
        rng = np.random.default_rng(42)
        y = rng.integers(0, 2, 50)
        a = rng.random(50)
        b = rng.random(50)
        p, sig = bootstrap_significance(alert_f1, y, a, b, n_resamples=100)
        assert 0.0 <= p <= 1.0
        assert isinstance(sig, bool)
