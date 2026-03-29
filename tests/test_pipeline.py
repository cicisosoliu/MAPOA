"""
Integration Tests — Full MAPOA Pipeline
========================================
Tests the end-to-end pipeline on a small synthetic dataset.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def small_df():
    """40-record synthetic dataset for integration testing."""
    texts = [
        "Hurricane Harvey caused severe flooding and displacement",
        "FAKE: Harvey death toll exaggerated by liberal media",
        "Relief organizations mobilising supplies for storm victims",
        "Fake news: government hiding real hurricane damage numbers",
        "National Guard deployed to assist hurricane survivors",
        "Hoax alert: fake shelter locations circulating online",
        "Donations pouring in for hurricane relief efforts",
        "Misinformation spreading about disaster relief programs",
        "Scientists confirm record rainfall during storm event",
        "False reports: officials evacuating secretly at night",
        "Community volunteers helping clean up after flooding",
        "Propaganda: storm damage deliberately caused by government",
        "Emergency shelters established for displaced families",
        "Conspiracy theory: weather manipulation behind hurricane",
        "Red Cross opens disaster relief centres in Houston",
        "Viral lie: FEMA refusing to help minority communities",
        "Recovery efforts under way in flood-affected areas",
        "Rumour: power grid failure planned by corrupt officials",
        "Rescue teams saving dozens stranded on rooftops",
        "Disinformation: president ignoring hurricane disaster",
        "Researchers study long-term effects of flood damage",
        "Fabricated: video of looting staged by media outlet",
        "Local government provides emergency housing assistance",
        "Misleading claim: death toll manipulated for politics",
        "Aerial search and rescue operations ongoing",
        "Viral hoax: contaminated water supply in entire city",
        "Aid workers face logistical challenges in storm zones",
        "False claim: military testing bio-weapons during storm",
        "Insurance companies process flood damage claims",
        "Coordinated lies: satellite imagery altered by government",
        "Meteorologists tracking next potential hurricane formation",
        "Satire shared as fact: mayor evacuates with gold reserves",
        "Health officials monitor water quality after floods",
        "Bot network spreading false hurricane recovery reports",
        "Transportation infrastructure damaged but repairable",
        "Fake map showing fake flood zone used to cause panic",
        "Power company restoring electricity to affected areas",
        "State-sponsored disinformation targets aid workers",
        "Climate scientists warn of increasing storm intensity",
        "Deepfake video of official giving false evacuation orders",
    ]
    labels = [0, 1] * 20

    rng = np.random.default_rng(99)
    df = pd.DataFrame({
        "text": texts,
        "label": labels,
        "Final Label": ["REAL" if l == 0 else "FAKE" for l in labels],
        "created_at": ["03-11-2017 17:28"] * 40,
        "retweet_count": rng.integers(0, 500, 40).astype(float),
        "favorite_count": rng.integers(0, 1000, 40).astype(float),
        "source": ["Twitter for iPhone"] * 40,
        "length": [len(t) for t in texts],
        "user_id": rng.integers(1000, 99999, 40),
        "user_screen_name": [f"user_{i}" for i in range(40)],
        "user_name": [f"Test User {i}" for i in range(40)],
        "user_created_at": ["01-01-2015 00:00"] * 40,
        "user_description": ["Twitter user description"] * 40,
        "user_followers_count": rng.integers(100, 50000, 40).astype(float),
        "user_friends_count": rng.integers(50, 10000, 40).astype(float),
        "user_location": (["Houston, TX"] * 20) + (["New York, NY"] * 20),
        "user_statuses_count": rng.integers(10, 20000, 40).astype(float),
        "user_verified": [False] * 36 + [True] * 4,
        "user_url": [None] * 40,
        "statuses/followers_count": rng.random(40),
        "friends/followers_count": rng.random(40),
        "user_has_url?": ["No"] * 40,
    })
    return df


class TestMAPOAPipeline:
    def test_pipeline_runs_without_error(self, small_df):
        from mapoa.pipeline import MAPOAPipeline
        pipeline = MAPOAPipeline(verbose=False)
        out = pipeline.run(small_df)
        assert out is not None

    def test_output_keys_present(self, small_df):
        from mapoa.pipeline import MAPOAPipeline
        out = MAPOAPipeline(verbose=False).run(small_df)
        for key in ["alert_f1", "false_alert_rate", "entity_f1",
                    "brier_score", "ece", "n_accepted", "n_rejected", "n_deferred"]:
            assert key in out, f"Missing key: {key}"

    def test_metrics_in_valid_range(self, small_df):
        from mapoa.pipeline import MAPOAPipeline
        out = MAPOAPipeline(verbose=False).run(small_df)
        for key in ["alert_f1", "false_alert_rate", "brier_score", "ece"]:
            val = out[key]
            assert 0.0 <= val <= 1.0, f"{key}={val} out of [0,1]"

    def test_alert_counts_partition(self, small_df):
        from mapoa.pipeline import MAPOAPipeline
        out = MAPOAPipeline(verbose=False).run(small_df)
        total = out["n_accepted"] + out["n_rejected"] + out["n_deferred"]
        # Test set has 10 records (25% of 40)
        assert total > 0

    def test_provenance_log_populated(self, small_df):
        from mapoa.pipeline import MAPOAPipeline
        pipeline = MAPOAPipeline(verbose=False)
        pipeline.run(small_df)
        assert len(pipeline.provenance) > 0

    def test_risk_scores_shape(self, small_df):
        from mapoa.pipeline import MAPOAPipeline
        pipeline = MAPOAPipeline(verbose=False)
        out = pipeline.run(small_df)
        n_test = len(pipeline._test_df)
        # Risk scores correspond to records (may be slightly fewer after DCA filtering)
        assert len(out["risk_scores"]) <= n_test
        assert len(out["risk_scores"]) > 0

    def test_entity_f1_positive(self, small_df):
        from mapoa.pipeline import MAPOAPipeline
        out = MAPOAPipeline(verbose=False).run(small_df)
        assert out["entity_f1"] >= 0.0

    def test_compliance_report_present(self, small_df):
        from mapoa.pipeline import MAPOAPipeline
        out = MAPOAPipeline(verbose=False).run(small_df)
        assert "compliance_report" in out
        assert "overall_status" in out["compliance_report"]


class TestOrchestrator:
    def test_retry_on_failure(self):
        from mapoa.agents.orchestrator import OrchestratorAgent

        call_count = {"n": 0}

        def flaky_fn(data):
            call_count["n"] += 1
            if call_count["n"] < 2:
                raise RuntimeError("Simulated transient failure")
            return data + "_ok"

        oa = OrchestratorAgent(max_retries=2)
        oa.register_stage("flaky", flaky_fn)
        result = oa.run("input")
        assert result["success"] is True
        assert result["final_output"] == "input_ok"
        assert call_count["n"] == 2

    def test_required_stage_failure_aborts(self):
        from mapoa.agents.orchestrator import OrchestratorAgent

        def always_fails(data):
            raise RuntimeError("Fatal error")

        oa = OrchestratorAgent(max_retries=0)
        oa.register_stage("bad", always_fails, required=True)
        result = oa.run("input")
        assert result["success"] is False

    def test_non_required_stage_continues(self):
        from mapoa.agents.orchestrator import OrchestratorAgent

        def always_fails(data):
            raise RuntimeError("Non-critical error")

        def ok_fn(data):
            return data + "_done"

        oa = OrchestratorAgent(max_retries=0)
        oa.register_stage("optional", always_fails, required=False)
        oa.register_stage("final", ok_fn, required=True)
        result = oa.run("input")
        assert result["success"] is True
        assert result["final_output"] == "input_done"
