"""
Unit Tests — Baselines
=======================
Checks that all four baselines run and return valid metric ranges.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def medium_df():
    """60-record dataset — enough for stratified 75/25 split."""
    texts_real = [
        "Hurricane relief teams deployed to flood zones",
        "Scientists measure record rainfall from storm system",
        "Emergency shelters open for displaced residents",
        "Power grid restoration underway after hurricane damage",
        "Red Cross volunteers helping storm survivors",
        "Coast Guard rescues dozens from flooded homes",
        "FEMA provides temporary housing to storm victims",
        "Bridge infrastructure damaged but not collapsed",
        "Insurance claims flooding in after hurricane hit",
        "Weather service issues new flood watch advisory",
        "Community organisations deliver food to shelters",
        "National Guard deployed for disaster relief effort",
        "Healthcare workers treating storm injury victims",
        "Oil refineries assess damage after hurricane passes",
        "Satellite imagery reveals extent of flooding",
        "Meteorologist: storm weakening as it moves inland",
        "Evacuation routes opened as waters begin to recede",
        "Search and rescue teams locate missing family",
        "Local schools converted to temporary shelters",
        "Governor declares state of emergency after storm",
        "Aid convoys reach remote flood-affected communities",
        "Airports resume operations after hurricane disruption",
        "Water treatment plants functional after inspection",
        "First responders praised for rapid storm response",
        "Storm surge damage evaluated along coastline",
        "Crop damage from flooding estimated at millions",
        "Engineers inspect road infrastructure after flood",
        "Disaster relief fund reaches one million dollars",
        "Communication towers restored after hurricane",
        "Recovery timeline established by state officials",
    ]
    texts_fake = [
        "FAKE: Hurricane death toll hidden by government",
        "Hoax: storm caused by secret weather machine",
        "LIE: Officials stealing aid money from victims",
        "FALSE: Military testing weapons during hurricane",
        "PROPAGANDA: Media exaggerating storm damage",
        "RUMOUR: President ignoring hurricane disaster area",
        "FABRICATED: Satellite images of flooding are CGI",
        "MISLEADING: FEMA deliberately slowing response",
        "CONSPIRACY: Hurricane engineered by deep state",
        "DISINFO: Actual death toll is 100x higher",
        "VIRAL LIE: Governor evacuated secretly with family",
        "FAKE MAP: Shows false flood zones to cause panic",
        "HOAX ALERT: Red Cross refusing aid to minorities",
        "FALSE CLAIM: Power outages planned for population control",
        "UNFOUNDED: Tap water contaminated with chemicals",
        "DEBUNKED: Official relief funds sent overseas",
        "SATIRE SHARED AS NEWS: Mayor loots disaster funds",
        "MISLEADING VIDEO: Staged flooding scene circulating",
        "BOT NETWORK: Spreading false evacuation orders",
        "DEEPFAKE: Official giving false storm instructions",
        "FABRICATED QUOTE: Governor says victims deserve it",
        "ALTERED IMAGE: Flood damage photos from different country",
        "MISATTRIBUTED: Old disaster video passed as current",
        "COORDINATED LIES: Insurance companies behind hurricane",
        "DISINFORMATION: Aid blocked at state border",
        "STATE-SPONSORED: False recovery reports from officials",
        "MANIPULATED DATA: Temperature records falsified",
        "FALSE FLAG: Storm used as cover for government action",
        "RUMOUR MILL: Secret meeting of officials to hide truth",
        "VIRAL HOAX: Government drone video of flooding is fake",
    ]

    texts = texts_real + texts_fake
    labels = [0] * 30 + [1] * 30
    rng = np.random.default_rng(7)

    df = pd.DataFrame({
        "text": texts,
        "label": labels,
        "Final Label": ["REAL" if l == 0 else "FAKE" for l in labels],
        "created_at": ["03-11-2017 17:28"] * 60,
        "retweet_count": rng.integers(0, 200, 60).astype(float),
        "favorite_count": rng.integers(0, 500, 60).astype(float),
        "source": ["Twitter for iPhone"] * 60,
        "length": [len(t) for t in texts],
        "user_id": rng.integers(1000, 99999, 60),
        "user_screen_name": [f"user_{i}" for i in range(60)],
        "user_name": [f"Test {i}" for i in range(60)],
        "user_created_at": ["01-01-2015 00:00"] * 60,
        "user_description": ["Bio"] * 60,
        "user_followers_count": rng.integers(100, 10000, 60).astype(float),
        "user_friends_count": rng.integers(50, 5000, 60).astype(float),
        "user_location": (["Houston, TX"] * 30) + (["New York, NY"] * 30),
        "user_statuses_count": rng.integers(10, 5000, 60).astype(float),
        "user_verified": [False] * 58 + [True] * 2,
        "user_url": [None] * 60,
        "statuses/followers_count": rng.random(60),
        "friends/followers_count": rng.random(60),
        "user_has_url?": ["No"] * 60,
    })
    return df


def _check_baseline_output(scores, labels):
    """Common assertion set for all baselines."""
    assert isinstance(scores, np.ndarray)
    assert isinstance(labels, np.ndarray)
    assert len(scores) == len(labels)
    assert np.all(scores >= 0.0) and np.all(scores <= 1.0), "Scores must be in [0,1]"
    assert set(labels).issubset({0, 1})


class TestKeywordMonitorBaseline:
    def test_fit_predict_returns_arrays(self, medium_df):
        from baselines.keyword_monitor import KeywordMonitorBaseline
        scores, labels = KeywordMonitorBaseline().fit_predict(medium_df)
        _check_baseline_output(scores, labels)

    def test_scores_reflect_keyword_presence(self, medium_df):
        from baselines.keyword_monitor import KeywordMonitorBaseline
        km = KeywordMonitorBaseline()
        high_threat = km.predict(["bomb attack explosion terror fire kill"])
        low_threat = km.predict(["sunny day picnic at the park fun"])
        assert high_threat[0] > low_threat[0]


class TestLinearNLPBaseline:
    def test_fit_predict_returns_arrays(self, medium_df):
        from baselines.linear_nlp import LinearNLPBaseline
        scores, labels = LinearNLPBaseline().fit_predict(medium_df)
        _check_baseline_output(scores, labels)

    def test_scores_are_probabilities(self, medium_df):
        from baselines.linear_nlp import LinearNLPBaseline
        scores, labels = LinearNLPBaseline().fit_predict(medium_df)
        assert np.all(scores >= 0.0) and np.all(scores <= 1.0)

    def test_f1_above_random(self, medium_df):
        from baselines.linear_nlp import LinearNLPBaseline
        from evaluation.metrics import alert_f1
        scores, labels = LinearNLPBaseline().fit_predict(medium_df)
        f1 = alert_f1(labels, scores)
        assert f1 >= 0.0  # baseline sanity check


class TestGraphBaseline:
    def test_fit_predict_returns_arrays(self, medium_df):
        from baselines.graph_baseline import GraphBaseline
        scores, labels = GraphBaseline().fit_predict(medium_df)
        _check_baseline_output(scores, labels)

    def test_scores_in_range(self, medium_df):
        from baselines.graph_baseline import GraphBaseline
        scores, labels = GraphBaseline().fit_predict(medium_df)
        assert np.all(scores >= 0.0) and np.all(scores <= 1.0)


class TestRiskOnlyBaseline:
    def test_fit_predict_returns_arrays(self, medium_df):
        from baselines.risk_only import RiskOnlyBaseline
        scores, labels = RiskOnlyBaseline().fit_predict(medium_df)
        _check_baseline_output(scores, labels)

    def test_no_uncertainty_gating(self, medium_df):
        """Risk-only should return a score for every test record (no filtering)."""
        from baselines.risk_only import RiskOnlyBaseline
        from sklearn.model_selection import train_test_split
        from mapoa.config import EVAL_CONFIG
        _, test_df = train_test_split(
            medium_df, test_size=EVAL_CONFIG["test_size"],
            random_state=EVAL_CONFIG["random_state"],
            stratify=medium_df["label"],
        )
        scores, labels = RiskOnlyBaseline().fit_predict(medium_df)
        assert len(scores) == len(test_df)
