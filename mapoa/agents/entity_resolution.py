"""
Entity Resolution Agent (ERA)
==============================
Links cross-platform identities to construct a unified intelligence graph G.

Multi-feature fusion strategy (paper §III-C):
  - Username similarity
  - Profile overlap (description, location)
  - Temporal pattern correlation

Components:
  - Feature Extractor  – multi-signal similarity features
  - Similarity Fuser   – scalar match score s_ij
  - Edge Updater       – commits identity edges to graph G
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import networkx as nx
from sklearn.metrics.pairwise import cosine_similarity

from mapoa.config import ERA_CONFIG
from mapoa.utils import ProvenanceLog, get_logger

logger = get_logger("ERA")


class EntityResolutionAgent:
    """
    Entity Resolution Agent.

    Builds an identity graph where nodes are unique users/entities and
    edges represent resolved cross-platform identity links.
    """

    def __init__(self, config: Optional[Dict] = None, provenance_log: Optional[ProvenanceLog] = None):
        self.cfg = {**ERA_CONFIG, **(config or {})}
        self.provenance = provenance_log or ProvenanceLog()
        self.graph: nx.Graph = nx.Graph()
        self._entity_clusters: Dict[int, List[int]] = {}
        logger.info("EntityResolutionAgent initialised (threshold=%.2f)", self.cfg["edge_threshold"])

    # ── Public interface ──────────────────────────────────────────────────────

    def run(self, pfa_output: Dict[str, Any]) -> Dict[str, Any]:
        """
        Parameters
        ----------
        pfa_output : dict  (output of PreprocessorFeatureAgent.run)

        Returns
        -------
        dict with keys:
            'records'         – df with 'entity_cluster_id' column added
            'graph'           – nx.Graph of resolved identity graph G
            'confirmed_edges' – list of (i, j, score) confirmed identity pairs
            'ambiguous_edges' – list of (i, j, score) uncertain pairs
            'stats'           – entity resolution statistics
        """
        df = pfa_output["records"].copy()
        tfidf_matrix = pfa_output["tfidf_matrix"]
        logger.info("ERA START — %d records", len(df))

        # 1. Build feature matrix per entity (user-level)
        user_features, user_index = self._build_user_features(df, tfidf_matrix)

        # 2. Compute pairwise match scores
        scores = self._compute_match_scores(user_features, df, user_index)

        # 3. Build identity graph
        confirmed, ambiguous = self._update_graph(scores, user_index)

        # 4. Extract connected components as entity clusters
        clusters = list(nx.connected_components(self.graph))
        node_to_cluster = {}
        for cid, cluster in enumerate(clusters):
            for node in cluster:
                node_to_cluster[node] = cid

        # 5. Map clusters back to records
        user_ids = df.get("user_id", pd.Series(range(len(df)), name="user_id"))
        df["entity_id"] = [user_index.get(str(uid), idx) for idx, uid in enumerate(user_ids)]
        df["entity_cluster_id"] = df["entity_id"].map(node_to_cluster).fillna(-1).astype(int)

        stats = {
            "n_users": len(user_index),
            "n_confirmed_edges": len(confirmed),
            "n_ambiguous_edges": len(ambiguous),
            "n_clusters": len(clusters),
            "n_nodes": self.graph.number_of_nodes(),
            "n_edges": self.graph.number_of_edges(),
        }
        logger.info(
            "ERA END — users=%d clusters=%d confirmed_edges=%d ambiguous=%d",
            stats["n_users"], stats["n_clusters"],
            stats["n_confirmed_edges"], stats["n_ambiguous_edges"],
        )

        return {
            "records": df,
            "graph": self.graph,
            "confirmed_edges": confirmed,
            "ambiguous_edges": ambiguous,
            "stats": stats,
            "tfidf_matrix": tfidf_matrix,
            "feature_names": pfa_output["feature_names"],
        }

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _build_user_features(
        self, df: pd.DataFrame, tfidf_matrix
    ) -> Tuple[np.ndarray, Dict[str, int]]:
        """
        Aggregate record-level features to user level.
        Returns (user_feature_matrix, {user_id_str: row_index}).
        """
        uid_col = "user_screen_name" if "user_screen_name" in df.columns else None
        if uid_col and df[uid_col].notna().sum() > 0:
            df["_uid"] = df[uid_col].astype(str).str.lower().str.strip()
        else:
            df["_uid"] = df.index.astype(str)

        user_groups = df.groupby("_uid")
        user_ids = list(user_groups.groups.keys())
        user_index = {uid: i for i, uid in enumerate(user_ids)}

        # Aggregate TF-IDF centroids per user
        tfidf_dense = np.asarray(tfidf_matrix.todense())
        user_tfidf = np.zeros((len(user_ids), tfidf_dense.shape[1]))
        for uid, grp in user_groups:
            idx = user_index[uid]
            rows = grp.index.tolist()
            user_tfidf[idx] = tfidf_dense[rows].mean(axis=0)

        # Aggregate numeric signals per user
        num_cols = [c for c in [
            "threat_keyword_score", "mention_count", "url_count",
            "hashtag_count", "followers_friends_ratio", "text_length",
            "retweet_count", "favorite_count",
        ] if c in df.columns]

        user_num = np.zeros((len(user_ids), len(num_cols)))
        for uid, grp in user_groups:
            idx = user_index[uid]
            user_num[idx] = grp[num_cols].mean(axis=0).values

        # Temporal centroid (window index mean)
        user_temporal = np.zeros((len(user_ids), 1))
        if "time_window" in df.columns:
            for uid, grp in user_groups:
                idx = user_index[uid]
                user_temporal[idx, 0] = grp["time_window"].mean()

        # Concatenate: [tfidf | numeric | temporal]
        user_features = np.hstack([user_tfidf, user_num, user_temporal])
        return user_features, user_index

    def _compute_match_scores(
        self,
        user_features: np.ndarray,
        df: pd.DataFrame,
        user_index: Dict[str, int],
    ) -> List[Tuple[int, int, float]]:
        """
        Compute pairwise Fuse(f_i, f_j) match scores.
        For efficiency we use vectorised cosine similarity.
        """
        if user_features.shape[0] < 2:
            return []

        # Cosine similarity over the full feature vector
        sim_matrix = cosine_similarity(user_features)
        np.fill_diagonal(sim_matrix, 0.0)  # exclude self-loops

        scores = []
        n = sim_matrix.shape[0]
        for i in range(n):
            for j in range(i + 1, n):
                s = float(sim_matrix[i, j])
                if s > 0.0:  # skip zero pairs
                    scores.append((i, j, s))
        return scores

    def _update_graph(
        self, scores: List[Tuple[int, int, float]], user_index: Dict[str, int]
    ) -> Tuple[List, List]:
        """
        Add nodes and edges to the identity graph G.
        Edges above threshold τ_e are confirmed; others are ambiguous.
        """
        tau = self.cfg["edge_threshold"]
        users = list(user_index.keys())
        self.graph.clear()

        # Add all user nodes
        for uid, idx in user_index.items():
            self.graph.add_node(idx, user_id=uid)

        confirmed = []
        ambiguous = []
        for i, j, score in scores:
            if score >= tau:
                self.graph.add_edge(i, j, weight=score, confirmed=True)
                confirmed.append((i, j, score))
                self.provenance.append("ERA", f"{users[i]}-{users[j]}", "EDGE_CONFIRMED",
                                       {"score": round(score, 4)})
            elif score >= tau * 0.7:  # uncertain band
                ambiguous.append((i, j, score))
                self.provenance.append("ERA", f"{users[i]}-{users[j]}", "EDGE_AMBIGUOUS",
                                       {"score": round(score, 4)})

        return confirmed, ambiguous
