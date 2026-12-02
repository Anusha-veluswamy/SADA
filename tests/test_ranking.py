"""Tests for Stage 6b node ranking."""

from __future__ import annotations

import unittest

from spectral_ids.graph import Communication, TimeWindow
from spectral_ids.localization import LocalizationResult
from spectral_ids.ranking import (
    build_community_subgraph,
    compute_betweenness,
    compute_kcore,
    compute_pagerank,
    rank_community,
    rank_localizations,
)


class RankingTests(unittest.TestCase):
    def test_build_community_subgraph_keeps_only_positive_internal_edges(self):
        snapshot = TimeWindow(
            index=0,
            start=0,
            end=60,
            communications=(
                Communication(1, "a", "b", 2.0),
                Communication(2, "a", "b", 3.0),
                Communication(3, "b", "c", 0.0),
                Communication(4, "a", "outside", 10.0),
            ),
        )

        subgraph = build_community_subgraph(snapshot, ("a", "b", "c"))

        self.assertEqual(set(subgraph.nodes), {"a", "b", "c"})
        self.assertEqual(set(subgraph.edges), {("a", "b")})
        self.assertEqual(subgraph["a"]["b"]["weight"], 5.0)

    def test_compute_kcore_finds_dense_inner_circle(self):
        snapshot = TimeWindow(
            index=0,
            start=0,
            end=60,
            communications=(
                Communication(1, "a", "b", 1.0),
                Communication(2, "a", "c", 1.0),
                Communication(3, "b", "c", 1.0),
                Communication(4, "a", "tail", 1.0),
            ),
        )
        subgraph = build_community_subgraph(snapshot, ("a", "b", "c", "tail"))

        core_numbers, max_core_level, top_nodes = compute_kcore(subgraph)

        self.assertEqual(max_core_level, 2)
        self.assertEqual(top_nodes, ["a", "b", "c"])
        self.assertEqual(core_numbers["tail"], 1)

    def test_compute_betweenness_uses_inverse_weight_as_distance(self):
        snapshot = TimeWindow(
            index=0,
            start=0,
            end=60,
            communications=(
                Communication(1, "a", "bridge", 10.0),
                Communication(2, "bridge", "b", 10.0),
                Communication(3, "a", "b", 1.0),
            ),
        )
        subgraph = build_community_subgraph(snapshot, ("a", "bridge", "b"))

        betweenness = compute_betweenness(subgraph)

        self.assertGreater(betweenness["bridge"], betweenness["a"])
        self.assertGreater(betweenness["bridge"], betweenness["b"])

    def test_compute_pagerank_returns_uniform_scores_for_edgeless_graph(self):
        subgraph = build_community_subgraph(
            TimeWindow(index=0, start=0, end=60, communications=()),
            ("a", "b"),
        )

        pagerank = compute_pagerank(subgraph)

        self.assertEqual(pagerank, {"a": 0.5, "b": 0.5})

    def test_rank_community_combines_top_ranked_nodes(self):
        snapshot = TimeWindow(
            index=6,
            start=360,
            end=420,
            communications=(
                Communication(1, "a", "bridge", 10.0),
                Communication(2, "bridge", "b", 10.0),
                Communication(3, "a", "b", 1.0),
                Communication(4, "bridge", "c", 5.0),
            ),
        )

        result = rank_community(snapshot, ("a", "bridge", "b", "c"))

        self.assertEqual(result.window, 7)
        self.assertEqual(result.community_size, 4)
        self.assertEqual(result.top_betweenness_node, "bridge")
        self.assertIn("bridge", result.multi_ranked_nodes)

    def test_rank_localizations_uses_flagged_communities(self):
        windows = (
            TimeWindow(
                index=0,
                start=0,
                end=60,
                communications=(Communication(1, "a", "b", 1.0),),
            ),
        )
        localizations = (
            LocalizationResult(window=1, flagged_community=["a", "b"]),
        )

        results = rank_localizations(windows, localizations)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].community_size, 2)


if __name__ == "__main__":
    unittest.main()
