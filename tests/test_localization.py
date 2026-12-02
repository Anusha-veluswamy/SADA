"""Tests for Stage 6 community localization."""

from __future__ import annotations

import unittest

from spectral_ids.graph import Communication, TimeWindow
from spectral_ids.localization import (
    TrafficBaselineModel,
    _select_flagged_community,
    find_changed_nodes,
    find_structural_anomaly_windows,
    localize_window,
    run_louvain,
)


class LocalizationTests(unittest.TestCase):
    def test_find_changed_nodes_compares_by_node_name_and_skips_zero_signs(self):
        changed = find_changed_nodes(
            ("d", "b", "extra", "a", "c"),
            (-0.2, -0.6, 0.9, 0.4, 0.3),
            ("a", "b", "c", "d"),
            (0.5, -0.5, 0.0, 0.25),
        )

        self.assertEqual(changed, ["d"])

    def test_find_changed_nodes_aligns_arbitrary_global_eigenvector_sign(self):
        changed = find_changed_nodes(
            ("a", "b", "c"),
            (-1.0, 1.0, -1.0),
            ("a", "b", "c"),
            (1.0, -1.0, 1.0),
        )

        self.assertEqual(changed, [])

    def test_select_flagged_community_uses_overlap_then_concentration(self):
        _, sizes, community_id, community, concentration = _select_flagged_community(
            {
                "a": 1,
                "b": 1,
                "c": 1,
                "d": 1,
                "e": 2,
                "f": 2,
                "g": 2,
            },
            ["a", "b", "e", "f"],
            min_community_size=3,
        )

        self.assertEqual(sizes, {1: 4, 2: 3})
        self.assertEqual(community_id, 2)
        self.assertEqual(community, ["e", "f", "g"])
        self.assertAlmostEqual(concentration, 2 / 3)

    def test_select_flagged_community_ignores_tiny_communities(self):
        _, _, community_id, community, concentration = _select_flagged_community(
            {"a": 1, "b": 2, "c": 2},
            ["a"],
            min_community_size=2,
        )

        self.assertIsNone(community_id)
        self.assertEqual(community, [])
        self.assertEqual(concentration, 0.0)

    def test_run_louvain_strips_zero_weight_edges(self):
        snapshot = TimeWindow(
            index=0,
            start=0.0,
            end=60.0,
            communications=(
                Communication(1.0, "a", "b", 0.0),
                Communication(2.0, "b", "c", 0.0),
            ),
        )

        partition, modularity = run_louvain(snapshot, nodes=("a", "b", "c"))

        self.assertEqual(set(partition), {"a", "b", "c"})
        self.assertEqual(len(set(partition.values())), 3)
        self.assertEqual(modularity, 0.0)

    def test_localize_window_handles_empty_snapshot(self):
        result = localize_window(
            TimeWindow(index=4, start=240.0, end=300.0, communications=()),
            v2_baseline=(1.0, -1.0),
            nodes_baseline=("a", "b"),
        )

        self.assertEqual(result.window, 5)
        self.assertEqual(result.changed_nodes, [])
        self.assertIsNone(result.flagged_community_id)

    def test_residual_localization_finds_new_star_subgraph(self):
        nodes = ("hub", "a", "b", "c", "d", "e")
        baseline_windows = tuple(
            TimeWindow(
                index=index,
                start=index * 60,
                end=(index + 1) * 60,
                communications=(Communication(index, "hub", "a", 10.0),),
            )
            for index in range(3)
        )
        attack_window = TimeWindow(
            index=3,
            start=180,
            end=240,
            communications=(
                Communication(181, "hub", "a", 120.0),
                Communication(182, "hub", "b", 120.0),
                Communication(183, "hub", "c", 120.0),
                Communication(184, "hub", "d", 120.0),
                Communication(185, "hub", "e", 120.0),
            ),
        )
        all_windows = (*baseline_windows, attack_window)
        traffic_baseline = TrafficBaselineModel.fit(all_windows, nodes, baseline_windows=3)

        result = localize_window(
            attack_window,
            v2_baseline=(1.0, -1.0, 1.0, -1.0, 1.0, -1.0),
            nodes_baseline=nodes,
            traffic_baseline=traffic_baseline,
        )

        self.assertEqual(set(result.flagged_community), set(nodes))
        self.assertIn("hub", result.changed_nodes)
        self.assertTrue(result.edge_scores)

    def test_structural_anomaly_windows_marks_large_residual_pattern(self):
        nodes = ("hub", "a", "b", "c", "d", "e")
        windows = tuple(
            TimeWindow(
                index=index,
                start=index * 60,
                end=(index + 1) * 60,
                communications=(Communication(index, "hub", "a", 10.0),),
            )
            for index in range(3)
        ) + (
            TimeWindow(
                index=3,
                start=180,
                end=240,
                communications=(
                    Communication(181, "hub", "a", 120.0),
                    Communication(182, "hub", "b", 120.0),
                    Communication(183, "hub", "c", 120.0),
                    Communication(184, "hub", "d", 120.0),
                    Communication(185, "hub", "e", 120.0),
                ),
            ),
        )

        scores = find_structural_anomaly_windows(
            windows,
            nodes,
            baseline_windows=3,
            score_threshold=45.0,
        )

        self.assertIn(4, scores)


if __name__ == "__main__":
    unittest.main()
