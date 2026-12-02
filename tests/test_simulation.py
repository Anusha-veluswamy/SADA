"""Tests for attack-specific traffic rewrites."""

from __future__ import annotations

import unittest

from spectral_ids.graph import Communication
from spectral_ids.simulation import _inject_mitm


class SimulationAttackTests(unittest.TestCase):
    def test_mitm_rewrites_all_client_internal_edges_through_one_router(self):
        groups = {
            "client": ["client-001", "client-002"],
            "internal": ["internal-001", "internal-002"],
            "router": ["router-001", "router-002"],
        }
        communications = [
            Communication(1.0, "client-001", "internal-001", 120.0),
            Communication(2.0, "internal-002", "client-002", 80.0),
            Communication(3.0, "client-001", "router-001", 40.0),
        ]

        _inject_mitm(None, 0.0, 60.0, groups, communications)

        direct_client_internal = [
            item for item in communications
            if {item.source.split("-", 1)[0], item.destination.split("-", 1)[0]} == {"client", "internal"}
        ]
        mitm_edges = [item for item in communications if item.traffic_type == "MITM"]

        self.assertEqual(direct_client_internal, [])
        self.assertEqual(len(mitm_edges), 4)
        self.assertEqual({item.timestamp for item in mitm_edges}, {1.0, 2.0})
        self.assertEqual(sum(item.weight for item in mitm_edges if item.timestamp == 1.0), 120.0)
        self.assertEqual(sum(item.weight for item in mitm_edges if item.timestamp == 2.0), 80.0)
        self.assertTrue(all("router-002" in (item.source, item.destination) for item in mitm_edges))


if __name__ == "__main__":
    unittest.main()
