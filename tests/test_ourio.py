"""Tests for the detector-oriented spectral metrics CSV."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest

import numpy as np

from spectral_ids.analysis import AnalysisResult, SPECTRAL_FEATURE_NAMES, WindowMetrics
from spectral_ids.detectors import DetectorWindowResult
from spectral_ids.localization import LocalizationResult
from spectral_ids.ourio import (
    write_detector_report,
    write_llm_findings,
    write_llm_reports,
    write_localization_report,
    write_ranking_report,
    write_reports,
)
from spectral_ids.ranking import RankingResult


class ReportTests(unittest.TestCase):
    def test_spectral_metrics_has_exactly_five_features_and_attack_type(self):
        result = AnalysisResult((_window(1, ()), _window(2, ("DDoS",))), 1, 3.0, np.zeros((1, 1)))

        with tempfile.TemporaryDirectory() as directory:
            path = write_reports(result, directory)
            with path.open(newline="", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                rows = list(reader)

        self.assertEqual(reader.fieldnames, [*SPECTRAL_FEATURE_NAMES, "attack_type"])
        self.assertEqual(rows[0]["attack_type"], "Normal")
        self.assertEqual(rows[1]["attack_type"], "DDoS")

    def test_localization_report_contains_stage_6_summary_columns(self):
        result = LocalizationResult(
            window=251,
            changed_nodes=["client-001", "client-002"],
            flagged_community_id=3,
            flagged_community=["client-001", "client-002", "web-001"],
            flagged_concentration=2 / 3,
            modularity=0.5,
        )

        with tempfile.TemporaryDirectory() as directory:
            path = write_localization_report((result,), directory)
            with path.open(newline="", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                rows = list(reader)

        self.assertEqual(
            reader.fieldnames,
            [
                "window",
                "changed_node_count",
                "flagged_community_id",
                "flagged_community_size",
                "flagged_concentration",
                "modularity",
                "changed_nodes",
                "flagged_community",
            ],
        )
        self.assertEqual(rows[0]["window"], "251")
        self.assertEqual(rows[0]["changed_node_count"], "2")
        self.assertEqual(rows[0]["flagged_community_size"], "3")
        self.assertEqual(rows[0]["flagged_concentration"], "0.666667")
        self.assertEqual(rows[0]["flagged_community"], "client-001;client-002;web-001")

    def test_detector_report_uses_detector_markings(self):
        analysis_result = AnalysisResult(
            (_window(1, ()), _window(2, ("DDoS",))),
            1,
            3.0,
            np.zeros((1, 1)),
        )
        detector_results = (
            DetectorWindowResult(1, False, False, False, False),
            DetectorWindowResult(2, True, False, True, False),
        )

        with tempfile.TemporaryDirectory() as directory:
            path = write_detector_report(detector_results, analysis_result, directory)
            with path.open(newline="", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                rows = list(reader)

        self.assertEqual(
            reader.fieldnames,
            [
                "window",
                "phase",
                "true",
                "type",
                "CUSUM",
                "PH",
                "Structural",
                "structural_score",
                "CUSUM_crossing",
                "PH_crossing",
            ],
        )
        self.assertEqual(rows[0]["CUSUM"], "False")
        self.assertEqual(rows[1]["window"], "2")
        self.assertEqual(rows[1]["type"], "DDoS")
        self.assertEqual(rows[1]["CUSUM"], "True")
        self.assertEqual(rows[1]["PH"], "False")
        self.assertEqual(rows[1]["Structural"], "False")
        self.assertEqual(rows[1]["CUSUM_crossing"], "True")

    def test_ranking_report_contains_who_stage_summary_columns(self):
        result = RankingResult(
            window=276,
            community_size=3,
            core_numbers={"a": 1, "b": 2},
            max_core_level=2,
            top_kcore_nodes=["b"],
            betweenness={"a": 0.0, "b": 0.75},
            top_betweenness_node="b",
            top_betweenness_score=0.75,
            pagerank={"a": 0.25, "b": 0.75},
            top_pagerank_node="b",
            top_pagerank_score=0.75,
            multi_ranked_nodes=["b"],
        )

        with tempfile.TemporaryDirectory() as directory:
            path = write_ranking_report((result,), directory)
            with path.open(newline="", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                rows = list(reader)

        self.assertEqual(
            reader.fieldnames,
            [
                "window",
                "community_size",
                "max_core_level",
                "top_kcore_nodes",
                "top_betweenness_node",
                "top_betweenness_score",
                "top_pagerank_node",
                "top_pagerank_score",
                "multi_ranked_nodes",
                "core_numbers",
                "betweenness",
                "pagerank",
            ],
        )
        self.assertEqual(rows[0]["window"], "276")
        self.assertEqual(rows[0]["top_betweenness_node"], "b")
        self.assertEqual(rows[0]["top_pagerank_node"], "b")
        self.assertEqual(rows[0]["multi_ranked_nodes"], "b")

    def test_llm_findings_report_writes_structured_stage_7_input(self):
        findings = (
            {
                "window": 276,
                "detection_method": "CUSUM and Page-Hinkley",
                "community_size": 42,
            },
        )

        with tempfile.TemporaryDirectory() as directory:
            path = write_llm_findings(findings, directory)
            with path.open(encoding="utf-8") as file:
                data = json.load(file)

        self.assertEqual(path.name, "llm_findings.json")
        self.assertEqual(data[0]["window"], 276)
        self.assertEqual(data[0]["community_size"], 42)

    def test_llm_reports_writer_groups_reports_by_window(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_llm_reports(((276, "ANOMALY SUMMARY\nInvestigate switch."),), directory)
            text = path.read_text(encoding="utf-8")

        self.assertEqual(path.name, "llm_incident_reports.md")
        self.assertIn("## Window 276", text)
        self.assertIn("Investigate switch.", text)


def _window(number: int, attacks: tuple[str, ...]) -> WindowMetrics:
    return WindowMetrics(
        window_index=number - 1,
        window_number=number,
        start=0,
        end=60,
        phase="Attack" if attacks else "Baseline",
        label=int(bool(attacks)),
        attacks=attacks,
        communication_count=1,
        edge_count=1,
        active_nodes=1,
        fiedler_eigenvalue=1.0,
        eigengap=2.0,
        fiedler_drift=1.0,
        laplacian_change_norm=3.0,
        fiedler_sign_flips=4,
        zero_eigenvalue_multiplicity=1,
        anomaly_score=0.0,
        anomalous=False,
    )
