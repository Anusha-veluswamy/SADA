"""Tests for Stage 7 LLM report findings."""

from __future__ import annotations

import unittest

import spectral_ids.report as report_module
from spectral_ids.detectors import DetectorWindowResult
from spectral_ids.localization import LocalizationResult
from spectral_ids.ranking import RankingResult
from spectral_ids.report import (
    SYSTEM_PROMPT,
    DetectorAlarmInfo,
    build_detector_alarm_infos,
    build_findings_dict,
    generate_threat_report,
)


class ReportStageTests(unittest.TestCase):
    def test_build_detector_alarm_infos_selects_strongest_triggered_feature(self):
        feature_rows = (
            {"feature_a": 10.0, "feature_b": 100.0},
            {"feature_a": 10.0, "feature_b": 100.0},
            {"feature_a": 15.0, "feature_b": 400.0},
        )
        detector_results = (
            DetectorWindowResult(1, False, False, False, False),
            DetectorWindowResult(2, False, False, False, False),
            DetectorWindowResult(
                3,
                True,
                True,
                True,
                True,
                cusum_features=("feature_a", "feature_b"),
                page_hinkley_features=("feature_b",),
                cusum_crossing_features=("feature_a",),
                page_hinkley_crossing_features=("feature_b",),
            ),
        )

        infos = build_detector_alarm_infos(
            detector_results,
            feature_rows,
            ("feature_a", "feature_b"),
            baseline_windows=2,
        )

        self.assertEqual(len(infos), 1)
        self.assertEqual(infos[0].window, 3)
        self.assertEqual(infos[0].triggered_feature, "feature_b")
        self.assertEqual(infos[0].feature_value, 400.0)
        self.assertEqual(infos[0].baseline_mean, 100.0)

    def test_build_findings_dict_merges_detector_localization_and_ranking(self):
        detector_info = DetectorAlarmInfo(
            window=276,
            cusum_triggered=True,
            ph_triggered=True,
            structural_triggered=False,
            triggered_feature="laplacian_change_norm",
            feature_value=152.0,
            baseline_mean=10.0,
        )
        localization = LocalizationResult(
            window=276,
            changed_nodes=["internal-001", "switch-F"],
            flagged_community=["internal-001", "internal-002", "router-F", "switch-F"],
            modularity=0.5371,
        )
        ranking = RankingResult(
            window=276,
            max_core_level=1,
            top_betweenness_node="switch-F",
            top_betweenness_score=0.9994,
            top_pagerank_node="switch-F",
            top_pagerank_score=0.3624,
            multi_ranked_nodes=["internal-001", "router-F", "switch-F"],
        )
        node_groups = {
            "internal-001": "Internal Servers",
            "internal-002": "Internal Servers",
            "router-F": "Routers/Switches",
            "switch-F": "Switches",
        }

        findings = build_findings_dict(
            detector_info,
            localization,
            ranking,
            node_groups,
            "Botnet C2",
        )

        self.assertEqual(findings["window"], 276)
        self.assertEqual(findings["detection_method"], "CUSUM and Page-Hinkley")
        self.assertEqual(findings["deviation_ratio"], 15.2)
        self.assertEqual(findings["community_size"], 4)
        self.assertEqual(findings["community_composition"]["Internal Servers"], 2)
        self.assertEqual(findings["top_betweenness_group"], "Switches")
        self.assertEqual(findings["top_pagerank_score"], 0.362)
        self.assertEqual(findings["max_kcore_level"], 1)

    def test_generate_threat_report_uses_prompt_and_findings_json(self):
        client = _FakeGeminiClient()

        report = generate_threat_report(
            {"window": 276, "detection_method": "CUSUM"},
            model="test-model",
            client=client,
        )

        self.assertEqual(report, "generated report")
        self.assertEqual(client.interactions.request["model"], "test-model")
        self.assertEqual(client.interactions.request["system_instruction"], SYSTEM_PROMPT)
        self.assertEqual(
            client.interactions.request["generation_config"],
            {"max_output_tokens": 4096, "temperature": 0.0},
        )
        self.assertIn('"window": 276', client.interactions.request["input"])

    def test_generate_threat_report_passes_explicit_api_key_to_gemini_client(self):
        fake_genai = _FakeGenaiModule()
        original_genai = report_module.genai
        try:
            report_module.genai = fake_genai
            report = report_module.generate_threat_report(
                {"window": 276},
                api_key="test-api-key",
            )
        finally:
            report_module.genai = original_genai

        self.assertEqual(report, "generated report")
        self.assertEqual(fake_genai.api_key, "test-api-key")


class _FakeGeminiClient:
    def __init__(self):
        self.interactions = _FakeInteractions()


class _FakeGenaiModule:
    def __init__(self):
        self.api_key = None

    def Client(self, api_key=None):
        self.api_key = api_key
        return _FakeGeminiClient()


class _FakeInteractions:
    def create(self, **request):
        self.request = request
        return _FakeResponse()


class _FakeResponse:
    output_text = "generated report"


if __name__ == "__main__":
    unittest.main()
