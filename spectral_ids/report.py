"""LLM report generation for SADA Stage 7."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from .analysis import WindowMetrics
from .detectors import DetectorWindowResult
from .localization import LocalizationResult, STRUCTURAL_SCORE_THRESHOLD
from .ranking import RankingResult

try:
    from google import genai
except ImportError:  # pragma: no cover - depends on local optional package
    genai = None


DEFAULT_REPORT_MODEL = "gemini-3.5-flash"

DEFAULT_NODE_GROUP_LABELS = {
    "client": "Client Workstations",
    "internal": "Internal Servers",
    "web": "Web/Edge Servers",
    "router": "Routers/Switches",
    "switch": "Switches",
    "iot": "IoT/Peripheral Devices",
}


@dataclass(frozen=True)
class DetectorAlarmInfo:
    """Which change-point detector fired, and on which feature."""

    window: int
    cusum_triggered: bool
    ph_triggered: bool
    structural_triggered: bool
    triggered_feature: str
    feature_value: float
    baseline_mean: float
    # "baseline_mean" for spectral features; "alarm_threshold" for the structural score,
    # whose reference value is the alarm threshold tau, not a calibration mean.
    reference_kind: str = "baseline_mean"


def build_detector_alarm_infos(
    detector_results: Sequence[DetectorWindowResult],
    feature_rows: Sequence[Mapping[str, object]],
    feature_names: Sequence[str],
    baseline_windows: int,
) -> tuple[DetectorAlarmInfo, ...]:
    """Build one report alarm object for each detector-marked window."""
    if baseline_windows < 1:
        raise ValueError("baseline_windows must be at least 1")
    if baseline_windows > len(feature_rows):
        raise ValueError("baseline_windows cannot exceed the number of feature rows")
    if len(detector_results) != len(feature_rows):
        raise ValueError("detector_results and feature_rows must have the same length")

    baseline_means = _baseline_means(feature_rows[:baseline_windows], feature_names)
    return tuple(
        build_detector_alarm_info(detector_result, feature_row, baseline_means)
        for detector_result, feature_row in zip(detector_results, feature_rows)
        if detector_result.marked
    )


def build_detector_alarm_info(
    detector_result: DetectorWindowResult,
    feature_row: Mapping[str, object],
    baseline_means: Mapping[str, float],
) -> DetectorAlarmInfo:
    """Select the strongest detector feature for one marked window."""
    triggered_features = _triggered_features(detector_result)
    if not triggered_features and detector_result.structural:
        return DetectorAlarmInfo(
            window=detector_result.window_number,
            cusum_triggered=False,
            ph_triggered=False,
            structural_triggered=True,
            triggered_feature="structural_residual_score",
            feature_value=detector_result.structural_score,
            baseline_mean=STRUCTURAL_SCORE_THRESHOLD,
            reference_kind="alarm_threshold",
        )
    if not triggered_features:
        raise ValueError("detector_result does not contain any triggered features")

    triggered_feature = max(
        triggered_features,
        key=lambda feature: _deviation_score(
            _row_float(feature_row, feature),
            baseline_means[feature],
        ),
    )
    return DetectorAlarmInfo(
        window=detector_result.window_number,
        cusum_triggered=detector_result.cusum,
        ph_triggered=detector_result.page_hinkley,
        structural_triggered=detector_result.structural,
        triggered_feature=triggered_feature,
        feature_value=_row_float(feature_row, triggered_feature),
        baseline_mean=baseline_means[triggered_feature],
    )


def build_report_findings(
    detector_results: Sequence[DetectorWindowResult],
    windows: Sequence[WindowMetrics],
    localizations: Sequence[LocalizationResult],
    rankings: Sequence[RankingResult],
    node_groups: Mapping[str, str],
    feature_names: Sequence[str],
    baseline_windows: int,
) -> tuple[dict[str, object], ...]:
    """Assemble findings dictionaries for detector-marked localized windows."""
    feature_rows = tuple(window.spectral_features() for window in windows)
    detector_infos = build_detector_alarm_infos(
        detector_results,
        feature_rows,
        feature_names,
        baseline_windows,
    )
    windows_by_number = {window.window_number: window for window in windows}
    localizations_by_window = {
        localization.window: localization
        for localization in localizations
    }
    rankings_by_window = {
        ranking.window: ranking
        for ranking in rankings
    }

    findings = []
    for detector_info in detector_infos:
        loc_result = localizations_by_window.get(detector_info.window)
        rank_result = rankings_by_window.get(detector_info.window)
        window = windows_by_number.get(detector_info.window)
        if loc_result is None or rank_result is None or window is None:
            continue
        attack_type = ";".join(window.attacks) if window.attacks else "Normal"
        findings.append(
            build_findings_dict(
                detector_info,
                loc_result,
                rank_result,
                node_groups,
                attack_type,
            )
        )
    return tuple(findings)


def build_findings_dict(
    detector_info: DetectorAlarmInfo,
    loc_result: LocalizationResult,
    rank_result: RankingResult,
    node_groups: Mapping[str, str],
    attack_type: str,
) -> dict[str, object]:
    """Assemble all upstream pipeline output into one dictionary.

    ``attack_type`` is accepted for API compatibility but deliberately NOT included in the
    findings: the LLM must never see ground-truth labels.
    """
    deviation_ratio = (
        detector_info.feature_value / detector_info.baseline_mean
        if detector_info.baseline_mean > 0
        else float("inf")
    )
    composition: dict[str, int] = {}
    for node in loc_result.flagged_community:
        group = node_groups.get(node, "unknown")
        composition[group] = composition.get(group, 0) + 1

    top_betweenness_group = node_groups.get(
        rank_result.top_betweenness_node,
        "unknown",
    )
    top_pagerank_group = node_groups.get(
        rank_result.top_pagerank_node,
        "unknown",
    )

    findings: dict[str, object] = {
        "window": detector_info.window,
        "detection_method": _detection_method(detector_info),
        "triggered_feature": detector_info.triggered_feature,
        "feature_value": round(detector_info.feature_value, 1),
    }
    if detector_info.reference_kind == "alarm_threshold":
        findings["alarm_threshold"] = round(detector_info.baseline_mean, 1)
        findings["score_to_threshold_ratio"] = round(deviation_ratio, 1)
    else:
        findings["baseline_mean"] = round(detector_info.baseline_mean, 1)
        findings["deviation_ratio"] = round(deviation_ratio, 1)
    # Residual-edge localization does not run Louvain, so modularity is reported only
    # when the Fiedler-Louvain fallback produced the flagged community.
    residual = bool(loc_result.edge_scores)
    findings["localization_method"] = (
        "structural residual edges" if residual else "Fiedler sign change + Louvain communities"
    )
    findings["community_size"] = len(loc_result.flagged_community)
    findings["community_composition"] = composition
    if not residual:
        findings["modularity"] = round(loc_result.modularity, 3)
    return findings | {
        "changed_node_count": len(loc_result.changed_nodes),
        "top_betweenness_node": rank_result.top_betweenness_node,
        "top_betweenness_group": top_betweenness_group,
        "top_betweenness_score": round(rank_result.top_betweenness_score, 3),
        "top_pagerank_node": rank_result.top_pagerank_node,
        "top_pagerank_group": top_pagerank_group,
        "top_pagerank_score": round(rank_result.top_pagerank_score, 3),
        "max_kcore_level": rank_result.max_core_level,
        "multi_ranked_nodes": rank_result.multi_ranked_nodes,
    }


def build_node_group_map(nodes: Iterable[str]) -> dict[str, str]:
    """Infer human-readable device groups from simulated node names."""
    return {
        node: DEFAULT_NODE_GROUP_LABELS.get(_node_prefix(node), "unknown")
        for node in nodes
    }


SYSTEM_PROMPT = """You are a network security analyst assistant.
You will be given structured findings from an automated, deterministic
anomaly detection system. Every number in the findings has already been
computed by graph-theoretic algorithms; you are not detecting anything
yourself. Write a clear, concise incident report in plain English using
exactly this structure:
1. ANOMALY SUMMARY (when, and what statistical signal triggered it)
2. STRUCTURAL CHANGE (what changed in the communication pattern)
3. AFFECTED DEVICES (the flagged group, by device type)
4. HIGHEST-RISK DEVICES (the top-ranked nodes and their role)
5. RECOMMENDED ACTIONS (short, prioritized next steps)
Rules:
- Do not invent any fact not present in the findings you are given.
- Refer to devices by their group/type, not internal graph IDs,
 unless a specific ID is the clearest way to refer to one device.
- Be specific and actionable.
- Keep the entire report under 200 words."""

USER_PROMPT_TEMPLATE = """Detection findings:
{findings_json}
Write the incident report now."""


def generate_threat_report(
    findings: Mapping[str, object],
    model: str = DEFAULT_REPORT_MODEL,
    api_key: str | None = None,
    client: object | None = None,
) -> str:
    """Generate a plain-language incident report from findings."""
    if client is None:
        if genai is None:
            raise RuntimeError("google-genai must be installed to generate LLM reports")
        client = (
            genai.Client(api_key=api_key)
            if api_key
            else genai.Client()
        )

    user_prompt = USER_PROMPT_TEMPLATE.format(
        findings_json=json.dumps(findings, indent=2),
    )
    response = client.interactions.create(
        model=model,
        system_instruction=SYSTEM_PROMPT,
        input=user_prompt,
        generation_config={"max_output_tokens": 4096, "temperature": 0.0},
    )
    return response.output_text


def _detection_method(detector_info: DetectorAlarmInfo) -> str:
    methods = []
    if detector_info.cusum_triggered:
        methods.append("CUSUM")
    if detector_info.ph_triggered:
        methods.append("Page-Hinkley")
    if detector_info.structural_triggered:
        methods.append("Structural residual")
    if len(methods) > 1:
        return ", ".join(methods[:-1]) + f" and {methods[-1]}"
    if methods:
        return methods[0]
    return "No detector"


def _triggered_features(detector_result: DetectorWindowResult) -> tuple[str, ...]:
    ordered = (
        *detector_result.cusum_crossing_features,
        *detector_result.page_hinkley_crossing_features,
        *detector_result.cusum_features,
        *detector_result.page_hinkley_features,
    )
    return tuple(dict.fromkeys(ordered))


def _baseline_means(
    baseline_rows: Sequence[Mapping[str, object]],
    feature_names: Sequence[str],
) -> dict[str, float]:
    return {
        feature: sum(_row_float(row, feature) for row in baseline_rows) / len(baseline_rows)
        for feature in feature_names
    }


def _deviation_score(value: float, baseline_mean: float) -> float:
    if baseline_mean == 0:
        return abs(value)
    return abs(value - baseline_mean) / abs(baseline_mean)


def _row_float(row: Mapping[str, object], feature: str) -> float:
    try:
        return float(row[feature])
    except KeyError as error:
        raise ValueError(f"missing feature column: {feature}") from error


def _node_prefix(node: str) -> str:
    return node.replace("_", "-").split("-", 1)[0]
