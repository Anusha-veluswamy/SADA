"""Command-line interface for spectral network analysis."""

from __future__ import annotations

import argparse
import getpass
from dataclasses import replace

from .analysis import DETECTION_FEATURE_NAMES, SPECTRAL_FEATURE_NAMES, SpectralAnalyzer
from .detectors import detect_feature_windows
from .graph import build_time_windows
from .localization import find_structural_anomaly_windows, localize_windows
from .ourio import (
    read_communications,
    write_detector_report,
    write_llm_findings,
    write_llm_reports,
    write_localization_report,
    write_ranking_report,
    write_reports,
)
from .ranking import rank_localizations
from .report import (
    DEFAULT_REPORT_MODEL,
    build_node_group_map,
    build_report_findings,
    generate_threat_report,
)
from .simulation import make_nodes, simulate_windows
from .visualization import create_visualizations

def run_simulation(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--generate-llm-reports",
        action="store_true",
        help="call the configured Gemini API to generate Stage 7 incident reports",
    )
    parser.add_argument(
        "--llm-model",
        default=DEFAULT_REPORT_MODEL,
        help="Gemini model to use for Stage 7 incident reports",
    )
    parser.add_argument(
        "--gemini-api-key",
        default=None,
        help="Gemini API key to use for Stage 7 incident reports",
    )
    parser.add_argument(
        "--prompt-gemini-api-key",
        action="store_true",
        help="prompt for the Gemini API key without echoing it",
    )
    args, _unknown = parser.parse_known_args(argv)
    gemini_api_key = args.gemini_api_key
    if args.prompt_gemini_api_key:
        gemini_api_key = getpass.getpass("Gemini API key: ")

    nodes = make_nodes()
    windows = simulate_windows(window_seconds=60, seed=1337)

    result = SpectralAnalyzer(
        nodes,
        baseline_windows=150,
        anomaly_threshold=3,
    ).analyze(windows)
    metrics_path = write_reports(result, "output")
    detector_results = detect_feature_windows(
        tuple(window.spectral_features() for window in result.windows),
        DETECTION_FEATURE_NAMES,
        result.baseline_windows,
    )
    structural_scores = find_structural_anomaly_windows(
        windows,
        nodes,
        result.baseline_windows,
    )
    detector_results = tuple(
        replace(
            detector_result,
            structural=detector_result.window_number in structural_scores,
            structural_score=round(
                structural_scores.get(detector_result.window_number, 0.0),
                4,
            ),
        )
        for detector_result in detector_results
    )
    detector_path = write_detector_report(detector_results, result, "output")
    detector_marked_windows = tuple(
        detector_result.window_number
        for detector_result in detector_results
        if detector_result.marked
    )
    localization_results = localize_windows(
        windows,
        result.baseline_laplacian,
        nodes,
        detector_marked_windows,
        baseline_windows=result.baseline_windows,
    )
    localization_path = write_localization_report(localization_results, "output")
    ranking_results = rank_localizations(windows, localization_results)
    ranking_path = write_ranking_report(ranking_results, "output")
    llm_findings = build_report_findings(
        detector_results,
        result.windows,
        localization_results,
        ranking_results,
        build_node_group_map(nodes),
        SPECTRAL_FEATURE_NAMES,
        result.baseline_windows,
    )
    llm_findings_path = write_llm_findings(llm_findings, "output")
    llm_reports_path = None
    if args.generate_llm_reports:
        llm_reports = tuple(
            (
                int(finding["window"]),
                generate_threat_report(
                    finding,
                    model=args.llm_model,
                    api_key=gemini_api_key,
                ),
            )
            for finding in llm_findings
        )
        llm_reports_path = write_llm_reports(llm_reports, "output")

    print(f"Analyzed {len(nodes)} nodes across {len(windows)} time windows.")
    print("window  phase       label  fiedler     eigengap    ||L-Lbase||  flips  score   status")
    for window in result.windows:
        status = "ANOMALY" if window.anomalous else "normal"
        print(
            f"{window.window_number:>6}  {window.phase:<10}  {window.label:>5}  "
            f"{window.fiedler_eigenvalue:>9.3f}  {window.eigengap:>10.3f}  "
            f"{window.laplacian_change_norm:>11.2f}  {window.fiedler_sign_flips:>5}  "
            f"{window.anomaly_score:>6.2f}  {status}"
        )
    evaluation = result.evaluation()
    print(
        f"Evaluation: recall={evaluation['recall']:.3f}, precision={evaluation['precision']:.3f}, "
        f"false-positive-rate={evaluation['false_positive_rate']:.3f}"
    )
    print(f"Reports: {metrics_path}")
    print(f"Detector results: {detector_path}")
    print(f"Detector-marked windows localized: {len(detector_marked_windows)}")
    print(f"Community localization: {localization_path}")
    print(f"Node ranking: {ranking_path}")
    print(f"LLM findings: {llm_findings_path}")
    if llm_reports_path is not None:
        print(f"LLM incident reports: {llm_reports_path}")


    paths = create_visualizations(
        nodes,
        windows,
        "output",
        baseline_window=1,
        animation_fps=15,
    )
    print(f"Adjacency heatmap: {paths.adjacency_heatmap}")
    print(f"Baseline network: {paths.baseline_graph}")
    print(f"Network animation: {paths.graph_animation}")

    return 0
