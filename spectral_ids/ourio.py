"""CSV input and report output helpers."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .analysis import AnalysisResult, SPECTRAL_FEATURE_NAMES
from .detectors import DetectorWindowResult
from .graph import Communication
from .localization import LocalizationResult
from .ranking import RankingResult


def read_communications(path: str | Path) -> tuple[Communication, ...]:
    """Read timestamp, source, destination, and optional weight columns from CSV."""
    with Path(path).open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required = {"timestamp", "source", "destination"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("CSV must contain timestamp, source, and destination columns")
        return tuple(
            Communication(
                float(row["timestamp"]),
                row["source"],
                row["destination"],
                float(row.get("weight") or 1.0),
            )
            for row in reader
        )


def write_reports(result: AnalysisResult, output_dir: str | Path) -> Path:
    """Write exactly five spectral features and one attack-type label column."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "spectral_metrics.csv"

    fieldnames = [*SPECTRAL_FEATURE_NAMES, "attack_type"]
    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for window in result.windows:
            writer.writerow(
                {
                    **window.spectral_features(),
                    "attack_type": ";".join(window.attacks) if window.attacks else "Normal",
                }
            )

    return metrics_path


def write_localization_report(
    results: tuple[LocalizationResult, ...],
    output_dir: str | Path,
) -> Path:
    """Write per-window community localization results."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "community_localization.csv"

    fieldnames = [
        "window",
        "changed_node_count",
        "flagged_community_id",
        "flagged_community_size",
        "flagged_concentration",
        "modularity",
        "changed_nodes",
        "flagged_community",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "window": result.window,
                    "changed_node_count": len(result.changed_nodes),
                    "flagged_community_id": (
                        "" if result.flagged_community_id is None else result.flagged_community_id
                    ),
                    "flagged_community_size": len(result.flagged_community),
                    "flagged_concentration": round(result.flagged_concentration, 6),
                    "modularity": round(result.modularity, 6),
                    "changed_nodes": ";".join(result.changed_nodes),
                    "flagged_community": ";".join(result.flagged_community),
                }
            )

    return path


def write_detector_report(
    results: tuple[DetectorWindowResult, ...],
    analysis_result: AnalysisResult,
    output_dir: str | Path,
) -> Path:
    """Write CUSUM/Page-Hinkley detector markings for every analyzed window."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "detector_results.csv"
    windows_by_number = {
        window.window_number: window
        for window in analysis_result.windows
    }

    fieldnames = [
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
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            window = windows_by_number[result.window_number]
            attack_type = ";".join(window.attacks) if window.attacks else "Normal"
            writer.writerow(
                {
                    "window": result.window_number,
                    "phase": window.phase,
                    "true": window.label,
                    "type": attack_type,
                    "CUSUM": result.cusum,
                    "PH": result.page_hinkley,
                    "Structural": result.structural,
                    "structural_score": round(result.structural_score, 4),
                    "CUSUM_crossing": result.cusum_crossing,
                    "PH_crossing": result.page_hinkley_crossing,
                }
            )

    return path


def write_ranking_report(
    results: tuple[RankingResult, ...],
    output_dir: str | Path,
) -> Path:
    """Write Stage 6b node-ranking results for localized communities."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "node_ranking.csv"

    fieldnames = [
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
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "window": result.window,
                    "community_size": result.community_size,
                    "max_core_level": result.max_core_level,
                    "top_kcore_nodes": ";".join(result.top_kcore_nodes),
                    "top_betweenness_node": result.top_betweenness_node or "",
                    "top_betweenness_score": round(result.top_betweenness_score, 6),
                    "top_pagerank_node": result.top_pagerank_node or "",
                    "top_pagerank_score": round(result.top_pagerank_score, 6),
                    "multi_ranked_nodes": ";".join(result.multi_ranked_nodes),
                    "core_numbers": _format_score_map(result.core_numbers),
                    "betweenness": _format_score_map(result.betweenness),
                    "pagerank": _format_score_map(result.pagerank),
                }
            )

    return path


def write_llm_findings(
    findings: tuple[dict[str, object], ...],
    output_dir: str | Path,
) -> Path:
    """Write the deterministic Stage 7 findings sent to the LLM."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "llm_findings.json"
    with path.open("w", encoding="utf-8") as file:
        json.dump(list(findings), file, indent=2)
        file.write("\n")
    return path


def write_llm_reports(
    reports: tuple[tuple[int, str], ...],
    output_dir: str | Path,
) -> Path:
    """Write generated Stage 7 incident reports."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "llm_incident_reports.md"
    with path.open("w", encoding="utf-8") as file:
        for window, report in reports:
            file.write(f"## Window {window}\n\n")
            file.write(report.strip())
            file.write("\n\n")
    return path


def _format_score_map(scores: dict[str, float | int]) -> str:
    return ";".join(
        f"{node}:{round(float(score), 6)}"
        for node, score in sorted(scores.items())
    )
