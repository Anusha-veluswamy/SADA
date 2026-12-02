"""Run CUSUM and Page-Hinkley over the project's spectral feature report."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from spectral_ids.analysis import SPECTRAL_FEATURE_NAMES
from spectral_ids.detectors import detect_feature_windows


def run_detectors(
    input_path: str | Path = "output/spectral_metrics.csv",
    output_path: str | Path = "output/detector_results.csv",
    baseline_windows: int = 150,
    verbose: bool = False,
) -> Path:
    """Fit detectors on baseline rows, run every window, and write detector labels."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    rows = _read_rows(input_path)
    features = tuple(SPECTRAL_FEATURE_NAMES)
    _validate_schema(rows, features)

    if baseline_windows < 2:
        raise ValueError("baseline_windows must be at least 2")
    if baseline_windows >= len(rows):
        raise ValueError("baseline_windows must be smaller than the number of CSV rows")
    detector_rows = []
    detector_results = detect_feature_windows(rows, features, baseline_windows)
    for detector_result, row in zip(detector_results, rows):
        window_number = detector_result.window_number
        attack_type = _normalized_attack_type(row["attack_type"])
        detector_row = {
            "window": window_number,
            "phase": _phase_for_window(window_number),
            "true": int(attack_type != "normal"),
            "type": attack_type,
            "CUSUM": detector_result.cusum,
            "PH": detector_result.page_hinkley,
            "Structural": False,
            "structural_score": 0.0,
            "CUSUM_crossing": detector_result.cusum_crossing,
            "PH_crossing": detector_result.page_hinkley_crossing,
        }
        detector_rows.append(detector_row)

        if verbose and (detector_row["CUSUM"] or detector_row["PH"]):
            print(
                f"Window {detector_row['window']} | phase={detector_row['phase']} | "
                f"true={detector_row['true']} | type={detector_row['type']} | "
                f"CUSUM={detector_row['CUSUM']} PH={detector_row['PH']} | "
                f"CUSUM_crossing={detector_row['CUSUM_crossing']} "
                f"PH_crossing={detector_row['PH_crossing']}"
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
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
        writer.writeheader()
        writer.writerows(detector_rows)

    print(f"Detectors trained on {baseline_windows} baseline windows.")
    print(f"Wrote {len(detector_rows)} detector rows to {output_path}.")
    return output_path


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"spectral feature report not found: {path}")
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"spectral feature report is empty: {path}")
    return rows


def _validate_schema(rows: list[dict[str, str]], features: tuple[str, ...]) -> None:
    expected = [*features, "attack_type"]
    if list(rows[0]) != expected:
        raise ValueError(
            "spectral feature report must contain exactly these columns in order: "
            + ", ".join(expected)
        )

    for row_number, row in enumerate(rows, start=2):
        try:
            for feature in features:
                float(row[feature])
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid numeric value on CSV row {row_number}") from error


def _phase_for_window(window_number: int) -> str:
    if 1 <= window_number <= 150:
        return "baseline"
    if 151 <= window_number <= 250:
        return "pre_attack"
    if 251 <= window_number <= 350:
        return "attack"
    if 351 <= window_number <= 500:
        return "recovery"
    return "unknown"


def _normalized_attack_type(attack_type: str) -> str:
    normalized = attack_type.strip().casefold().replace("-", " ").replace("_", " ")
    mapping = {
        "": "normal",
        "normal": "normal",
        "ddos": "ddos",
        "botnet c2": "botnet",
        "botnet": "botnet",
        "mitm": "mitm",
        "port scan": "port_scan",
        "portscan": "port_scan",
    }
    return mapping.get(normalized, normalized.replace(" ", "_"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="output/spectral_metrics.csv")
    parser.add_argument("--output", default="output/detector_results.csv")
    parser.add_argument("--baseline-windows", type=int, default=150)
    parser.add_argument("--verbose", action="store_true", help="print every alarmed window")
    args = parser.parse_args(argv)
    run_detectors(args.input, args.output, args.baseline_windows, args.verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
