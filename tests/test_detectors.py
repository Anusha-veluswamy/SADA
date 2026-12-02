"""Focused tests for the step-1 and step-2 change detectors."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from run_detectors import run_detectors
from spectral_ids.analysis import SPECTRAL_FEATURE_NAMES
from spectral_ids.detectors import CUSUM, PageHinkley, detect_feature_windows


class DetectorTests(unittest.TestCase):
    def test_detectors_require_fit(self):
        with self.assertRaises(RuntimeError):
            CUSUM().update(1.0)
        with self.assertRaises(RuntimeError):
            PageHinkley().update(1.0)

    def test_cusum_detects_upward_and_downward_shifts(self):
        upward = CUSUM(threshold=2.0, drift=0.1).fit([0, 1, 0, 1])
        downward = CUSUM(threshold=2.0, drift=0.1).fit([0, 1, 0, 1])
        self.assertTrue(upward.update(5)[0])
        self.assertTrue(downward.update(-5)[0])

    def test_page_hinkley_detects_sustained_upward_shift(self):
        detector = PageHinkley(threshold=2.0).fit([0, 1, 0, 1])
        self.assertTrue(any(detector.update(2)[0] for _ in range(3)))

    def test_page_hinkley_latches_ongoing_incident_without_reset_delay(self):
        detector = PageHinkley(threshold=2.0, clear_windows=2).fit([0, 1, 0, 1])
        states = []
        crossings = []
        for _ in range(4):
            states.append(detector.update(2)[0])
            crossings.append(detector.last_crossing)

        first_detection = states.index(True)
        self.assertTrue(all(states[first_detection:]))
        self.assertEqual(crossings.count(True), 1)

    def test_detectors_clear_only_after_sustained_recovery(self):
        cusum = CUSUM(threshold=2.0, drift=0.1, clear_windows=2).fit([0, 1, 0, 1])
        page_hinkley = PageHinkley(threshold=2.0, clear_windows=2).fit([0, 1, 0, 1])

        self.assertTrue(cusum.update(5)[0])
        self.assertTrue(page_hinkley.update(2)[0])
        self.assertTrue(cusum.update(0.5)[0])
        self.assertTrue(page_hinkley.update(0.5)[0])
        self.assertFalse(cusum.update(0.5)[0])
        self.assertFalse(page_hinkley.update(0.5)[0])

    def test_run_detectors_writes_every_window_as_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            input_path = directory / "metrics.csv"
            output_path = directory / "results.csv"
            fieldnames = [*SPECTRAL_FEATURE_NAMES, "attack_type"]
            with input_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=fieldnames)
                writer.writeheader()
                for window in range(1, 5):
                    writer.writerow(
                        {
                            "attack_type": "Normal" if window <= 2 else "test",
                            **{
                                feature: window if window <= 2 else window * 10
                                for feature in SPECTRAL_FEATURE_NAMES
                            },
                        }
                    )

            run_detectors(input_path, output_path, baseline_windows=2)

            with output_path.open(newline="", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                results = list(reader)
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
            self.assertEqual(len(results), 4)
            self.assertEqual(results[0]["CUSUM"], "False")
            self.assertEqual(results[-1]["window"], "4")
            self.assertEqual(results[-1]["type"], "test")
            self.assertEqual(results[-1]["CUSUM"], "True")
            self.assertEqual(results[-1]["PH"], "True")
            self.assertEqual(results[2]["CUSUM_crossing"], "True")
            self.assertEqual(results[2]["PH_crossing"], "True")
            self.assertEqual(results[-1]["CUSUM_crossing"], "False")
            self.assertEqual(results[-1]["PH_crossing"], "False")

    def test_detect_feature_windows_marks_when_either_detector_incident_is_active(self):
        rows = [
            {"feature": 0.0},
            {"feature": 1.0},
            {"feature": 0.0},
            {"feature": 10.0},
            {"feature": 10.0},
        ]

        results = detect_feature_windows(rows, ("feature",), baseline_windows=3)

        self.assertFalse(any(result.marked for result in results[:3]))
        self.assertTrue(results[3].marked)
        self.assertTrue(results[3].cusum or results[3].page_hinkley)


if __name__ == "__main__":
    unittest.main()
