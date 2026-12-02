"""Baseline-Laplacian spectral feature extraction and anomaly scoring."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterable

import numpy as np

from .graph import NetworkGraph, TimeWindow


SPECTRAL_FEATURE_NAMES = (
    "fiedler_eigenvalue",
    "eigengap",
    "fiedler_drift",
    "laplacian_change_norm",
    "fiedler_sign_flips",
    "zero_eigenvalue_multiplicity",
)

# Features monitored by the spectral detection channel. Selected on training runs 1-10:
# the other four features added no recall and all of the channel's false alarms.
DETECTION_FEATURE_NAMES = (
    "laplacian_change_norm",
    "zero_eigenvalue_multiplicity",
)


@dataclass(frozen=True)
class WindowMetrics:
    """The five spectral features plus window metadata and anomaly decision."""

    window_index: int
    window_number: int
    start: float
    end: float
    phase: str
    label: int
    attacks: tuple[str, ...]
    communication_count: int
    edge_count: int
    active_nodes: int
    fiedler_eigenvalue: float
    eigengap: float
    fiedler_drift: float
    laplacian_change_norm: float
    fiedler_sign_flips: int
    zero_eigenvalue_multiplicity: int
    anomaly_score: float
    anomalous: bool

    def spectral_features(self) -> dict[str, float | int]:
        """Return exactly the five columns in the spectral feature table."""
        return {name: getattr(self, name) for name in SPECTRAL_FEATURE_NAMES}

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class AnalysisResult:
    windows: tuple[WindowMetrics, ...]
    baseline_windows: int
    anomaly_threshold: float
    baseline_laplacian: np.ndarray = field(repr=False)

    def feature_matrix(self) -> np.ndarray:
        """Return the requested windows × 5 spectral feature table."""
        return np.array(
            [[getattr(window, name) for name in SPECTRAL_FEATURE_NAMES] for window in self.windows],
            dtype=float,
        )

    def evaluation(self) -> dict[str, float | int]:
        """Return ground-truth confusion counts and common detection rates."""
        true_positive = sum(window.label == 1 and window.anomalous for window in self.windows)
        false_positive = sum(window.label == 0 and window.anomalous for window in self.windows)
        true_negative = sum(window.label == 0 and not window.anomalous for window in self.windows)
        false_negative = sum(window.label == 1 and not window.anomalous for window in self.windows)
        return {
            "true_positive": true_positive,
            "false_positive": false_positive,
            "true_negative": true_negative,
            "false_negative": false_negative,
            "recall": true_positive / max(1, true_positive + false_negative),
            "precision": true_positive / max(1, true_positive + false_positive),
            "false_positive_rate": false_positive / max(1, false_positive + true_negative),
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "baseline_windows": self.baseline_windows,
            "anomaly_threshold": self.anomaly_threshold,
            "spectral_feature_columns": SPECTRAL_FEATURE_NAMES,
            "baseline_laplacian_shape": list(self.baseline_laplacian.shape),
            "evaluation": self.evaluation(),
            "windows": [window.to_dict() for window in self.windows],
        }


class SpectralAnalyzer:
    """Compare every window Laplacian with an averaged normal baseline Laplacian."""

    def __init__(
        self,
        nodes: Iterable[str],
        baseline_windows: int = 150,
        anomaly_threshold: float = 3.0,
    ):
        self.nodes = tuple(nodes)
        self.baseline_windows = baseline_windows
        self.anomaly_threshold = anomaly_threshold
        if baseline_windows < 2:
            raise ValueError("at least two baseline windows are required")
        if not self.nodes:
            raise ValueError("at least one node is required")

    def analyze(self, windows: Iterable[TimeWindow]) -> AnalysisResult:
        windows = tuple(windows)
        if len(windows) < self.baseline_windows:
            raise ValueError("not enough windows for the requested baseline")

        graphs = [NetworkGraph(self.nodes, window.communications) for window in windows]
        laplacians = np.stack([graph.laplacian() for graph in graphs])
        baseline_laplacian = laplacians[: self.baseline_windows].mean(axis=0)
        _, baseline_fiedler = _fiedler_pair(baseline_laplacian)

        raw_features = []
        for laplacian in laplacians:
            eigenvalues, eigenvectors = np.linalg.eigh(laplacian)
            scale = max(float(np.abs(eigenvalues).max()), 1.0)
            inactive = int(np.count_nonzero(np.abs(np.diag(laplacian)) <= 0.0))
            zero_multiplicity = int(np.count_nonzero(np.abs(eigenvalues) <= ZERO_EIGEN_TOL * scale)) - inactive
            eigenvalues[np.abs(eigenvalues) < 1e-9] = 0.0
            fiedler_index = 1 if len(eigenvalues) > 1 else 0
            fiedler_vector = _align_to(baseline_fiedler, eigenvectors[:, fiedler_index])
            sign_flips = _sign_flips(baseline_fiedler, fiedler_vector)
            next_index = min(fiedler_index + 1, len(eigenvalues) - 1)
            raw_features.append(
                (
                    float(eigenvalues[fiedler_index]),
                    float(eigenvalues[next_index] - eigenvalues[fiedler_index]),
                    _fiedler_drift(baseline_fiedler, fiedler_vector),
                    float(np.linalg.norm(laplacian - baseline_laplacian, ord="fro")),
                    sign_flips,
                    zero_multiplicity,
                )
            )

        feature_matrix = np.array(raw_features, dtype=float)
        baseline_features = feature_matrix[: self.baseline_windows]
        means = baseline_features.mean(axis=0)
        deviations = baseline_features.std(axis=0)
        deviations[deviations < 1e-9] = 1.0
        scores = np.max(np.abs((feature_matrix - means) / deviations), axis=1)

        metrics = []
        for index, (window, graph, features) in enumerate(zip(windows, graphs, raw_features)):
            metrics.append(
                WindowMetrics(
                    window_index=window.index,
                    window_number=window.index + 1,
                    start=window.start,
                    end=window.end,
                    phase=window.phase,
                    label=window.label,
                    attacks=window.attacks,
                    communication_count=len(window.communications),
                    edge_count=graph.edge_count,
                    active_nodes=int(np.count_nonzero(graph.degrees)),
                    fiedler_eigenvalue=round(features[0], 6),
                    eigengap=round(features[1], 6),
                    fiedler_drift=round(features[2], 6),
                    laplacian_change_norm=round(features[3], 6),
                    fiedler_sign_flips=features[4],
                    zero_eigenvalue_multiplicity=features[5],
                    anomaly_score=round(float(scores[index]), 4),
                    anomalous=index >= self.baseline_windows and scores[index] >= self.anomaly_threshold,
                )
            )
        return AnalysisResult(tuple(metrics), self.baseline_windows, self.anomaly_threshold, baseline_laplacian)


def _fiedler_pair(laplacian: np.ndarray) -> tuple[float, np.ndarray]:
    """Return the second-smallest eigenvalue and its eigenvector."""
    eigenvalues, eigenvectors = np.linalg.eigh(laplacian)
    index = 1 if len(eigenvalues) > 1 else 0
    return float(eigenvalues[index]), eigenvectors[:, index]


def _orientation_invariant_sign_flips(
    baseline_signs: np.ndarray,
    current_signs: np.ndarray,
) -> int:
    """Count sign disagreements after allowing one arbitrary global sign flip."""
    if baseline_signs.shape != current_signs.shape:
        raise ValueError("baseline_signs and current_signs must have the same shape")
    raw_flips = int(np.count_nonzero(current_signs != baseline_signs))
    return min(raw_flips, baseline_signs.size - raw_flips)


SIGN_TOLERANCE = 1e-6
# Relative tolerance for counting zero Laplacian eigenvalues. The count over active
# (non-isolated) nodes equals the number of connected components among them.
ZERO_EIGEN_TOL = 1e-10


def _align_to(reference: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Resolve the eigenvector's arbitrary global sign against a reference (Eq. 20)."""
    return -vector if float(np.dot(reference, vector)) < 0 else vector


def _fiedler_drift(reference: np.ndarray, vector: np.ndarray) -> float:
    """1 - |<v2_base, v2(t)>| for unit vectors: 0 when the bisection direction is unchanged."""
    cosine = abs(float(np.dot(reference, vector))) / max(
        float(np.linalg.norm(reference) * np.linalg.norm(vector)), np.finfo(float).eps
    )
    return 1.0 - min(cosine, 1.0)


def _sign_flips(reference: np.ndarray, aligned: np.ndarray, tol: float = SIGN_TOLERANCE) -> int:
    """Count nodes whose Fiedler sign differs from baseline; near-zero entries are excluded (Eq. 36)."""
    usable = (np.abs(reference) > tol) & (np.abs(aligned) > tol)
    return int(np.count_nonzero(np.sign(reference[usable]) != np.sign(aligned[usable])))
