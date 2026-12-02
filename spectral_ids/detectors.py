"""Sequential change-point detectors for spectral feature streams."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

ACTION_Z_THRESHOLD = 4.0


@dataclass(frozen=True)
class DetectorWindowResult:
    """Per-window CUSUM and Page-Hinkley detector state."""

    window_number: int
    cusum: bool
    page_hinkley: bool
    cusum_crossing: bool
    page_hinkley_crossing: bool
    cusum_features: tuple[str, ...] = ()
    page_hinkley_features: tuple[str, ...] = ()
    cusum_crossing_features: tuple[str, ...] = ()
    page_hinkley_crossing_features: tuple[str, ...] = ()
    structural: bool = False
    structural_score: float = 0.0

    @property
    def marked(self) -> bool:
        """Return True when either detector marks this window."""
        return self.cusum or self.page_hinkley or self.structural


class CUSUM:
    """Two-sided cumulative sum detector with an incident latch."""

    def __init__(
        self,
        threshold: float = 5.0,
        drift: float = 0.5,
        clear_z: float = 1.0,
        clear_windows: int = 3,
    ):
        if threshold <= 0:
            raise ValueError("threshold must be positive")
        if drift < 0:
            raise ValueError("drift cannot be negative")
        if clear_z < 0:
            raise ValueError("clear_z cannot be negative")
        if clear_windows < 1:
            raise ValueError("clear_windows must be at least 1")
        self.threshold = float(threshold)
        self.drift = float(drift)
        self.clear_z = float(clear_z)
        self.clear_windows = int(clear_windows)
        self.mean: float | None = None
        self.std: float | None = None
        self.reset()

    def reset(self) -> None:
        """Clear accumulated evidence and incident state while retaining the baseline."""
        self._reset_evidence()
        self.incident_active = False
        self.recovery_streak = 0
        self.last_crossing = False

    def _reset_evidence(self) -> None:
        """Clear accumulated evidence without changing the fitted baseline."""
        self.s_pos = 0.0
        self.s_neg = 0.0

    def fit(self, baseline_values: Iterable[float]) -> "CUSUM":
        """Learn the normal mean and standard deviation from baseline values."""
        values = _validated_baseline(baseline_values)
        self.mean = float(np.mean(values))
        self.std = max(float(np.std(values)), np.finfo(float).eps)
        self.reset()
        return self

    def update(self, value: float) -> tuple[bool, float, float]:
        """Consume one value and return incident state and both cumulative sums."""
        z_score = self._standardize(value)
        self.s_pos = max(0.0, self.s_pos + z_score - self.drift)
        self.s_neg = max(0.0, self.s_neg - z_score - self.drift)
        crossing = self.s_pos > self.threshold or self.s_neg > self.threshold
        incident = self._update_incident_state(z_score, crossing)
        return incident, self.s_pos, self.s_neg

    def _update_incident_state(self, z_score: float, crossing: bool) -> bool:
        if not self.incident_active:
            self.last_crossing = crossing
            if crossing:
                self.incident_active = True
                self.recovery_streak = 0
                return True
            return False

        self.last_crossing = False
        if abs(z_score) <= self.clear_z:
            self.recovery_streak += 1
        else:
            self.recovery_streak = 0

        if self.recovery_streak >= self.clear_windows:
            self._reset_evidence()
            self.incident_active = False
            self.recovery_streak = 0
            return False

        return True

    def _standardize(self, value: float) -> float:
        if self.mean is None or self.std is None:
            raise RuntimeError("fit must be called before update")
        numeric_value = _validated_value(value)
        return (numeric_value - self.mean) / self.std


class PageHinkley:
    """Page-Hinkley detector with an incident latch."""

    def __init__(
        self,
        threshold: float = 10.0,
        delta: float = 0.005,
        clear_z: float = 1.0,
        clear_windows: int = 3,
    ):
        if threshold <= 0:
            raise ValueError("threshold must be positive")
        if delta < 0:
            raise ValueError("delta cannot be negative")
        if clear_z < 0:
            raise ValueError("clear_z cannot be negative")
        if clear_windows < 1:
            raise ValueError("clear_windows must be at least 1")
        self.threshold = float(threshold)
        self.delta = float(delta)
        self.clear_z = float(clear_z)
        self.clear_windows = int(clear_windows)
        self.mean: float | None = None
        self.std: float | None = None
        self.reset()

    def reset(self) -> None:
        """Clear accumulated evidence and incident state while retaining the baseline."""
        self._reset_evidence()
        self.incident_active = False
        self.recovery_streak = 0
        self.last_crossing = False

    def _reset_evidence(self) -> None:
        """Clear accumulated evidence without changing the fitted baseline."""
        self.cumsum = 0.0
        self.min_cumsum = 0.0

    def fit(self, baseline_values: Iterable[float]) -> "PageHinkley":
        """Learn the normal mean and standard deviation from baseline values."""
        values = _validated_baseline(baseline_values)
        self.mean = float(np.mean(values))
        self.std = max(float(np.std(values)), np.finfo(float).eps)
        self.reset()
        return self

    def update(self, value: float) -> tuple[bool, float]:
        """Consume one value and return incident state and Page-Hinkley statistic."""
        z_score = self._standardize(value)
        self.cumsum += z_score - self.delta
        self.min_cumsum = min(self.min_cumsum, self.cumsum)
        statistic = self.cumsum - self.min_cumsum
        crossing = statistic > self.threshold
        incident = self._update_incident_state(z_score, crossing)
        return incident, statistic

    def _update_incident_state(self, z_score: float, crossing: bool) -> bool:
        if not self.incident_active:
            self.last_crossing = crossing
            if crossing:
                self.incident_active = True
                self.recovery_streak = 0
                return True
            return False

        self.last_crossing = False
        if abs(z_score) <= self.clear_z:
            self.recovery_streak += 1
        else:
            self.recovery_streak = 0

        if self.recovery_streak >= self.clear_windows:
            self._reset_evidence()
            self.incident_active = False
            self.recovery_streak = 0
            return False

        return True

    def _standardize(self, value: float) -> float:
        if self.mean is None or self.std is None:
            raise RuntimeError("fit must be called before update")
        numeric_value = _validated_value(value)
        return (numeric_value - self.mean) / self.std


def detect_feature_windows(
    rows: Sequence[Mapping[str, object]],
    features: Sequence[str],
    baseline_windows: int,
    action_z_threshold: float = ACTION_Z_THRESHOLD,
    adapt_rate: float = 0.0,
) -> tuple[DetectorWindowResult, ...]:
    """Run CUSUM and Page-Hinkley over feature rows and return marked windows.

    With ``adapt_rate`` > 0 the per-feature baseline mean and variance are updated by an
    exponentially weighted moving average after every window in which that feature raised
    no incident, so slow benign drift is absorbed while an active incident freezes the baseline.
    """
    if not 0.0 <= adapt_rate < 1.0:
        raise ValueError("adapt_rate must be in [0, 1)")
    if baseline_windows < 2:
        raise ValueError("baseline_windows must be at least 2")
    if baseline_windows >= len(rows):
        raise ValueError("baseline_windows must be smaller than the number of rows")
    if action_z_threshold < 0:
        raise ValueError("action_z_threshold cannot be negative")

    baseline_rows = rows[:baseline_windows]
    baseline_stats = {
        feature: _baseline_stats(baseline_rows, feature)
        for feature in features
    }
    cusum_detectors = {
        feature: CUSUM().fit(_numeric_row_values(baseline_rows, feature))
        for feature in features
    }
    ph_detectors = {
        feature: PageHinkley().fit(_numeric_row_values(baseline_rows, feature))
        for feature in features
    }

    detector_rows = []
    for index, row in enumerate(rows):
        cusum_triggered = []
        ph_triggered = []
        cusum_crossed = []
        ph_crossed = []

        if index >= baseline_windows:
            for feature in features:
                value = _row_float(row, feature)
                cusum_incident, _, _ = cusum_detectors[feature].update(value)
                ph_incident, _ = ph_detectors[feature].update(value)
                actionable = _z_score(value, *baseline_stats[feature]) >= action_z_threshold
                if cusum_detectors[feature].last_crossing and actionable:
                    cusum_crossed.append(feature)
                if ph_detectors[feature].last_crossing and actionable:
                    ph_crossed.append(feature)
                if cusum_incident and actionable:
                    cusum_triggered.append(feature)
                if ph_incident and actionable:
                    ph_triggered.append(feature)
                if adapt_rate > 0 and not (cusum_incident or ph_incident):
                    mean, std = baseline_stats[feature]
                    new_mean = (1 - adapt_rate) * mean + adapt_rate * value
                    new_var = (1 - adapt_rate) * std**2 + adapt_rate * (value - mean) ** 2
                    new_std = max(float(np.sqrt(new_var)), np.finfo(float).eps)
                    baseline_stats[feature] = (new_mean, new_std)
                    for detector in (cusum_detectors[feature], ph_detectors[feature]):
                        detector.mean, detector.std = new_mean, new_std

        detector_rows.append(
            DetectorWindowResult(
                window_number=index + 1,
                cusum=bool(cusum_triggered),
                page_hinkley=bool(ph_triggered),
                cusum_crossing=bool(cusum_crossed),
                page_hinkley_crossing=bool(ph_crossed),
                cusum_features=tuple(cusum_triggered),
                page_hinkley_features=tuple(ph_triggered),
                cusum_crossing_features=tuple(cusum_crossed),
                page_hinkley_crossing_features=tuple(ph_crossed),
            )
        )

    return tuple(detector_rows)


def _validated_baseline(values: Iterable[float]) -> np.ndarray:
    array = np.asarray(tuple(values), dtype=float)
    if array.ndim != 1 or array.size < 2:
        raise ValueError("baseline must contain at least two values")
    if not np.all(np.isfinite(array)):
        raise ValueError("baseline values must be finite")
    return array


def _validated_value(value: float) -> float:
    numeric_value = float(value)
    if not np.isfinite(numeric_value):
        raise ValueError("detector values must be finite")
    return numeric_value


def _numeric_row_values(rows: Sequence[Mapping[str, object]], feature: str) -> tuple[float, ...]:
    return tuple(_row_float(row, feature) for row in rows)


def _baseline_stats(rows: Sequence[Mapping[str, object]], feature: str) -> tuple[float, float]:
    values = _validated_baseline(_numeric_row_values(rows, feature))
    return float(np.mean(values)), max(float(np.std(values)), np.finfo(float).eps)


def _z_score(value: float, mean: float, std: float) -> float:
    return abs((_validated_value(value) - mean) / std)


def _row_float(row: Mapping[str, object], feature: str) -> float:
    try:
        return _validated_value(row[feature])
    except KeyError as error:
        raise ValueError(f"missing feature column: {feature}") from error
