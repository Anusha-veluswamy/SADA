"""Additional revision experiments.

  isolated  : one attack type per run (25 windows at 251-275, normal elsewhere) to measure
              per-attack onset delay and alarm clearance without back-to-back blocks (R6.2).
  drift     : normal traffic volume ramps linearly by +/-20% over the monitored windows (R4.9).
  scale     : per-window compute time and memory for N = 200 ... 2000 nodes (R4.9, R6 minor).

Usage: python experiments/extras.py {isolated,drift,scale} --seeds 11-20 --out results/extras
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import spectral_ids.simulation as sim  # noqa: E402
from spectral_ids.analysis import DETECTION_FEATURE_NAMES, SPECTRAL_FEATURE_NAMES, SpectralAnalyzer  # noqa: E402
from spectral_ids.detectors import detect_feature_windows  # noqa: E402
from spectral_ids.graph import Communication, TimeWindow  # noqa: E402
from spectral_ids.localization import find_structural_anomaly_windows  # noqa: E402
from collect import parse_seeds  # noqa: E402

BASELINE = 150
ATTACKS = ("DDoS", "Botnet C2", "MITM", "Port Scan")


def channels(windows, nodes, adapt_rates=(0.0,)):
    res = SpectralAnalyzer(nodes, baseline_windows=BASELINE, anomaly_threshold=3).analyze(windows)
    st = find_structural_anomaly_windows(windows, nodes, BASELINE)
    struct = np.array([i + 1 in st for i in range(len(windows))])
    out = {"structural": struct}
    for a in adapt_rates:
        det = detect_feature_windows(tuple(w.spectral_features() for w in res.windows), DETECTION_FEATURE_NAMES,
                                     BASELINE, adapt_rate=a)
        spec = np.array([d.cusum or d.page_hinkley for d in det])
        tag = "" if a == 0 else f" (adaptive a={a})"
        out["spectral" + tag] = spec
        out["sada" + tag] = spec | struct
    return out


def simulate_isolated(seed: int, attack: str):
    original = sim.ATTACK_SCHEDULE
    sim.ATTACK_SCHEDULE = ((251, 275, attack),)
    try:
        windows = sim.simulate_windows(window_seconds=60, seed=seed)
    finally:
        sim.ATTACK_SCHEDULE = original
    return [replace(w, label=int(bool(w.attacks)), phase="Attack" if w.attacks else "Normal") for w in windows]


def isolated(seeds, out: Path):
    nodes = sim.make_nodes()
    rows = []
    for attack in ATTACKS:
        for s in seeds:
            windows = simulate_isolated(s, attack)
            labels = np.array([w.label for w in windows])
            post = np.arange(len(windows)) >= BASELINE
            for name, f in channels(windows, nodes).items():
                idx = np.where(labels == 1)[0]
                hits = idx[f[idx]]
                after = f[275:]  # windows after the attack ends (1-based 276+)
                clear = int(np.argmax(~after)) if (~after).any() else len(after)
                rows.append({"attack": attack, "seed": s, "channel": name,
                             "detected": bool(len(hits)), "recall": f[idx].mean(),
                             "onset_delay": (hits[0] - 250) if len(hits) else np.nan,
                             "clear_after_windows": clear,
                             "false_alarms_outside": int((f & (labels == 0) & post).sum())})
    df = pd.DataFrame(rows)
    df.to_csv(out / "isolated_raw.csv", index=False)
    g = df.groupby(["channel", "attack"]).agg(
        runs=("seed", "size"), onset_detected=("detected", "mean"), recall=("recall", "mean"),
        onset_delay=("onset_delay", "mean"), onset_delay_max=("onset_delay", "max"),
        clear_after=("clear_after_windows", "mean"), false_alarms=("false_alarms_outside", "mean")).round(2)
    g.to_csv(out / "isolated_summary.csv")
    print(g.to_string())


def scale_weights(windows, start: int, end_factor: float):
    out = []
    for w in windows:
        if w.index < start:
            out.append(w)
            continue
        f = 1.0 + (end_factor - 1.0) * (w.index - start) / (len(windows) - 1 - start)
        comms = tuple(replace(c, weight=c.weight * f) if c.traffic_type == "Normal" else c for c in w.communications)
        out.append(replace(w, communications=comms))
    return out


def drift(seeds, out: Path):
    nodes = sim.make_nodes()
    rows = []
    for factor in (0.8, 1.0, 1.2):
        for s in seeds:
            windows = scale_weights(list(sim.simulate_windows(window_seconds=60, seed=s)), BASELINE, factor)
            labels = np.array([w.label for w in windows])
            post = np.arange(len(windows)) >= BASELINE
            for name, f in channels(windows, nodes, adapt_rates=(0.0, 0.02, 0.05)).items():
                rows.append({"end_factor": factor, "seed": s, "channel": name,
                             "recall": f[labels == 1].mean(),
                             "false_alarms": int((f & (labels == 0) & post).sum())})
    df = pd.DataFrame(rows)
    df.to_csv(out / "drift_raw.csv", index=False)
    g = df.groupby(["channel", "end_factor"]).agg(recall=("recall", "mean"), recall_sd=("recall", "std"),
                                                  false_alarms=("false_alarms", "mean"),
                                                  false_alarms_sd=("false_alarms", "std")).round(3)
    g.to_csv(out / "drift_summary.csv")
    print(g.to_string())


def random_window(n: int, rng, avg_degree: float = 15.0):
    m = int(n * avg_degree / 2)
    i = rng.integers(0, n, m)
    j = rng.integers(0, n, m)
    keep = i != j
    w = rng.integers(20, 600, keep.sum()).astype(float)
    a = np.zeros((n, n))
    np.add.at(a, (i[keep], j[keep]), w)
    a = a + a.T
    ring = np.arange(n)
    a[ring, (ring + 1) % n] += 50
    a[(ring + 1) % n, ring] += 50
    return a


def scale(out: Path, sizes=(200, 500, 1000, 2000), reps=5):
    rng = np.random.default_rng(0)
    rows = []
    for n in sizes:
        base = np.mean([random_window(n, rng) for _ in range(10)], axis=0)
        lbase = np.diag(base.sum(1)) - base
        mean, sd = base, np.maximum(base * 0.3, 1.0)
        t = {"build_laplacian": [], "full_eigh": [], "eigsh_3_smallest": [], "frobenius_dL": [], "structural_residual": []}
        for _ in range(reps):
            a = random_window(n, rng)
            t0 = time.perf_counter(); lap = np.diag(a.sum(1)) - a; t["build_laplacian"].append(time.perf_counter() - t0)
            t0 = time.perf_counter(); np.linalg.eigh(lap); t["full_eigh"].append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            spla.eigsh(sp.csr_matrix(lap), k=3, sigma=-1e-3, which="LM")
            t["eigsh_3_smallest"].append(time.perf_counter() - t0)
            t0 = time.perf_counter(); np.linalg.norm(lap - lbase); t["frobenius_dL"].append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            r = a - mean
            ((r >= 20) & (r >= 3 * sd)).sum(1)
            t["structural_residual"].append(time.perf_counter() - t0)
        tracemalloc.start()
        _ = [np.zeros((n, n)) for _ in range(3)]  # baseline mean, presence and std matrices
        mem = tracemalloc.get_traced_memory()[1] / 2**20
        tracemalloc.stop()
        rows.append({"N": n, **{k: round(1000 * float(np.median(v)), 2) for k, v in t.items()},
                     "baseline_state_MiB": round(mem, 1)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "scalability_ms_per_window.csv", index=False)
    print(df.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("experiment", choices=("isolated", "drift", "scale"))
    ap.add_argument("--seeds", default="11-20")
    ap.add_argument("--out", default="results/extras")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.experiment == "isolated":
        isolated(parse_seeds(a.seeds), out)
    elif a.experiment == "drift":
        drift(parse_seeds(a.seeds), out)
    else:
        scale(out)


if __name__ == "__main__":
    main()
