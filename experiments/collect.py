"""Simulate one or more independent runs and cache everything the revision analyses need.

Usage: python experiments/collect.py --seeds 1-10 --out results/runs
Each run is an independent 500-window simulation with its own random seed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spectral_ids.analysis import DETECTION_FEATURE_NAMES, SPECTRAL_FEATURE_NAMES, SpectralAnalyzer  # noqa: E402
from spectral_ids.detectors import detect_feature_windows  # noqa: E402
from spectral_ids.graph import NetworkGraph  # noqa: E402
from spectral_ids.localization import (  # noqa: E402
    TrafficBaselineModel,
    find_structural_anomaly_windows,
    localize_window,
)
from spectral_ids.ranking import rank_community  # noqa: E402
from spectral_ids.simulation import make_nodes, simulate_windows  # noqa: E402

sys.path.insert(0, str(ROOT / "experiments"))
from lad import lad_scores  # noqa: E402

BASELINE = 150
NON_SPECTRAL_NAMES = ("total_volume", "max_degree_change", "adjacency_change_norm")
KEY_NODE = {"DDoS": "web-001", "Botnet C2": "internal-001", "MITM": "router-020", "Port Scan": "client-080"}


def parse_seeds(text: str) -> list[int]:
    seeds: list[int] = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            seeds.extend(range(int(a), int(b) + 1))
        else:
            seeds.append(int(part))
    return seeds


def injected_nodes(window) -> set[str]:
    nodes = set()
    for c in window.communications:
        if c.traffic_type != "Normal":
            nodes.update((c.source, c.destination))
    return nodes


def evaluate_localization(window, loc, rank) -> dict:
    truth = injected_nodes(window)
    flagged = set(loc.flagged_community)
    hit = len(flagged & truth)
    attack = window.attacks[0]
    key = KEY_NODE[attack]
    return {
        "window": window.index + 1,
        "attack": attack,
        "flagged_size": len(flagged),
        "injected_size": len(truth),
        "precision": hit / len(flagged) if flagged else 0.0,
        "recall": hit / len(truth) if truth else 0.0,
        "key_in_community": key in flagged,
        "top_betweenness_is_key": rank.top_betweenness_node == key,
        "top_pagerank_is_key": rank.top_pagerank_node == key,
        "key_in_consensus": key in set(rank.multi_ranked_nodes),
        "max_core": rank.max_core_level,
        "modularity": loc.modularity,
    }


def run_one(args: tuple[int, str]) -> str:
    seed, out_dir = args
    t0 = time.perf_counter()
    nodes = make_nodes()
    windows = simulate_windows(window_seconds=60, seed=seed)
    t_sim = time.perf_counter()
    result = SpectralAnalyzer(nodes, baseline_windows=BASELINE, anomaly_threshold=3).analyze(windows)
    t_spec = time.perf_counter()

    features = result.feature_matrix()
    labels = np.array([w.label for w in result.windows])
    attack = np.array([w.attacks[0] if w.attacks else "Normal" for w in result.windows])

    adj = np.stack([NetworkGraph(nodes, w.communications).adjacency for w in windows])
    base_adj = adj[:BASELINE].mean(axis=0)
    base_deg = base_adj.sum(axis=1)
    deg = adj.sum(axis=2)
    non_spectral = np.column_stack([
        adj.sum(axis=(1, 2)) / 2.0,
        np.abs(deg - base_deg).max(axis=1),
        np.linalg.norm((adj - base_adj).reshape(len(windows), -1), axis=1),
    ])

    t_lad0 = time.perf_counter()
    lad = lad_scores(adj)
    t_lad = time.perf_counter() - t_lad0

    detectors = detect_feature_windows(
        tuple(w.spectral_features() for w in result.windows), DETECTION_FEATURE_NAMES, BASELINE
    )
    t_det = time.perf_counter()
    structural = find_structural_anomaly_windows(windows, nodes, BASELINE)
    t_struct = time.perf_counter()

    cusum = np.array([d.cusum for d in detectors])
    ph = np.array([d.page_hinkley for d in detectors])
    struct_flag = np.array([i + 1 in structural for i in range(len(windows))])
    struct_score = np.array([structural.get(i + 1, 0.0) for i in range(len(windows))])
    # Continuous structural score for every post-baseline window (also below threshold).
    traffic_baseline = TrafficBaselineModel.fit(windows, nodes, BASELINE)
    struct_score_all = np.zeros(len(windows))
    for w in windows[BASELINE:]:
        scores = traffic_baseline.node_scores(w)
        struct_score_all[w.index] = max(scores.values(), default=0.0)

    _, base_vecs = np.linalg.eigh(result.baseline_laplacian)
    v2_base = base_vecs[:, 1]
    loc_rows = {"residual": [], "spectral": []}
    t_loc = time.perf_counter()
    for w in windows:
        if not w.attacks:
            continue
        for name, tb in (("residual", traffic_baseline), ("spectral", None)):
            loc = localize_window(w, v2_base, nodes, traffic_baseline=tb)
            rank = rank_community(w, loc.flagged_community, edge_scores=loc.edge_scores or None)
            loc_rows[name].append(evaluate_localization(w, loc, rank))
    t_end = time.perf_counter()

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / f"seed_{seed:03d}.npz",
        spectral=features, non_spectral=non_spectral, labels=labels, attack=attack,
        cusum=cusum, ph=ph, structural=struct_flag, structural_score=struct_score,
        structural_score_all=struct_score_all, lad=lad,
    )
    timing = {
        "simulate_s": t_sim - t0, "spectral_features_s": t_spec - t_sim,
        "cusum_ph_s": t_det - t_spec - t_lad, "lad_s": t_lad, "structural_s": t_struct - t_det,
        "localize_rank_per_window_s": (t_end - t_loc) / max(1, 2 * len(loc_rows["residual"])),
    }
    (out / f"seed_{seed:03d}.json").write_text(json.dumps({"seed": seed, "localization": loc_rows, "timing": timing}))
    return f"seed {seed}: {t_end - t0:.1f}s"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="1-10")
    parser.add_argument("--out", default="results/runs")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    seeds = parse_seeds(args.seeds)
    with Pool(args.jobs) as pool:
        for line in pool.imap_unordered(run_one, [(s, args.out) for s in seeds]):
            print(line, flush=True)


if __name__ == "__main__":
    main()
