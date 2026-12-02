"""Run the SADA pipeline on UNSW-NB15 (raw CSV part with IPs and timestamps).

Usage: python experiments/unsw_nb15.py --csv UNSW-NB15_1.csv --out results/unsw
Nodes are IP addresses; an edge weight is the packet count (Spkts + Dpkts) exchanged by
two hosts in a 60-second window. A window is labeled attack if it contains any flow with
Label = 1. Part 1 begins with attack traffic, so the 150-window calibration period is
taken from the attack-free end of the capture and the remaining windows are monitored
in their original time order.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spectral_ids.analysis import DETECTION_FEATURE_NAMES, SPECTRAL_FEATURE_NAMES, SpectralAnalyzer  # noqa: E402
from spectral_ids.detectors import detect_feature_windows  # noqa: E402
from spectral_ids.graph import Communication, NetworkGraph, TimeWindow  # noqa: E402
from spectral_ids.localization import (  # noqa: E402
    TrafficBaselineModel,
    find_structural_anomaly_windows,
    localize_window,
)
from spectral_ids.ranking import rank_community  # noqa: E402

sys.path.insert(0, str(ROOT / "experiments"))
from lad import lad_scores  # noqa: E402

COLUMNS = (
    "srcip sport dstip dsport proto state dur sbytes dbytes sttl dttl sloss dloss service Sload Dload "
    "Spkts Dpkts swin dwin stcpb dtcpb smeansz dmeansz trans_depth res_bdy_len Sjit Djit Stime Ltime "
    "Sintpkt Dintpkt tcprtt synack ackdat is_sm_ips_ports ct_state_ttl ct_flw_http_mthd is_ftp_login "
    "ct_ftp_cmd ct_srv_src ct_srv_dst ct_dst_ltm ct_src_ltm ct_src_dport_ltm ct_dst_sport_ltm "
    "ct_dst_src_ltm attack_cat Label"
).split()
WINDOW = 60
BASELINE = 150


def load_flows(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=COLUMNS, encoding="utf-8-sig", low_memory=False,
                     usecols=["srcip", "dstip", "Spkts", "Dpkts", "Stime", "attack_cat", "Label"])
    df["attack_cat"] = df["attack_cat"].fillna("").astype(str).str.strip()
    df.loc[df.Label == 0, "attack_cat"] = "Normal"
    df["weight"] = df.Spkts.astype(float) + df.Dpkts.astype(float)
    return df[df.srcip != df.dstip]


def build_windows(df: pd.DataFrame) -> list[dict]:
    t0 = (df.Stime.min() // WINDOW) * WINDOW
    df = df.assign(w=((df.Stime - t0) // WINDOW).astype(int))
    out = []
    for w in range(df.w.max() + 1):
        g = df[df.w == w]
        comms = tuple(Communication(float(r.Stime), r.srcip, r.dstip, float(r.weight), r.attack_cat)
                      for r in g.itertuples(index=False))
        cats = tuple(sorted(set(g.attack_cat) - {"Normal"}))
        out.append({"w": w, "start": t0 + w * WINDOW, "comms": comms, "cats": cats,
                    "attack_flows": int((g.Label == 1).sum()), "flows": len(g)})
    return out


def detection_summary(flags, labels, cats, n_cal):
    test = np.arange(len(flags)) >= n_cal
    att, norm = test & (labels == 1), test & (labels == 0)
    tp, fp = int((flags & att).sum()), int((flags & norm).sum())
    rec_by_cat = {}
    for c in sorted({c for cs in cats for c in cs}):
        idx = np.array([c in cs for cs in cats]) & test
        rec_by_cat[c] = round(float(flags[idx].mean()), 3)
    return {"recall": round(tp / att.sum(), 3), "false_alarms": fp, "normal_windows": int(norm.sum()),
            "false_alarm_rate": round(fp / norm.sum(), 3), "precision": round(tp / max(1, tp + fp), 3),
            "fa_per_hour": round(fp / (norm.sum() / 60), 2), "recall_by_category": rec_by_cat}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="results/unsw")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    flows = load_flows(Path(args.csv))
    raw_all = build_windows(flows)
    raw = [r for r in raw_all if r["flows"] > 0]  # drop capture gaps (minutes with no recorded flows)
    dropped = len(raw_all) - len(raw)
    n = len(raw)
    order = list(range(n - BASELINE, n)) + list(range(0, n - BASELINE))  # calibration first, then test stream
    nodes = tuple(sorted(set(flows.srcip) | set(flows.dstip)))
    windows = []
    for new_i, old_i in enumerate(order):
        r = raw[old_i]
        lab = int(r["attack_flows"] > 0)
        phase = "Calibration" if new_i < BASELINE else ("Attack" if lab else "Normal")
        windows.append(TimeWindow(new_i, r["start"], r["start"] + WINDOW, r["comms"], phase, lab, r["cats"]))
    labels = np.array([w.label for w in windows])
    cats = [w.attacks for w in windows]
    assert labels[:BASELINE].sum() == 0, "calibration period must be attack-free"

    res = SpectralAnalyzer(nodes, baseline_windows=BASELINE, anomaly_threshold=3).analyze(windows)
    F = res.feature_matrix()
    det = detect_feature_windows(tuple(w.spectral_features() for w in res.windows), DETECTION_FEATURE_NAMES, BASELINE)
    spectral = np.array([d.cusum or d.page_hinkley for d in det])
    structural_scores = find_structural_anomaly_windows(windows, nodes, BASELINE)
    structural = np.array([i + 1 in structural_scores for i in range(len(windows))])

    # Non-spectral and threshold baselines (per-window, calibrated on the same 150 windows).
    adj = np.stack([NetworkGraph(nodes, w.communications).adjacency for w in windows])
    base_adj = adj[:BASELINE].mean(0)
    dA = np.linalg.norm((adj - base_adj).reshape(len(windows), -1), axis=1)
    vol = adj.sum((1, 2)) / 2

    def zthr(x):
        z = (x - x[:BASELINE].mean()) / x[:BASELINE].std()
        return z > 3, z

    rows = {}
    for name, flags in (("Spectral channel (CUSUM/PH)", spectral), ("Structural channel", structural),
                        ("SADA (both channels)", spectral | structural)):
        rows[name] = detection_summary(flags, labels, cats, BASELINE)
    test = np.arange(len(windows)) >= BASELINE
    for name, x in (("Threshold ||dL||_F", F[:, 3]), ("Threshold ||dA||_F", dA), ("Threshold total volume", vol)):
        f, z = zthr(x)
        rows[name] = detection_summary(f, labels, cats, BASELINE) | {"auc": round(roc_auc_score(labels[test], z[test]), 3)}
    lad = lad_scores(adj)
    lad_cal = lad[20:BASELINE]
    lad_z = (lad - lad_cal.mean()) / lad_cal.std()
    rows["LAD baseline (mu+3sigma)"] = detection_summary((lad_z > 3) & test, labels, cats, BASELINE) | {
        "auc": round(roc_auc_score(labels[test], lad[test]), 3)}
    m0 = F[:, 5]
    m0_flag = (np.abs(m0 - np.median(m0[:BASELINE])) > 0) & test
    rows["Zero-eigenvalue multiplicity changed"] = detection_summary(m0_flag, labels, cats, BASELINE)
    for k, name in enumerate(SPECTRAL_FEATURE_NAMES):
        z = np.abs((F[:, k] - F[:BASELINE, k].mean()) / max(F[:BASELINE, k].std(), 1e-12))
        rows.setdefault("_feature_auc", {})[name] = round(roc_auc_score(labels[test], z[test]), 3)

    # Localization against ground truth: hosts in attack flows; key node = most active attacker IP.
    tb = TrafficBaselineModel.fit(windows, nodes, BASELINE)
    _, vecs = np.linalg.eigh(res.baseline_laplacian)
    v2b = vecs[:, 1]
    loc_rows = []
    for w in windows[BASELINE:]:
        if not w.label:
            continue
        att = [c for c in w.communications if c.traffic_type != "Normal"]
        truth = {c.source for c in att} | {c.destination for c in att}
        attackers = pd.Series([c.source for c in att]).value_counts()
        key = attackers.index[0]
        for lname, tbm in (("Structural residual", tb), ("Fiedler + Louvain", None)):
            loc = localize_window(w, v2b, nodes, traffic_baseline=tbm)
            rk = rank_community(w, loc.flagged_community, edge_scores=loc.edge_scores or None)
            fl = set(loc.flagged_community)
            loc_rows.append({"localizer": lname, "precision": len(fl & truth) / len(fl) if fl else 0.0,
                             "recall": len(fl & truth) / len(truth), "key_in_community": key in fl,
                             "top_betweenness_is_attacker": rk.top_betweenness_node in set(attackers.index),
                             "top_pagerank_is_attacker": rk.top_pagerank_node in set(attackers.index),
                             "community_size": len(fl)})
    loc = pd.DataFrame(loc_rows).groupby("localizer").mean().round(3)

    info = {"flows": int(len(flows)), "hosts": len(nodes), "windows": n, "empty_windows_dropped": dropped, "attack_windows": int(labels.sum()),
            "calibration_windows": BASELINE, "test_windows": int(test.sum()),
            "test_normal_windows": int((test & (labels == 0)).sum())}
    (out / "unsw_detection.json").write_text(json.dumps({"dataset": info, "detection": rows}, indent=1))
    loc.to_csv(out / "unsw_localization.csv")
    pd.DataFrame(F, columns=SPECTRAL_FEATURE_NAMES).assign(label=labels, original_window=order).to_csv(
        out / "unsw_spectral_features.csv", index=False)
    print(json.dumps({"dataset": info, "detection": rows}, indent=1))
    print(loc.to_string())


if __name__ == "__main__":
    main()
