"""Turn cached runs into the revision tables (CSV + a markdown summary).

Usage: python experiments/analyze.py --runs results/runs --train 1-10 --test 11-20 --out results/tables
Train runs are used for model fitting and threshold selection only; every reported
number is computed on the held-out test runs (mean ± std across runs).
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from spectral_ids.analysis import SPECTRAL_FEATURE_NAMES  # noqa: E402
from spectral_ids.detectors import CUSUM, PageHinkley  # noqa: E402

from collect import NON_SPECTRAL_NAMES, parse_seeds  # noqa: E402

BASELINE = 150
DET_COLS = [3, 5]  # laplacian_change_norm, zero_eigenvalue_multiplicity (DETECTION_FEATURE_NAMES)
ATTACKS = ("DDoS", "Botnet C2", "MITM", "Port Scan")
BLOCK_START = {"DDoS": 251, "Botnet C2": 276, "MITM": 301, "Port Scan": 326}
NORMAL_MONITORED = 250  # pre-attack + recovery windows
HOURS_MONITORED = NORMAL_MONITORED / 60.0


def load(runs: Path, seeds):
    data = {}
    for s in seeds:
        npz = np.load(runs / f"seed_{s:03d}.npz", allow_pickle=False)
        meta = json.loads((runs / f"seed_{s:03d}.json").read_text())
        data[s] = {k: npz[k] for k in npz.files} | {"meta": meta}
    return data


def ms(values, digits=3):
    v = np.asarray(values, dtype=float)
    return f"{v.mean():.{digits}f} ± {v.std(ddof=1) if len(v) > 1 else 0:.{digits}f}"


# ---------------------------------------------------------------- detection
def detection_metrics(flags, attack):
    post = np.arange(len(flags)) >= BASELINE
    is_attack = attack != "Normal"
    tp = int(np.sum(flags & is_attack))
    fp = int(np.sum(flags & ~is_attack & post))
    out = {"recall": tp / is_attack.sum(), "fp": fp, "fa_per_hour": fp / HOURS_MONITORED}
    onsets, delays = 0, []
    for a in ATTACKS:
        idx = np.where(attack == a)[0]
        out[f"recall_{a}"] = flags[idx].mean()
        hits = idx[flags[idx]]
        if len(hits):
            delays.append(hits[0] + 1 - BLOCK_START[a])
            # A *new* onset: alarm at the block's first detected window was not already active in the previous window.
            if not flags[hits[0] - 1]:
                onsets += 1
    out["onsets_new"] = onsets
    out["mean_delay"] = float(np.mean(delays)) if delays else np.nan
    return out


def _lad_flags(d):
    x = d["lad"]
    mu, sd = x[20:BASELINE].mean(), x[20:BASELINE].std()
    return (x > mu + 3 * sd) & (np.arange(len(x)) >= BASELINE)


def run_detectors(spec, h_c=5.0, drift=0.5, h_p=10.0, gate=4.0):
    base = spec[:BASELINE]
    mu, sd = base.mean(0), np.maximum(base.std(0), np.finfo(float).eps)
    flags = np.zeros(len(spec), dtype=bool)
    for k in range(spec.shape[1]):
        c = CUSUM(threshold=h_c, drift=drift).fit(base[:, k])
        p = PageHinkley(threshold=h_p).fit(base[:, k])
        for t in range(BASELINE, len(spec)):
            ci, _, _ = c.update(spec[t, k])
            pi, _ = p.update(spec[t, k])
            if (ci or pi) and abs((spec[t, k] - mu[k]) / sd[k]) >= gate:
                flags[t] = True
    return flags


def detection_tables(train, test):
    rows = []
    for name, f in (
        ("Spectral channel (CUSUM ∨ PH)", lambda d: d["cusum"] | d["ph"]),
        ("Structural channel", lambda d: d["structural"]),
        ("SADA (both channels)", lambda d: d["cusum"] | d["ph"] | d["structural"]),
        ("LAD baseline (μ+3σ)", lambda d: _lad_flags(d)),
        ("Ablation: spectral channel on all six features", lambda d: run_detectors(d["spectral"])),
        ("Ablation: spectral channel on f1,f2,f3,f5 only", lambda d: run_detectors(d["spectral"][:, [0, 1, 2, 4]])),
        ("Ablation: SADA with all six features", lambda d: run_detectors(d["spectral"]) | d["structural"]),
    ):
        per = [detection_metrics(f(d), d["attack"]) for d in test.values()]
        df = pd.DataFrame(per)
        row = {"Detector": name, "Recall": ms(df.recall), "False alarms / run (250 normal)": ms(df.fp, 2),
               "False alarms / hour": ms(df.fa_per_hour, 2), "Mean onset delay (windows)": ms(df.mean_delay, 2),
               "New onsets detected (of 4)": ms(df.onsets_new, 2)}
        for a in ATTACKS:
            row[f"Recall {a}"] = ms(df[f"recall_{a}"], 2)
        rows.append(row)
    main = pd.DataFrame(rows)

    # Sensitivity sweep: choose on TRAIN runs (max F1 subject to ≤ 1 false alarm/run), report on TEST runs.
    grid = list(itertools.product([3, 5, 7, 10], [0.25, 0.5, 1.0], [5, 10, 15, 25], [0, 2, 3, 4]))
    sweep = []
    for h_c, dr, h_p, g in grid:
        res = []
        for d in train.values():
            m = detection_metrics(run_detectors(d["spectral"][:, DET_COLS], h_c, dr, h_p, g), d["attack"])
            res.append(m)
        df = pd.DataFrame(res)
        tp = df.recall.mean() * 100
        fp = df.fp.mean()
        prec = tp / (tp + fp) if tp + fp else 0
        f1 = 2 * prec * df.recall.mean() / (prec + df.recall.mean()) if prec + df.recall.mean() else 0
        sweep.append({"h_C": h_c, "delta": dr, "h_P": h_p, "gate_z": g, "train_recall": df.recall.mean(),
                      "train_fp_per_run": fp, "train_f1": f1})
    sweep = pd.DataFrame(sweep)
    ok = sweep[sweep.train_fp_per_run <= 1.0]
    best = ok.sort_values(["train_f1", "train_recall"], ascending=False).iloc[0]
    test_res = pd.DataFrame([
        detection_metrics(run_detectors(d["spectral"][:, DET_COLS], best.h_C, best.delta, best.h_P, best.gate_z), d["attack"])
        for d in test.values()
    ])
    chosen = {k: best[k] for k in ("h_C", "delta", "h_P", "gate_z")}
    chosen |= {"test_recall": ms(test_res.recall), "test_fp_per_run": ms(test_res.fp, 2)}
    chosen |= {f"test_recall_{a}": ms(test_res[f"recall_{a}"], 2) for a in ATTACKS}

    # Paper's original setting (no gate) for reference.
    orig = pd.DataFrame([detection_metrics(run_detectors(d["spectral"], 5, 0.5, 10, 0), d["attack"]) for d in test.values()])
    # paper setting = all features, no gate (as in the original manuscript)
    reference = {"setting": "paper (h_C=5, δ=0.5, h_P=10, no gate)", "test_recall": ms(orig.recall),
                 "test_fp_per_run": ms(orig.fp, 2)}

    # Structural threshold sweep (score threshold).
    s_rows = []
    for thr in [25, 35, 45, 60, 80, 120]:
        per = []
        for d in test.values():
            flags = (d["structural_score_all"] >= thr) & (np.arange(500) >= BASELINE)
            per.append(detection_metrics(flags, d["attack"]))
        df = pd.DataFrame(per)
        s_rows.append({"Structural threshold": thr, "Recall": ms(df.recall), "False alarms / run": ms(df.fp, 2),
                       **{f"Recall {a}": ms(df[f"recall_{a}"], 2) for a in ATTACKS}})
    return main, sweep, chosen, reference, pd.DataFrame(s_rows)


# ---------------------------------------------------------------- classification
FEATURE_SETS = {
    "Spectral (6)": ("spectral", None),
    "‖ΔL‖_F only": ("spectral", [3]),
    "Spectral without ‖ΔL‖_F (λ2, gap, drift, flips, m0)": ("spectral", [0, 1, 2, 4, 5]),
    "Non-spectral (volume, max Δdegree, ‖ΔA‖_F)": ("non_spectral", None),
    "Spectral + non-spectral (9)": ("both", None),
}


def matrix(d, key, cols):
    if key == "both":
        X = np.hstack([d["spectral"], d["non_spectral"]])
    else:
        X = d[key]
    return X if cols is None else X[:, cols]


def per_run_scores(y, pred, score):
    return {"precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "auc": roc_auc_score(y, score), "fp": int(((pred == 1) & (y == 0)).sum())}


def classification_tables(train, test, exclude_attack=None):
    rows = []
    for fs_name, (key, cols) in FEATURE_SETS.items():
        Xtr = np.vstack([matrix(d, key, cols) for d in train.values()])
        ytr = np.concatenate([d["labels"] for d in train.values()])
        if exclude_attack:
            keep = np.concatenate([d["attack"] != exclude_attack for d in train.values()])
            Xtr, ytr = Xtr[keep], ytr[keep]
        models = {
            "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=4, class_weight="balanced", random_state=42),
            "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)),
        }
        for m_name, model in models.items():
            model.fit(Xtr, ytr)
            per, per_attack = [], {a: [] for a in ATTACKS}
            for d in test.values():
                X = matrix(d, key, cols)
                post = np.arange(len(X)) >= 0
                pred = model.predict(X)
                score = model.predict_proba(X)[:, 1]
                per.append(per_run_scores(d["labels"][post], pred[post], score[post]))
                for a in ATTACKS:
                    per_attack[a].append(pred[d["attack"] == a].mean())
            df = pd.DataFrame(per)
            rows.append({"Features": fs_name, "Model": m_name, "Precision": ms(df.precision), "Recall": ms(df.recall),
                         "F1": ms(df.f1), "AUC": ms(df.auc), "FP / run": ms(df.fp, 2),
                         **{f"Recall {a}": ms(per_attack[a], 2) for a in ATTACKS}})
    # Training-free thresholds, calibrated per run on its own 150 baseline windows (μ + 3σ).
    for name, key, col in (("Threshold ‖ΔL‖_F (μ+3σ)", "spectral", 3), ("Threshold ‖ΔA‖_F (μ+3σ)", "non_spectral", 2),
                           ("LAD (Huang et al.), μ+3σ", "lad", None)):
        per, per_attack = [], {a: [] for a in ATTACKS}
        for d in test.values():
            x = d[key] if col is None else d[key][:, col]
            if col is None:  # LAD scores start after its long context; calibrate on windows 21..150
                x = x.copy(); x[:20] = x[20:BASELINE].mean()
            z = (x - x[:BASELINE].mean()) / x[:BASELINE].std()
            pred = (z > 3).astype(int)
            per.append(per_run_scores(d["labels"], pred, z))
            for a in ATTACKS:
                per_attack[a].append(pred[d["attack"] == a].mean())
        df = pd.DataFrame(per)
        rows.append({"Features": name, "Model": "Fixed threshold", "Precision": ms(df.precision), "Recall": ms(df.recall),
                     "F1": ms(df.f1), "AUC": ms(df.auc), "FP / run": ms(df.fp, 2),
                     **{f"Recall {a}": ms(per_attack[a], 2) for a in ATTACKS}})
    return pd.DataFrame(rows)


def loao_table(train, test):
    rows = []
    for a in ATTACKS:
        for fs_name in ("Spectral (6)", "Non-spectral (volume, max Δdegree, ‖ΔA‖_F)", "Spectral + non-spectral (9)"):
            key, cols = FEATURE_SETS[fs_name]
            keep_tr = [d["attack"] != a for d in train.values()]
            Xtr = np.vstack([matrix(d, key, cols)[k] for d, k in zip(train.values(), keep_tr)])
            ytr = np.concatenate([d["labels"][k] for d, k in zip(train.values(), keep_tr)])
            rf = RandomForestClassifier(n_estimators=100, max_depth=4, class_weight="balanced", random_state=42).fit(Xtr, ytr)
            rec = [rf.predict(matrix(d, key, cols))[d["attack"] == a].mean() for d in test.values()]
            fp = [int(((rf.predict(matrix(d, key, cols)) == 1) & (d["labels"] == 0)).sum()) for d in test.values()]
            rows.append({"Held-out attack": a, "Features": fs_name, "Recall on unseen attack": ms(rec, 2),
                         "FP / run": ms(fp, 2)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- localization
def localization_table(all_runs):
    rows = []
    for method in ("residual", "spectral"):
        recs = [r for d in all_runs.values() for r in d["meta"]["localization"][method]]
        df = pd.DataFrame(recs)
        for a in ATTACKS:
            g = df[df.attack == a]
            rows.append({"Localizer": "Structural residual" if method == "residual" else "Fiedler + Louvain",
                         "Attack": a, "Windows": len(g), "Community size": f"{g.flagged_size.mean():.1f}",
                         "Injected nodes": f"{g.injected_size.mean():.1f}",
                         "Node precision": f"{g.precision.mean():.3f}", "Node recall": f"{g.recall.mean():.3f}",
                         "Key node in community": f"{g.key_in_community.mean():.2f}",
                         "Top betweenness = key": f"{g.top_betweenness_is_key.mean():.2f}",
                         "Top PageRank = key": f"{g.top_pagerank_is_key.mean():.2f}",
                         "Key in consensus M": f"{g.key_in_consensus.mean():.2f}",
                         "κ_max (median)": f"{g.max_core.median():.0f}",
                         "Modularity Q": f"{g.modularity.mean():.3f}"})
    return pd.DataFrame(rows)


def feature_means(all_runs):
    phases = {"Baseline": (0, 150), "Pre-attack": (150, 250), "Recovery": (350, 500)}
    rows = []
    for name, (a, b) in phases.items():
        v = np.stack([d["spectral"][a:b].mean(0) for d in all_runs.values()])
        rows.append({"Phase": name, **{f: f"{v[:, i].mean():.4g}" for i, f in enumerate(SPECTRAL_FEATURE_NAMES)}})
    for att in ATTACKS:
        v = np.stack([d["spectral"][d["attack"] == att].mean(0) for d in all_runs.values()])
        rows.append({"Phase": att, **{f: f"{v[:, i].mean():.4g}" for i, f in enumerate(SPECTRAL_FEATURE_NAMES)}})
    return pd.DataFrame(rows)


def timing_table(all_runs):
    t = pd.DataFrame([d["meta"]["timing"] for d in all_runs.values()])
    return pd.DataFrame([{"Stage": k, "Seconds per run (500 windows)": ms(t[k], 3)} for k in t.columns])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--train", default="1-10")
    ap.add_argument("--test", default="11-20")
    ap.add_argument("--out", default="results/tables")
    args = ap.parse_args()
    runs = Path(args.runs)
    train, test = load(runs, parse_seeds(args.train)), load(runs, parse_seeds(args.test))
    all_runs = train | test
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    det, sweep, chosen, reference, struct_sweep = detection_tables(train, test)
    tables = {
        "detection_channels": det,
        "structural_threshold_sweep": struct_sweep,
        "classification": classification_tables(train, test),
        "leave_one_attack_out": loao_table(train, test),
        "localization": localization_table(all_runs),
        "feature_means": feature_means(all_runs),
        "timing": timing_table(all_runs),
    }
    sweep.to_csv(out / "cusum_ph_sweep_train.csv", index=False)
    md = [f"# Revision results\n\nTrain runs: {args.train}; test runs: {args.test}. Mean ± std across test runs.\n"]
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
        md.append(f"## {name}\n\n{df.to_markdown(index=False)}\n")
    md.append("## cusum_ph_selected_on_train\n\n" + json.dumps({k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in chosen.items()}, indent=1, ensure_ascii=False))
    md.append("\n\n## cusum_ph_paper_setting_on_test\n\n" + json.dumps(reference, indent=1, ensure_ascii=False))
    (out / "summary.md").write_text("\n".join(md))
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
