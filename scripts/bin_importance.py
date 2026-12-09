# -*- coding: utf-8 -*-
r"""
Which range bins are most useful for telling SIDEWALK from ROAD?

Reads your recordings and makes one picture (bin_importance.png) with:
  1. Average profile per surface: where sidewalk and road look different.
  2. Per-bin separation score: how well EACH BIN ALONE tells them apart.
       0.5 = coin flip (useless bin)      1.0 = perfect on its own
     Bars  = every frame pooled.
     Dots  = one number per recording, compared across recordings. This is the
             honest one: a bin that only "works" at one location scores high on
             the bars but not on the dots.
  3. (with --model) Model importance: how much the trained model's accuracy
     drops when that bin is scrambled. Big drop = the model relies on it.

RUN (in the radar capture folder)
    python bin_importance.py data_angle2
    python bin_importance.py data_angle2 --model my_Linear_model.onnx
    python bin_importance.py data\sidewalk_a.csv data\road_b.csv ...   (specific files)

    Files are labeled by name: sidewalk_... or road_... (or their classification
    column). Works with surface_capture CSVs (raw or dB) and range_bin_viewer
    *_allbins.npz files (those cover bins 0-50, so you also see bins outside 6-30).
    Combined *_all.csv / *_test.csv files are skipped so nothing is counted twice.

SETUP: pip install numpy matplotlib   (+ onnxruntime for --model)
"""

import argparse
import csv
import glob
import os
import sys

import numpy as np

FIRST_BIN, LAST_BIN, WINDOW = 6, 30, 5
BIN_CM = 4.7
COL = {"sidewalk": "#1e6fd8", "road": "#c0392b"}


def parse_args():
    p = argparse.ArgumentParser(description="Rank range bins by how well they separate sidewalk and road")
    p.add_argument("paths", nargs="+", help="folders and/or files")
    p.add_argument("--model", default=None, help="ONNX model for the model-importance panel")
    p.add_argument("--out", default="bin_importance.png")
    return p.parse_args()


def find_files(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            files += glob.glob(os.path.join(p, "**", "*.csv"), recursive=True)
            files += glob.glob(os.path.join(p, "**", "*_allbins.npz"), recursive=True)
        else:
            files.append(p)
    keep = []
    for f in sorted(set(files)):
        b = os.path.basename(f).lower()
        if b.endswith("_all.csv") or b.endswith("_test.csv") or b.startswith(("deploy_test", "bin_")):
            continue
        keep.append(f)
    return keep


def label_from_name(path):
    b = os.path.basename(path).lower()
    for k in ("sidewalk", "road"):
        if k in b:
            return k
    return None


def load(path):
    """Return (label, bins, dB array [frames x bins]) or None."""
    if path.lower().endswith(".npz"):
        z = np.load(path)
        lab = label_from_name(path)
        return (lab, z["bins"], z["db"]) if lab else None
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    if len(rows) < 2:
        return None
    h = [c.strip().lower() for c in rows[0]]
    cols, bins = [], []
    for i, c in enumerate(h):
        if c.startswith("bin"):
            d = "".join(ch for ch in c if ch.isdigit())
            if d:
                cols.append(i); bins.append(int(d))
    if not cols:
        return None
    data = np.array([[float(r[i]) for i in cols] for r in rows[1:] if len(r) > max(cols)])
    lab = label_from_name(path)
    if lab is None and "classification" in h:
        v = int(float(rows[1][h.index("classification")]))
        lab = {0: "sidewalk", 1: "road"}.get(v)
    if lab is None or len(data) == 0:
        return None
    db = data if data.max() < 200 else 10 * np.log10(np.maximum(data, 1))
    return lab, np.array(bins), db


def auc(pos, neg):
    """P(road value > sidewalk value), via ranks. 0.5 = no separation."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv)); ranks[order] = np.arange(1, len(allv) + 1)
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)   # average ties
    sums = np.bincount(inv, ranks); ranks = (sums / cnt)[inv]
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def score(a):
    return np.nan if np.isnan(a) else max(a, 1 - a)          # direction doesn't matter


def windows(db_rec, bins):
    """Model inputs (raw values, bin-major, 5 frames) from one recording."""
    idx = [np.where(bins == b)[0][0] for b in range(FIRST_BIN, LAST_BIN + 1)]
    raw = 10 ** (db_rec[:, idx] / 10)
    out = [raw[i - WINDOW + 1:i + 1].T.reshape(-1) for i in range(WINDOW - 1, len(raw))]
    return np.array(out, dtype=np.float32)


def main():
    a = parse_args()
    recs = [r + (f,) for f in find_files(a.paths) if (r := load(f))]
    if not recs:
        sys.exit("No sidewalk/road recordings found.")
    common = recs[0][1]
    for _l, b, _d, _f in recs[1:]:
        common = np.intersect1d(common, b)
    recs = [(l, common, d[:, np.searchsorted(b, common)], f) for l, b, d, f in recs]
    n_rec = {k: sum(l == k for l, *_ in recs) for k in COL}
    frames = {k: np.vstack([d for l, _b, d, _f in recs if l == k]) for k in COL if n_rec[k]}
    if len(frames) < 2:
        sys.exit(f"Need both surfaces. Found: {n_rec}")
    print(f"Recordings: sidewalk {n_rec['sidewalk']}, road {n_rec['road']}   "
          f"frames: sidewalk {len(frames['sidewalk'])}, road {len(frames['road'])}   bins {common[0]}-{common[-1]}")

    s_frame = np.array([score(auc(frames["road"][:, j], frames["sidewalk"][:, j])) for j in range(len(common))])
    rec_means = {k: np.array([d.mean(0) for l, _b, d, _f in recs if l == k]) for k in COL}
    s_rec = np.full(len(common), np.nan)
    if n_rec["sidewalk"] >= 2 and n_rec["road"] >= 2:
        s_rec = np.array([score(auc(rec_means["road"][:, j], rec_means["sidewalk"][:, j])) for j in range(len(common))])

    imp = None
    if a.model:
        if not all(b in common for b in range(FIRST_BIN, LAST_BIN + 1)):
            print("Model importance skipped: recordings don't all have bins 6-30.")
        else:
            import onnxruntime as ort
            sess = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
            name = sess.get_inputs()[0].name
            X, y = [], []
            for l, b, d, _f in recs:
                w = windows(d, b)
                if len(w):
                    X.append(w); y.append(np.full(len(w), l == "road"))
            X, y = np.vstack(X), np.concatenate(y)
            batch_ok = sess.get_inputs()[0].shape[0] != 1

            def pred(Z):
                if batch_ok:
                    return sess.run(None, {name: Z})[0].ravel() > 0.5
                return np.array([sess.run(None, {name: z[None]})[0].ravel()[0] for z in Z]) > 0.5
            base = (pred(X) == y).mean()
            rng = np.random.default_rng(0)
            imp = []
            for j in range(LAST_BIN - FIRST_BIN + 1):
                drops = []
                for _ in range(3):
                    Z = X.copy()
                    Z[:, j * WINDOW:(j + 1) * WINDOW] = Z[rng.permutation(len(Z)), j * WINDOW:(j + 1) * WINDOW]
                    drops.append(base - (pred(Z) == y).mean())
                imp.append(np.mean(drops) * 100)
            imp = np.array(imp)
            print(f"Model accuracy on these recordings: {base * 100:.1f}%")

    import matplotlib.pyplot as plt
    npan = 3 if imp is not None else 2
    fig, axes = plt.subplots(npan, 1, figsize=(12, 3.6 * npan + 0.6), sharex=True)
    fig.suptitle(f"Which bins tell sidewalk from road?   ({n_rec['sidewalk']} sidewalk + {n_rec['road']} road recordings)",
                 fontsize=13, weight="bold")
    for ax in axes:
        ax.axvspan(FIRST_BIN - 0.5, LAST_BIN + 0.5, color="#1D9E75", alpha=0.08)
    ax = axes[0]
    for k in COL:
        mu, sd = frames[k].mean(0), frames[k].std(0)
        ax.plot(common, mu, color=COL[k], lw=2, label=f"{k} ({len(frames[k])} frames)")
        ax.fill_between(common, mu - sd, mu + sd, color=COL[k], alpha=0.12)
    ax.set_ylabel("signal (dB)"); ax.legend(fontsize=9)
    ax.set_title("1. Average profile per surface (shaded = spread). Gaps between the lines = useful bins.  "
                 "Green = bins 6-30 the model reads", loc="left", fontsize=10)
    sec = ax.secondary_xaxis("top", functions=(lambda b: b * BIN_CM, lambda c: c / BIN_CM))
    sec.set_xlabel("approx. distance along the beam (cm)", fontsize=9)

    ax = axes[1]
    colors = plt.cm.RdYlGn(np.clip((np.nan_to_num(s_frame, nan=0.5) - 0.5) * 2, 0, 1))
    ax.bar(common, s_frame, 0.75, color=colors, edgecolor="#555", lw=0.4, label="all frames pooled")
    if not np.all(np.isnan(s_rec)):
        ax.plot(common, s_rec, "ko", ms=5, label="per recording (more honest)")
    ax.axhline(0.5, color="#c00", ls=":", lw=1); ax.text(common[0], 0.51, "coin flip", color="#c00", fontsize=8)
    ax.set_ylim(0.45, 1.02); ax.set_ylabel("separation\n(0.5 useless, 1 perfect)")
    ax.legend(fontsize=9, loc="upper right")
    ax.set_title("2. How well each bin ALONE separates sidewalk and road", loc="left", fontsize=10)
    if np.all(np.isnan(s_rec)):
        ax.text(0.01, 0.9, "Dots need 2+ recordings per surface", transform=ax.transAxes, fontsize=9, color="#888")

    if imp is not None:
        ax = axes[2]
        wb = np.arange(FIRST_BIN, LAST_BIN + 1)
        ax.bar(wb, imp, 0.75, color=np.where(imp > 0, "#2e6fd8", "#bbb"))
        ax.axhline(0, color="#444", lw=1)
        ax.set_ylabel("accuracy drop (%)")
        ax.set_title(f"3. Model importance: accuracy drop when the bin is scrambled ({os.path.basename(a.model)})",
                     loc="left", fontsize=10)
    axes[-1].set_xlabel("range bin")
    axes[-1].set_xticks(common[::2] if len(common) > 30 else common)
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print(f"Saved {a.out}\n")

    order = np.argsort(-np.nan_to_num(s_rec if not np.all(np.isnan(s_rec)) else s_frame))
    print(" rank  bin  ~cm   separation(frames)  separation(recordings)" + ("  model drop" if imp is not None else ""))
    for r, j in enumerate(order[:12], 1):
        b = common[j]
        m = f"   {imp[b - FIRST_BIN]:5.1f}%" if imp is not None and FIRST_BIN <= b <= LAST_BIN else ""
        sr = "   -  " if np.isnan(s_rec[j]) else f"{s_rec[j]:.2f}"
        flag = "" if FIRST_BIN <= b <= LAST_BIN else "   (outside 6-30: model doesn't see it)"
        print(f" {r:3d}   {b:3d}  {b * BIN_CM:4.0f}      {s_frame[j]:.2f}               {sr}{m}{flag}")


if __name__ == "__main__":
    main()
