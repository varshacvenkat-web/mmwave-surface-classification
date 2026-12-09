# -*- coding: utf-8 -*-
r"""
Range bin viewer: SEE every range bin live while you collect data, and compare
it bin-by-bin against older recordings (e.g. the old mount height/angle).

WINDOW (live mode)
    Top:     the range profile right now (grey) and averaged (black), with your
             reference recordings drawn on top (dashed, +/- spread shaded).
             The green band is bins 6-30: the only bins the model reads.
             It also prints where the ground echo peaks (bin and ~distance).
    Middle:  per-bin difference, live minus each reference (bins 6-30).
             Bars near 0 = this bin looks the same as before.
    Bottom:  waterfall: every frame of the last ~15 s, one row per frame.

SETUP
    pip install pyserial matplotlib numpy
    Board in functional mode (S1 slider 1 up, RESET_SW), visualizer closed.
    Only ONE program can use COM9: close surface_capture.py while this runs
    (or record with this script, see RECORD below).

JUST LOOK (no saving)
    python range_bin_viewer.py

COMPARE LIVE AGAINST OLD RECORDINGS (old mount = dashed lines)
    python range_bin_viewer.py --ref data\sidewalk_2026-11-01_153300_library.csv --ref data\road_2026-11-01_160000_lot_b.csv

RECORD WHILE YOU WATCH (same CSV format as surface_capture.py)
    python range_bin_viewer.py --record --label sidewalk --spot library --outdir data_angle2 --ref data\sidewalk_...csv
    Click STOP / close the window / Ctrl+C to stop; the file is saved.

WHEN YOU STOP it saves, to look at later:
    <recording>_bins.png       whole-session average vs references, per-bin
                               difference, and every frame as a picture
    <recording>_allbins.npz    every bin of every frame (for --compare)
    (without --record they go in the bin_views folder)
    These are not CSVs, so the training notebook ignores them.

COMPARE SAVED FILES ONLY (no radar; makes a PNG; .csv or _allbins.npz)
    python range_bin_viewer.py --compare data\sidewalk_old.csv data_angle2\sidewalk_new.csv data\road_old.csv data_angle2\road_new.csv

OPTIONS
    --port COM9  --baud 115200
    --max-bin 50    how many bins to draw (default 50)
    --avg 20        frames in the black averaged line (default 20, ~2 s)
    --seconds 90    (with --record) stop automatically
    --test          (with --record) save into <outdir>\test\
    --skip 10       (with --record) ignore the first 10 frames

Plots are in dB so small and big echoes both show up. Recordings are saved RAW,
which is what the model uses.
"""

import argparse
import csv
import os
import struct
import sys
import time
from collections import deque

import numpy as np

MAGIC = b"\x02\x01\x04\x03\x06\x05\x08\x07"
HEADER_LEN = 40
RANGE_TLVS = (302, 2, 303)
FIRST_BIN, LAST_BIN = 6, 30            # bins the model reads
BIN_CM = 4.7                           # approx. distance per bin
LABELS = {"sidewalk": 0, "road": 1}
REF_COLORS = ["#1e6fd8", "#c0392b", "#7f3fbf", "#d4881f", "#2a9d8f", "#555555"]


def parse_args():
    p = argparse.ArgumentParser(description="Live per-bin range profile viewer")
    p.add_argument("--port", default="COM9")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--ref", action="append", default=[], help="CSV recording to compare against (repeatable)")
    p.add_argument("--max-bin", type=int, default=50)
    p.add_argument("--avg", type=int, default=20)
    p.add_argument("--history", type=int, default=150)
    p.add_argument("--record", action="store_true")
    p.add_argument("--label", default=None)
    p.add_argument("--spot", default=None)
    p.add_argument("--outdir", default="data")
    p.add_argument("--test", action="store_true")
    p.add_argument("--skip", type=int, default=10)
    p.add_argument("--seconds", type=float, default=None)
    p.add_argument("--compare", nargs="+", default=None, help="saved CSVs to compare (no radar)")
    p.add_argument("--out", default=None, help="PNG name for --compare")
    return p.parse_args()


def to_db(x):
    return 10 * np.log10(np.maximum(np.asarray(x, dtype=float), 1.0))


def load_csv(path):
    """Return (bin_numbers, values_in_dB [frames x bins]) from a capture CSV (raw or dB) or a viewer .npz."""
    if path.lower().endswith(".npz"):
        z = np.load(path)
        return z["bins"], z["db"]
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = rows[0]
    cols, bins = [], []
    for i, h in enumerate(header):
        if h.lower().startswith("bin"):
            d = "".join(c for c in h if c.isdigit())
            if d:
                cols.append(i); bins.append(int(d))
    if not cols:
        sys.exit(f"{path}: no bin_N columns found")
    data = np.array([[float(r[i]) for i in cols] for r in rows[1:] if len(r) > max(cols)])
    if len(data) == 0:
        sys.exit(f"{path}: no data rows")
    db = data if data.max() < 200 else to_db(data)      # already dB if small numbers
    return np.array(bins), db


def short_name(path):
    n = os.path.splitext(os.path.basename(path))[0]
    return n if len(n) <= 38 else n[:35] + "..."


def peak_text(bins, prof):
    m = (bins >= FIRST_BIN) & (bins <= LAST_BIN)
    if not m.any():
        return ""
    b = bins[m][np.argmax(prof[m])]
    return f"peak bin {b} (~{b * BIN_CM:.0f} cm)"


def compare_files(paths, out):
    import matplotlib.pyplot as plt
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(11, 8), gridspec_kw={"height_ratios": [3, 2]})
    ax.axvspan(FIRST_BIN - 0.5, LAST_BIN + 0.5, color="#1D9E75", alpha=0.10, label="bins the model reads")
    means = []
    for k, p in enumerate(paths):
        bins, db = load_csv(p)
        mu, sd = db.mean(0), db.std(0)
        c = REF_COLORS[k % len(REF_COLORS)]
        ax.plot(bins, mu, color=c, lw=2, label=f"{short_name(p)}  ({len(db)} frames, {peak_text(bins, mu)})")
        ax.fill_between(bins, mu - sd, mu + sd, color=c, alpha=0.12)
        means.append((bins, mu, c, short_name(p)))
        print(f"{short_name(p):40s} {len(db):6d} frames   {peak_text(bins, mu)}")
    ax.set_xlabel("range bin"); ax.set_ylabel("signal (dB)")
    ax.set_title("Average range profile per recording (shaded = frame-to-frame spread)", loc="left")
    ax.legend(fontsize=8, loc="upper right")
    sec = ax.secondary_xaxis("top", functions=(lambda b: b * BIN_CM, lambda c: c / BIN_CM))
    sec.set_xlabel("approx. distance along the beam (cm)")
    b0, mu0, _, n0 = means[0]
    width = 0.8 / max(1, len(means) - 1)
    for j, (b, mu, c, n) in enumerate(means[1:]):
        common = np.intersect1d(b0, b)
        common = common[(common >= FIRST_BIN) & (common <= LAST_BIN)]
        d = mu[np.isin(b, common)] - mu0[np.isin(b0, common)]
        ax2.bar(common - 0.4 + width * (j + 0.5), d, width, color=c, label=f"{n}  minus  {n0}")
    ax2.axhline(0, color="#444", lw=1)
    ax2.set_xlabel("range bin (6-30)"); ax2.set_ylabel("difference (dB)")
    ax2.set_title(f"Per-bin difference vs the first file ({n0})", loc="left")
    if len(means) > 1:
        ax2.legend(fontsize=8)
    fig.tight_layout()
    out = out or os.path.splitext(paths[0])[0] + "_bin_compare.png"
    fig.savefig(out, dpi=130)
    print(f"Saved {out}")
    plt.show()


def parse_frames(buf):
    out = []
    while True:
        i = buf.find(MAGIC)
        if i < 0:
            if len(buf) > 262144:
                del buf[:-8]
            break
        if len(buf) < i + HEADER_LEN:
            break
        _v, total, _p, fnum, _t, _n, ntlv, _s = struct.unpack("<8I", buf[i + 8:i + HEADER_LEN])
        if total < HEADER_LEN or total > 500000:
            del buf[:i + 8]
            continue
        if len(buf) < i + total:
            break
        frame = bytes(buf[i:i + total])
        del buf[:i + total]
        tlvs, off = {}, HEADER_LEN
        for _ in range(ntlv):
            if off + 8 > len(frame):
                break
            t, ln = struct.unpack("<2I", frame[off:off + 8])
            tlvs[t] = frame[off + 8:off + 8 + ln]
            off += 8 + ln
        out.append((fnum, tlvs))
    return out


def radar_profiles(port, baud):
    """Yield the full raw range profile (all bins) per frame, or None while waiting."""
    import serial
    try:
        ser = serial.Serial(port, baud, timeout=0)
    except serial.SerialException as e:
        sys.exit(f"Could not open {port}: {e}\nClose other programs using the port (surface_capture, visualizer).")
    ser.reset_input_buffer()
    buf, rtype, last = bytearray(), None, time.time()
    try:
        while True:
            n = ser.in_waiting
            if n:
                buf += ser.read(n)
            else:
                time.sleep(0.002)
            for _f, tlvs in parse_frames(buf):
                if rtype is None:
                    rtype = next((t for t in RANGE_TLVS if t in tlvs), None)
                if rtype in tlvs:
                    p = tlvs[rtype]
                    last = time.time()
                    yield np.array(struct.unpack(f"<{len(p) // 4}I", p[:len(p) // 4 * 4]), dtype=float)
            if time.time() - last > 3:
                last = time.time()
                print("waiting for range profiles... (RESET_SW? functional mode? right port?)")
                yield None
    finally:
        ser.close()


def save_summary(frames_db, refs, path_png, path_npz, heading):
    """Save a picture of the whole session (+ an .npz of every bin) to look at later."""
    import matplotlib.pyplot as plt
    db = np.array(frames_db)
    bins = np.arange(db.shape[1])
    np.savez_compressed(path_npz, bins=bins, db=db)
    mu, sd = np.nanmean(db, 0), np.nanstd(db, 0)
    fig = plt.figure(figsize=(11, 10))
    fig.suptitle(heading, fontsize=13, weight="bold")
    ax = fig.add_axes([0.08, 0.60, 0.88, 0.27])
    ax.axvspan(FIRST_BIN - 0.5, LAST_BIN + 0.5, color="#1D9E75", alpha=0.10, label="bins 6-30 (model input)")
    for b, rmu, rsd, c, n in refs:
        m = b < len(bins)
        ax.plot(b[m], rmu[m], color=c, lw=1.8, ls="--", label=f"ref: {n}  ({peak_text(b, rmu)})")
        ax.fill_between(b[m], (rmu - rsd)[m], (rmu + rsd)[m], color=c, alpha=0.12)
    ax.plot(bins, mu, color="#111", lw=2.4, label=f"this session, {len(db)} frames  ({peak_text(bins, mu)})")
    ax.fill_between(bins, mu - sd, mu + sd, color="#111", alpha=0.12)
    ax.set_xlim(0, bins[-1]); ax.set_ylabel("signal (dB)"); ax.legend(fontsize=8, loc="lower left")
    ax.set_title("Average range profile (shaded = frame-to-frame spread)", loc="left", fontsize=10)
    sec = ax.secondary_xaxis("top", functions=(lambda b: b * BIN_CM, lambda c: c / BIN_CM))
    sec.set_xlabel("approx. distance along the beam (cm)", fontsize=9)
    ax2 = fig.add_axes([0.08, 0.38, 0.88, 0.17])
    wb = np.arange(FIRST_BIN, LAST_BIN + 1)
    if refs:
        w = 0.8 / len(refs)
        for j, (b, rmu, rsd, c, n) in enumerate(refs):
            ref_w = np.array([rmu[b == x][0] if (b == x).any() else np.nan for x in wb])
            ax2.bar(wb - 0.4 + w * (j + 0.5), np.nan_to_num(mu[wb] - ref_w), w, color=c, label=f"session minus {n}")
        ax2.legend(fontsize=8, loc="upper right")
        ax2.set_title("Per-bin difference vs references (0 = same as before)", loc="left", fontsize=10)
    else:
        ax2.bar(wb, sd[wb], 0.7, color="#888")
        ax2.set_title("No --ref given: frame-to-frame spread per bin (dB)", loc="left", fontsize=10)
    ax2.axhline(0, color="#444", lw=1); ax2.set_xticks(wb); ax2.tick_params(labelsize=8); ax2.set_ylabel("dB")
    ax3 = fig.add_axes([0.08, 0.06, 0.88, 0.25])
    ax3.imshow(db, aspect="auto", origin="lower", cmap="viridis",
               extent=[-0.5, bins[-1] + 0.5, 0, len(db)],
               vmin=np.nanpercentile(db, 5), vmax=np.nanpercentile(db, 99))
    ax3.axvline(FIRST_BIN - 0.5, color="w", lw=0.8, ls=":"); ax3.axvline(LAST_BIN + 0.5, color="w", lw=0.8, ls=":")
    ax3.set_xlabel("range bin"); ax3.set_ylabel("frame")
    ax3.set_title("Every frame of the session (bottom = start)", loc="left", fontsize=10)
    fig.savefig(path_png, dpi=130)
    plt.close(fig)
    print(f"Saved summary picture: {path_png}")
    print(f"Saved all bins:        {path_npz}  (compare later with --compare)")


def main():
    a = parse_args()
    if a.compare:
        compare_files(a.compare, a.out)
        return

    refs = []
    for k, p in enumerate(a.ref):
        b, db = load_csv(p)
        refs.append((b, db.mean(0), db.std(0), REF_COLORS[k % len(REF_COLORS)], short_name(p)))
        print(f"reference {short_name(p)}: {len(db)} frames, {peak_text(b, db.mean(0))}")

    logf = logw = None
    if a.record:
        if a.label not in LABELS:
            sys.exit("--record needs --label sidewalk or --label road")
        folder = os.path.join(a.outdir, "test") if a.test else a.outdir
        os.makedirs(folder, exist_ok=True)
        name = f"{a.label}_{time.strftime('%Y-%m-%d_%H%M%S')}" + (f"_{a.spot}" if a.spot else "") + ".csv"
        log_path = os.path.join(folder, name)
        logf = open(log_path, "w", newline="")
        logw = csv.writer(logf)
        logw.writerow(["classification"] + [f"bin_{b}" for b in range(FIRST_BIN, LAST_BIN + 1)])
        print(f"RECORDING {a.label.upper()} -> {log_path}")

    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button
    for k in list(plt.rcParams):
        if k.startswith("keymap."):
            plt.rcParams[k] = []
    plt.ion()
    nb = a.max_bin + 1
    xb = np.arange(nb)
    fig = plt.figure(figsize=(11, 9))
    fig.canvas.manager.set_window_title("Range bin viewer")
    ax = fig.add_axes([0.08, 0.60, 0.88, 0.33])
    ax2 = fig.add_axes([0.08, 0.36, 0.88, 0.17])
    ax3 = fig.add_axes([0.08, 0.10, 0.88, 0.19])
    ax.axvspan(FIRST_BIN - 0.5, LAST_BIN + 0.5, color="#1D9E75", alpha=0.10)
    ax.text(FIRST_BIN, 1.02, "bins 6-30 (model input)", transform=ax.get_xaxis_transform(), color="#0F6E56", fontsize=9)
    for b, mu, sd, c, n in refs:
        m = b <= a.max_bin
        ax.plot(b[m], mu[m], color=c, lw=1.8, ls="--", label=f"ref: {n}")
        ax.fill_between(b[m], (mu - sd)[m], (mu + sd)[m], color=c, alpha=0.12)
    live_line, = ax.plot(xb, np.zeros(nb), color="#aaa", lw=0.8, label="live, this frame")
    avg_line, = ax.plot(xb, np.zeros(nb), color="#111", lw=2.2, label=f"live, avg of last {a.avg}")
    peak_txt = ax.text(0.99, 0.95, "", transform=ax.transAxes, ha="right", va="top", fontsize=11, weight="bold")
    ax.set_xlim(0, a.max_bin); ax.set_ylabel("signal (dB)")
    ax.legend(fontsize=8, loc="lower left")
    sec = ax.secondary_xaxis("top", functions=(lambda b: b * BIN_CM, lambda c: c / BIN_CM))
    sec.set_xlabel("approx. distance along the beam (cm)", fontsize=9)
    title = ax.set_title("waiting for radar...", loc="left", pad=28, fontsize=12, weight="bold")

    wb = np.arange(FIRST_BIN, LAST_BIN + 1)
    bar_sets = []
    if refs:
        w = 0.8 / len(refs)
        for j, (b, mu, sd, c, n) in enumerate(refs):
            bars = ax2.bar(wb - 0.4 + w * (j + 0.5), np.zeros(len(wb)), w, color=c, label=f"live minus {n}")
            ref_w = np.array([mu[b == x][0] if (b == x).any() else np.nan for x in wb])
            bar_sets.append((bars, ref_w))
        ax2.legend(fontsize=8, loc="upper right")
        ax2.set_title("Per-bin difference: live avg minus reference (0 = same as before)", loc="left", fontsize=10)
    else:
        ax2.set_title("Add --ref old_recording.csv to see per-bin differences here", loc="left", fontsize=10, color="#888")
    ax2.axhline(0, color="#444", lw=1)
    ax2.set_xlim(FIRST_BIN - 0.7, LAST_BIN + 0.7); ax2.set_ylim(-10, 10)
    ax2.set_xticks(wb); ax2.tick_params(labelsize=8); ax2.set_ylabel("dB")

    hist = np.full((a.history, nb), np.nan)
    img = ax3.imshow(hist, aspect="auto", origin="lower", cmap="viridis",
                     extent=[-0.5, a.max_bin + 0.5, 0, a.history])
    ax3.axvline(FIRST_BIN - 0.5, color="w", lw=0.8, ls=":"); ax3.axvline(LAST_BIN + 0.5, color="w", lw=0.8, ls=":")
    ax3.set_xlabel("range bin"); ax3.set_ylabel("frames ago\n(newest on top)")
    ax3.set_title("Waterfall: each row is one frame", loc="left", fontsize=10)

    state = {"quit": False}
    stop_btn = Button(fig.add_axes([0.85, 0.015, 0.11, 0.05]), "STOP (q)", color="#ddd", hovercolor="#fff")
    stop_btn.on_clicked(lambda _e: state.__setitem__("quit", True))
    fig.canvas.mpl_connect("key_press_event", lambda e: state.__setitem__("quit", e.key == "q") if e.key == "q" else None)
    plt.show(block=False)

    avg_buf = deque(maxlen=max(1, a.avg))
    all_frames = []
    n = saved = 0
    t0 = time.time()
    try:
        for prof in radar_profiles(a.port, a.baud):
            if state["quit"] or not plt.fignum_exists(fig.number):
                break
            if a.seconds and time.time() - t0 > a.seconds:
                print(f"{a.seconds:.0f} s reached.")
                break
            if prof is None:
                plt.pause(0.01)
                continue
            n += 1
            if logw and n > a.skip and len(prof) > LAST_BIN:
                logw.writerow([LABELS[a.label]] + [int(v) for v in prof[FIRST_BIN:LAST_BIN + 1]])
                saved += 1
            db = np.full(nb, np.nan)
            m = min(nb, len(prof))
            db[:m] = to_db(prof[:m])
            avg_buf.append(db)
            if not logw or n > a.skip:
                all_frames.append(db)
            hist = np.roll(hist, -1, axis=0); hist[-1] = db
            if n % 3:
                continue
            avg = np.nanmean(np.array(avg_buf), axis=0)
            live_line.set_ydata(db); avg_line.set_ydata(avg)
            lo = np.nanmin([np.nanmin(avg)] + [np.nanmin(r[1]) for r in refs]) - 3
            hi = np.nanmax([np.nanmax(db)] + [np.nanmax(r[1]) for r in refs]) + 3
            ax.set_ylim(lo, hi)
            peak_txt.set_text("ground " + peak_text(xb, avg))
            for bars, ref_w in bar_sets:
                d = avg[wb] - ref_w
                for bb, v in zip(bars, d):
                    bb.set_height(0 if np.isnan(v) else v)
            img.set_data(hist); img.set_clim(np.nanpercentile(hist, 5), np.nanpercentile(hist, 99))
            rec = f"RECORDING {a.label.upper()}: {saved} frames saved   " if logw else ""
            title.set_text(f"{rec}frame {n}   ({time.time() - t0:.0f} s)")
            title.set_color("#c0392b" if logw else "#111")
            fig.canvas.draw_idle()
            plt.pause(0.001)
    except KeyboardInterrupt:
        pass
    if logf:
        logf.close()
        print(f"Saved {saved} frames to {log_path}")
    if all_frames:
        if logf:
            stem = os.path.splitext(log_path)[0]
            heading = f"{a.label.upper()}  {os.path.basename(stem)}"
        else:
            os.makedirs("bin_views", exist_ok=True)
            stem = os.path.join("bin_views", f"view_{time.strftime('%Y-%m-%d_%H%M%S')}")
            heading = os.path.basename(stem)
        save_summary(all_frames, refs, stem + "_bins.png", stem + "_allbins.npz", heading)
    print("Stopped.")


if __name__ == "__main__":
    main()
