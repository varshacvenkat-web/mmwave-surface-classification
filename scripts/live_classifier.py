# -*- coding: utf-8 -*-
r"""
Live SIDEWALK vs ROAD classifier (runs your trained model on the laptop)

The radar keeps running TI's GRASS-NOT firmware and streams range profiles.
This script feeds them to YOUR trained model (my_Linear_model.onnx from the
training notebook) and shows SIDEWALK or ROAD live, big on screen.

It builds the model input exactly like the training notebook:
    range bins 6-30 (25 bins) x last 5 frames = 125 raw numbers.

SETUP (one time, in the VS Code terminal)
    pip install onnxruntime pyserial matplotlib numpy
    Download my_Linear_model.onnx from Google Drive
    (training_data\model\) into the same folder as this script.

RUN (board in functional mode, RESET_SW pressed, no other program on the port)
    cd "C:\Users\mcity\radar capture"
    python live_classifier.py --port COM9

    Click the window and press q to quit.

TRY IT WITHOUT THE RADAR (replays a recording through the model)
    python live_classifier.py --replay data\road_2026-11-01_163000_road1.csv

MEASURE ACCURACY LIVE (press keys to tell it the real surface)
    python live_classifier.py --port COM9 --onchip
    It first asks in the terminal which surface you're on (type s or r, Enter).
    Then in the window click SIDEWALK / ROAD / NOT SURE whenever the surface
    changes (or press s / r / u). Do NOT restart the script between surfaces.
    Click STOP (or press q) at the end.
    When you quit it saves deploy_test_<time>.csv and deploy_test_<time>_report.png:
    a timeline (model vs what you pressed), a confusion matrix and accuracy bars.
    Frames in the first second after each key press are not counted (--grace),
    so a slightly late key press doesn't count as a mistake.

    Redraw a report from a saved log:   python live_classifier.py --report deploy_test_xxx.csv

AFTER FLASHING YOUR MODEL ONTO THE RADAR (shows what the RADAR decides)
    python live_classifier.py --port COM9 --onchip
    No .onnx needed: it reads the radar's own result (TLV 1031).

OPTIONS
    --model my_Linear_model.onnx   model file (default: next to this script)
    --smooth 10                    average the last N predictions (steadier display)
    --grace 10                     frames ignored after each s/r key press (~1 s)
    --log name.csv                 log file name (default deploy_test_<time>.csv)
    --truth road                   start already marked as road (or sidewalk)
    --port COM9 / --baud 115200
"""

import argparse
import csv
import math
import os
import struct
import sys
import time
from collections import deque

import numpy as np

MAGIC = b"\x02\x01\x04\x03\x06\x05\x08\x07"
HEADER_LEN = 40
RANGE_TLVS = (302, 2, 303)
FIRST_BIN, NUM_BINS, WINDOW = 6, 25, 5          # must match the training notebook
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    p = argparse.ArgumentParser(description="Live sidewalk vs road classifier")
    p.add_argument("--port", default="COM9")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--model", default=os.path.join(SCRIPT_DIR, "my_Linear_model.onnx"))
    p.add_argument("--smooth", type=int, default=10, help="average the last N predictions")
    p.add_argument("--replay", default=None, help="CSV recording to replay instead of the radar")
    p.add_argument("--no-gui", action="store_true", help="print only, no window")
    p.add_argument("--truth", choices=["sidewalk", "road"], default=None,
                   help="the surface you're actually on: prints accuracy when you stop")
    p.add_argument("--log", default=None, help="save every prediction to this CSV (default deploy_test_<time>.csv)")
    p.add_argument("--grace", type=int, default=10, help="frames not counted after each s/r key press")
    p.add_argument("--report", default=None, help="only redraw the accuracy report from a saved log CSV")
    p.add_argument("--onchip", action="store_true",
                   help="show the radar's own model output (TLV 1031) instead of running the .onnx here")
    return p.parse_args()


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


TLV_SURFACE = 1031


EVENTS = []          # (time, text) of every dropout / reconnect, summarised at the end


def note(msg):
    stamp = time.strftime("%H:%M:%S")
    EVENTS.append((stamp, msg))
    print(f"[{stamp}] {msg}")


def serial_chunks(port, baud):
    """Yield raw bytes from the radar (b"" when nothing new). Prints a status line every 2 s
    and reconnects by itself if the USB connection drops."""
    import serial

    def open_port(first):
        while True:
            try:
                s = serial.Serial(port, baud, timeout=0)
                s.reset_input_buffer()
                return s
            except (serial.SerialException, OSError) as e:
                if first:
                    sys.exit(f"Could not open {port}: {e}\nClose other programs using the port, or check --port.")
                time.sleep(1.0)

    ser = open_port(True)
    last_byte = last_status = time.time()
    nbytes = 0
    try:
        while True:
            try:
                n = ser.in_waiting
                data = ser.read(n) if n else b""
            except (serial.SerialException, OSError):
                note(f"USB DISCONNECTED ({port} vanished). Check the cable. Reconnecting...")
                try:
                    ser.close()
                except Exception:
                    pass
                ser = open_port(False)
                note("USB reconnected. If no data follows, press RESET_SW on the radar.")
                last_byte = last_status = time.time()
                continue
            now = time.time()
            if data:
                if now - last_byte > 2:
                    note(f"radar data is back after {now - last_byte:.0f} s of silence")
                last_byte = now
                nbytes += len(data)
            else:
                time.sleep(0.002)
            if now - last_status >= 2:
                if now - last_byte > 2:
                    msg = (f"NO DATA from the radar for {now - last_byte:.0f} s (USB still connected). "
                           "The radar stopped sending: press RESET_SW (switch 1 up).")
                    if not EVENTS or "NO DATA" not in EVENTS[-1][1]:
                        note(msg)
                    else:
                        print(f"[{time.strftime('%H:%M:%S')}] {msg}")
                last_status = now
            yield data
    finally:
        ser.close()


LAST_PROFILE = None   # raw bins 6-30 from the same frame as the radar's last result (TLV 302)


def radar_onchip_probs(port, baud):
    """Yield the radar's own model output (0-1) from TLV 1031, one per frame (None while waiting)."""
    buf, last_frame, last_yield_none = bytearray(), time.time(), time.time()
    for data in serial_chunks(port, baud):
        buf += data
        got = False
        for _f, tlvs in parse_frames(buf):
            p = tlvs.get(TLV_SURFACE)
            if p is not None and len(p) >= 8:
                global LAST_PROFILE
                rp = next((tlvs[t] for t in RANGE_TLVS if t in tlvs), None)
                LAST_PROFILE = None
                if rp is not None:
                    vals = struct.unpack(f"<{len(rp) // 4}I", rp[:len(rp) // 4 * 4])
                    if len(vals) > FIRST_BIN + NUM_BINS - 1:
                        LAST_PROFILE = list(vals[FIRST_BIN:FIRST_BIN + NUM_BINS])
                got = True
                last_frame = time.time()
                yield float(struct.unpack("<If", p[:8])[1])
        now = time.time()
        if not got and now - last_frame > 2 and now - last_yield_none > 0.5:
            last_yield_none = now
            yield None                      # keeps the window responsive while waiting


def radar_profiles(port, baud):
    """Yield one list of raw bin values (bins 6-30) per radar frame (None while waiting)."""
    buf, rtype, last_frame, last_yield_none = bytearray(), None, time.time(), time.time()
    for data in serial_chunks(port, baud):
        buf += data
        got = False
        for _f, tlvs in parse_frames(buf):
            if rtype is None:
                rtype = next((t for t in RANGE_TLVS if t in tlvs), None)
            if rtype in tlvs:
                p = tlvs[rtype]
                vals = struct.unpack(f"<{len(p) // 4}I", p[:len(p) // 4 * 4])
                if len(vals) > FIRST_BIN + NUM_BINS - 1:
                    got = True
                    last_frame = time.time()
                    yield list(vals[FIRST_BIN:FIRST_BIN + NUM_BINS])
        now = time.time()
        if not got and now - last_frame > 2 and now - last_yield_none > 0.5:
            last_yield_none = now
            yield None


def replay_profiles(path):
    """Yield bins 6-30 from a surface_capture.py CSV (raw or dB), ~10 frames/s."""
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    header = rows[0]
    def bn(h):
        d = "".join(c for c in h if c.isdigit())
        return int(d) if d else None
    cols = [i for i, h in enumerate(header)
            if h.lower().startswith("bin") and bn(h) is not None and FIRST_BIN <= bn(h) < FIRST_BIN + NUM_BINS]
    if len(cols) != NUM_BINS:
        sys.exit(f"{path} needs bins {FIRST_BIN}-{FIRST_BIN + NUM_BINS - 1}")
    is_db = max(float(rows[1][i]) for i in cols) < 200
    for r in rows[1:]:
        vals = [float(r[i]) for i in cols]
        if is_db:
            vals = [10 ** (v / 10) for v in vals]
        yield vals
        time.sleep(0.1)


def make_report(log_path, smooth_n=10):
    """Read a deploy_test log and save <log>_report.png. Returns a text summary."""
    import matplotlib
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(log_path, newline="")))
    if not rows:
        return "Log is empty."
    t = np.array([float(r["time_s"]) for r in rows])
    pf = np.array([float(r["p_road_frame"]) for r in rows])
    pa = np.array([float(r["p_road_avg"]) for r in rows])
    truth = np.array([r["truth"] for r in rows])
    counted = np.array([r.get("counted", "1") == "1" for r in rows]) & np.isin(truth, ["road", "sidewalk"])
    y = truth == "road"
    xlabel = "time (s)"
    if len(t) > 1 and t[-1] - t[0] < 1:      # timestamps too close together: plot by frame number
        t, xlabel = np.arange(len(t), dtype=float), "frame"

    def acc(mask, pred):
        return (pred[mask] == y[mask]).mean() * 100 if mask.sum() else float("nan")
    m_s, m_r = counted & (truth == "sidewalk"), counted & (truth == "road")
    res = {
        "sidewalk": (acc(m_s, pf > 0.5), acc(m_s, pa > 0.5), int(m_s.sum())),
        "road": (acc(m_r, pf > 0.5), acc(m_r, pa > 0.5), int(m_r.sum())),
        "overall": (acc(counted, pf > 0.5), acc(counted, pa > 0.5), int(counted.sum())),
    }
    cm = np.zeros((2, 2), int)          # rows = truth (sidewalk, road), cols = predicted (smoothed)
    for tt, pp in zip(y[counted], (pa > 0.5)[counted]):
        cm[int(tt), int(pp)] += 1

    fig = plt.figure(figsize=(13, 8.5))
    fig.suptitle(f"Deployment accuracy test: {os.path.basename(log_path)}", fontsize=14, weight="bold")
    ax = fig.add_axes([0.06, 0.55, 0.9, 0.35])
    colors = {"road": "#f5c6c0", "sidewalk": "#c6dbf5"}
    start = 0
    for k in range(1, len(t) + 1):
        if k == len(t) or truth[k] != truth[start]:
            if truth[start] in colors:
                ax.axvspan(t[start], t[k - 1], color=colors[truth[start]], lw=0)
            start = k
    ax.plot(t, pf, color="#999", lw=0.8, label="model, single frame")
    ax.plot(t, pa, color="#222", lw=2, label=f"model, smoothed (last {smooth_n})")
    ax.axhline(0.5, color="#666", ls="--", lw=1)
    ax.set_ylim(-0.02, 1.02); ax.set_xlim(t[0], t[-1])
    ax.set_xlabel(xlabel); ax.set_ylabel("p(road)")
    ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0 sidewalk", "0.5", "1 road"])
    from matplotlib.patches import Patch
    h, l = ax.get_legend_handles_labels()
    h += [Patch(color=colors["sidewalk"]), Patch(color=colors["road"])]
    l += ["you pressed: sidewalk", "you pressed: road"]
    ax.legend(h, l, loc="upper left", fontsize=8.5, ncol=2)
    ax.set_title("Model output over time; background = the real surface you marked", loc="left")

    ax2 = fig.add_axes([0.07, 0.07, 0.3, 0.36])
    ax2.imshow(cm, cmap="Blues")
    for a_ in range(2):
        for b_ in range(2):
            ax2.text(b_, a_, str(cm[a_, b_]), ha="center", va="center", fontsize=16,
                     color="white" if cm[a_, b_] > cm.max() / 2 else "black")
    ax2.set_xticks([0, 1]); ax2.set_xticklabels(["sidewalk", "road"])
    ax2.set_yticks([0, 1]); ax2.set_yticklabels(["sidewalk", "road"])
    ax2.set_xlabel("model said (smoothed)"); ax2.set_ylabel("real surface")
    ax2.set_title("Confusion matrix (frames)", loc="left")

    ax3 = fig.add_axes([0.5, 0.07, 0.46, 0.36])
    names = ["sidewalk", "road", "overall"]
    xs = np.arange(3)
    raw = [res[k][0] for k in names]; sm = [res[k][1] for k in names]
    b1 = ax3.bar(xs - 0.18, np.nan_to_num(raw), 0.36, color="#bbb", label="single frame")
    b2 = ax3.bar(xs + 0.18, np.nan_to_num(sm), 0.36, color="#2e6fd8", label=f"smoothed (last {smooth_n})")
    for bars, vals in ((b1, raw), (b2, sm)):
        for bb, v in zip(bars, vals):
            ax3.text(bb.get_x() + bb.get_width() / 2, (0 if np.isnan(v) else v) + 1.5,
                     "n/a" if np.isnan(v) else f"{v:.0f}%", ha="center", fontsize=10)
    ax3.set_xticks(xs); ax3.set_xticklabels([f"{k}\n({res[k][2]} frames)" for k in names])
    ax3.set_ylim(0, 110); ax3.set_ylabel("% correct"); ax3.axhline(50, color="#c00", ls=":", lw=1)
    ax3.text(2.45, 51.5, "coin flip", color="#c00", fontsize=8, ha="right")
    ax3.legend(loc="lower right", fontsize=9); ax3.set_title("Accuracy", loc="left")
    out_png = os.path.splitext(log_path)[0] + "_report.png"
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)

    lines = [f"Report saved: {out_png}",
             f"{'':10s}{'single frame':>14s}{'smoothed':>12s}{'frames':>9s}"]
    for k in names:
        r0, r1, nn = res[k]
        f = lambda v: "   n/a" if np.isnan(v) else f"{v:5.1f}%"
        lines.append(f"{k:10s}{f(r0):>14s}{f(r1):>12s}{nn:>9d}")
    lines.append(f"Confusion (smoothed): sidewalk->sidewalk {cm[0,0]}, sidewalk->road {cm[0,1]}, "
                 f"road->sidewalk {cm[1,0]}, road->road {cm[1,1]}")
    return "\n".join(lines)


def main():
    a = parse_args()
    if a.report:
        print(make_report(a.report, a.smooth))
        return
    if a.onchip:
        print("Showing the RADAR's own result (TLV 1031). No model runs on the laptop.")
        sess = in_name = None
    else:
        try:
            import onnxruntime as ort
        except ImportError:
            sys.exit("Missing onnxruntime. Run:  pip install onnxruntime")
        if not os.path.exists(a.model):
            sys.exit(f"Model not found: {a.model}\nDownload my_Linear_model.onnx from Drive (training_data\\model) into this folder.")
        sess = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        print(f"Loaded {os.path.basename(a.model)} (input {sess.get_inputs()[0].shape})")

    frames = deque(maxlen=WINDOW)
    preds = deque(maxlen=max(1, a.smooth))
    if a.onchip:
        source = radar_onchip_probs(a.port, a.baud)
    elif a.replay:
        source = replay_profiles(a.replay)
    else:
        source = radar_profiles(a.port, a.baud)

    # what the user says the real surface is: "road", "sidewalk" or None (not counted)
    start_truth = a.truth
    if start_truth is None and not a.report:
        print("\n=== ACCURACY TEST ===")
        print("You do NOT need to restart when the surface changes:")
        print("just click the SIDEWALK / ROAD button (or press s / r) the moment it changes.\n")
        while True:
            ans = input("What surface is the wagon on RIGHT NOW?  s = sidewalk, r = road, u = not sure: ").strip().lower()
            if ans[:1] in ("s", "r", "u"):
                start_truth = {"s": "sidewalk", "r": "road", "u": None}[ans[:1]]
                break
            print("  please type s, r or u and press Enter")
        print(f"Starting on: {(start_truth or 'not sure').upper()}\n")
    state = {"quit": False, "truth": start_truth, "since_change": 10 ** 9}

    def set_truth(key):
        key = (key or "").lower()
        if key == "s":
            state["truth"], state["since_change"] = "sidewalk", 0
        elif key == "r":
            state["truth"], state["since_change"] = "road", 0
        elif key in ("u", " "):
            state["truth"], state["since_change"] = None, 0
        elif key == "q":
            state["quit"] = True
        else:
            return
        if key in ("s", "r", "u", " "):
            print(f"--> you marked: {(state['truth'] or 'unsure (not counted)').upper()}")

    gui = not a.no_gui
    if gui:
        import matplotlib.pyplot as plt
        for k in list(plt.rcParams):            # free the s / r / q keys from matplotlib's shortcuts
            if k.startswith("keymap."):
                plt.rcParams[k] = []
        plt.ion()
        fig = plt.figure(figsize=(8.5, 6.5))
        fig.canvas.manager.set_window_title("Sidewalk vs Road (live)")
        ax = fig.add_axes([0, 0.36, 1, 0.64]); ax.axis("off")
        ax.text(0.5, 0.96, "MODEL SAYS:", ha="center", va="center", fontsize=11, color="#666")
        label_txt = ax.text(0.5, 0.72, "waiting...", ha="center", va="center", fontsize=52, weight="bold")
        sub_txt = ax.text(0.5, 0.46, "", ha="center", va="center", fontsize=12, color="#444")
        truth_txt = ax.text(0.5, 0.25, "", ha="center", va="center", fontsize=14, weight="bold")
        ax.text(0.5, 0.06, "When the wagon moves onto a different surface, click the matching button below.",
                ha="center", va="center", fontsize=10, color="#666")
        bar_ax = fig.add_axes([0.1, 0.30, 0.8, 0.05])
        bar_ax.set_xlim(0, 1); bar_ax.set_yticks([])
        bar_ax.set_xticks([0, 0.5, 1]); bar_ax.set_xticklabels(["sidewalk", "0.5", "road"])
        bar_ax.axvline(0.5, color="#888", lw=1)
        bar = bar_ax.barh([0], [0], color="#888")[0]
        from matplotlib.widgets import Button
        fig.text(0.5, 0.215, "WE ARE ACTUALLY ON:", ha="center", fontsize=11, weight="bold")
        btns = []
        for x0, w, txt, key, col in ((0.04, 0.27, "SIDEWALK  (s)", "s", "#c6dbf5"),
                                     (0.33, 0.27, "ROAD  (r)", "r", "#f5c6c0"),
                                     (0.62, 0.17, "NOT SURE  (u)", "u", "#e5e5e5"),
                                     (0.81, 0.15, "STOP  (q)", "q", "#ddd")):
            b = Button(fig.add_axes([x0, 0.04, w, 0.13]), txt, color=col, hovercolor="#fff")
            b.label.set_fontsize(12); b.label.set_weight("bold")
            b.on_clicked(lambda _e, k=key: set_truth(k))
            btns.append(b)
        fig.canvas.mpl_connect("key_press_event", lambda e: set_truth(e.key))
        plt.show(block=False)
    else:
        try:
            import msvcrt                        # Windows: read keys from the terminal
        except ImportError:
            msvcrt = None
        print("Keys (in this terminal): s = sidewalk, r = road, u = unsure, q = quit")

    log_path = a.log or f"deploy_test_{time.strftime('%Y-%m-%d_%H%M%S')}.csv"
    logf = open(log_path, "w", newline="")
    logw = csv.writer(logf)
    logw.writerow(["time_s", "p_road_frame", "p_road_avg", "decision", "truth", "counted"])
    # every radar frame too (raw bins 6-30 + what you marked), to replay or retrain on later
    frames_path = os.path.splitext(log_path)[0] + "_frames.csv"
    framesf = open(frames_path, "w", newline="")
    framesw = csv.writer(framesf)
    framesw.writerow(["time_s", "truth", "counted", "p_road_frame"] + [f"bin_{b}" for b in range(FIRST_BIN, FIRST_BIN + NUM_BINS)])
    n_frames_saved = 0
    print(f"Logging to {log_path}")

    n = 0
    last_print = 0
    t0 = time.time()
    right = counted_n = 0
    try:
        for prof in source:
            if not gui and msvcrt is not None:
                while msvcrt.kbhit():
                    set_truth(msvcrt.getwch())
            if state["quit"] or (gui and not plt.fignum_exists(fig.number)):
                break
            if prof is None:
                if gui:
                    label_txt.set_text("NO DATA")
                    label_txt.set_color("#888888")
                    sub_txt.set_text("radar stopped sending: check the USB cable / press RESET_SW")
                    fig.canvas.draw_idle()
                    plt.pause(0.01)
                continue
            if a.onchip:
                p_road = prof                     # the radar already ran the model
            else:
                frames.append(prof)
                if len(frames) < WINDOW:
                    continue
                # same feature order as TI's notebook: for each bin, its 5 frames
                x = np.array(frames, dtype=np.float32).T.reshape(1, -1)
                p_road = float(sess.run(None, {in_name: x})[0].ravel()[0])
            preds.append(p_road)
            avg = sum(preds) / len(preds)
            road = avg > 0.5
            truth = state["truth"]
            state["since_change"] += 1
            counted = truth is not None and state["since_change"] > a.grace
            if counted:
                counted_n += 1
                right += (road == (truth == "road"))
            logw.writerow([round(time.time() - t0, 2), round(p_road, 4), round(avg, 4),
                           "road" if road else "sidewalk", truth or "", int(counted)])
            bins_now = LAST_PROFILE if a.onchip else frames[-1]
            if bins_now is not None:
                framesw.writerow([round(time.time() - t0, 2), truth or "", int(counted), round(p_road, 4)] + [int(v) for v in bins_now])
                n_frames_saved += 1
            n += 1
            now = time.time()
            if now - last_print > 0.5:
                last_print = now
                logf.flush()
                framesf.flush()
                acc_txt = f"  running accuracy {right / counted_n * 100:.0f}%" if counted_n else ""
                print(f"{'ROAD    ' if road else 'SIDEWALK'}  p(road)={avg:.2f}  (this frame {p_road:.2f})"
                      f"  marked={truth or '-'}{acc_txt}")
            if gui and n % 2 == 0:
                label_txt.set_text("ROAD" if road else "SIDEWALK")
                label_txt.set_color("#c0392b" if road else "#1e6fd8")
                sub_txt.set_text(f"road probability {avg:.2f}  (avg of last {len(preds)})")
                if truth:
                    ok = "" if not counted else ("  ✓" if road == (truth == "road") else "  ✗")
                    acc_txt = f"   |   accuracy so far {right / counted_n * 100:.0f}%" if counted_n else ""
                    truth_txt.set_text(f"Real surface: {truth.upper()}{ok}{acc_txt}")
                    truth_txt.set_color("#c0392b" if truth == "road" else "#1e6fd8")
                else:
                    truth_txt.set_text("Real surface: NOT SURE (not counted) - click SIDEWALK or ROAD")
                    truth_txt.set_color("#888")
                bar.set_width(avg); bar.set_color("#c0392b" if road else "#1e6fd8")
                fig.canvas.draw_idle()
                plt.pause(0.001)
    except KeyboardInterrupt:
        pass
    logf.close()
    framesf.close()
    print(f"\nSaved predictions to {log_path}")
    if n_frames_saved:
        print(f"Saved {n_frames_saved} raw radar frames to {frames_path}")
    else:
        print(f"(no raw range profiles came with the results, so {frames_path} has only its header)")
    if EVENTS:
        print("\nConnection problems during this run:")
        for t, m in EVENTS:
            print(f"  {t}  {m}")
    elif not a.replay:
        print("No dropouts: the radar sent data the whole time.")
    if counted_n:
        print(make_report(log_path, max(1, a.smooth)))
    else:
        print("No frames were marked (press s / r while running) - no accuracy report.")
    print("Stopped.")


if __name__ == "__main__":
    main()
