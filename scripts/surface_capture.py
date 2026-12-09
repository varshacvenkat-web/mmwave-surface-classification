# -*- coding: utf-8 -*-
r"""
IWRL6432 Surface Classification Data Capture  ->  CSV for Edge AI Studio
(one row per frame: classification label first, then one column per range bin)

FORMAT (what Edge AI Studio Model Composer expects)
    classification, bin_6, bin_7, ..., bin_30
    - 'classification' MUST be the first column (the loader reads the label
      from column 1 and the bins from column 2 to the last column).
    - Only bins 6-30 are saved by default: the bins TI's firmware feeds the
      model, and inside the range the Grass preset accepts (6-31).
    Labels: sidewalk = 0, road = 1 (set automatically from --label).
    Import one file per surface: run combine at the end, or import each file
    (Model Composer may only read one file per class folder; see COMBINE below).

QUICK START (new mount angle -> its own folder, data_angle2)
    python surface_capture.py --label sidewalk --spot library --seconds 90 --outdir data_angle2
    python surface_capture.py --label road --spot lot_b --seconds 90 --outdir data_angle2
    python surface_capture.py --label road --spot fuller --seconds 90 --outdir data_angle2 --test
    (keep old-angle recordings out of training: only upload data_angle2 to Drive)

Records range profiles from TI's SURFACE CLASSIFICATION firmware
(surface_classification_demo_SDK5502-GRASS-NOT) to collect labeled training
data (e.g. sidewalk vs road) for Edge AI Studio. Recording with the same
firmware the model will run on means the chirp settings and range bins match.

===============================================================================
ONE-TIME SETUP
 1. Install the serial library (in a terminal):
        pip install pyserial
 2. Flash the surface classification firmware (same .appimage as the grass demo):
        surface_classification_ML_flow_pytorch\prebuilt_binaries\
            surface_classification_demo_SDK5502-GRASS-NOT.Debug.appimage
    (your own sidewalk/road build works too: it sends the same range profiles)
    then switch back to functional mode (S1 slider 1 ON).
 3. Find your COM port: Device Manager -> Ports ->
    "XDS110 Class Application/User UART". Default below is COM9; if yours is
    different, add  --port COMx  to every command.
 4. Close anything else using the port (visualizers, surface_viewer.py).
    Only one program can use it at a time.

No .cfg file is needed. This firmware configures itself on power-up/reset.

===============================================================================
EVERY RECORDING (one trial = one surface)
 1. Mount the board exactly the way it will be used for testing: same height,
    same angle, every recording. Write both down. Pull the wagon at a normal
    walking pace over ONE surface for the whole recording.
 2. Run (from this folder):
        python surface_capture.py --label sidewalk --seconds 45
        python surface_capture.py --label road --seconds 45
    You should see:
        Using range profile TLV type 302
        128 range bins per frame
        Recorded N frames | ... | dropped 0
 3. It stops on its own after --seconds. To stop early (file is saved cleanly):
        - Ctrl+C in the same terminal, OR
        - in a second terminal, from this folder:
              python surface_capture.py --stop
 4. Move to a NEW spot and record again (a few meters at least; ideally a
    different stretch). Aim for 10-20 trials of 45-60 s per class, at
    different spots, times, dry/wet, smooth/cracked. Keep classes about equal.
    Name each spot with --spot so you know where every file came from.
 5. Record 2 spots per class with --test. Those go into data/test/ and are
    kept OUT of the training files, so you can check the model on places it
    has never seen.
 6. If the port stops responding, press RESET_SW and run again.

===============================================================================
WHAT THE MODEL USES (from surface.h / surface.c in TI's example)
    Range bins 6 to 30  (RANGEBIN_START 6, NUM_RANGEBINS_TO_ENQUEUE 25)
    5 consecutive frames per prediction  (NUM_FRAMES_OF_DATA 5)
    -> in Edge AI Studio, use First Range Bin 6, Last Range Bin 30, Window Size 5.
    By default only bin_6 ... bin_30 are saved (ready to import).
    --all-bins saves bin_0 ... bin_127 for experiments (won't import with the
    Grass preset as-is).

===============================================================================
OPTIONS
    --label NAME        sidewalk or road (lowercase is applied automatically)
    --spot NAME         where you recorded, added to the file name (e.g. library)
    --test              save into <outdir>/test/ (held-out test spots)
    --skip 10           ignore the first 10 frames while the radar settles
    --seconds 45        stop automatically after 45 s
    --frames 450        stop automatically after 450 frames (~45 s at 10 fps)
    --outdir data/road  save into a specific folder (e.g. one per class)
    --class N           override the numeric label (default: sidewalk=0, road=1)
    --all-bins          save all 128 bins instead of 6-30
    --meta              add frame, time_s and chip_prob columns AFTER the bins
                        (for your own analysis; remove them before importing)
    --combine           don't record; merge every CSV in --outdir into one file
                        per surface (<label>_<date>_all.csv) for import, and the
                        test/ folder into test/<label>_<date>_test.csv. Prints
                        how many recordings/rows each surface has.
    --db                save 10*log10(value) instead of raw values. Default is
                        RAW, because TI's firmware feeds raw values to the model,
                        so training data must be raw too.
    --port COM5         different COM port
    --stop              stop a running recording from another terminal

OUTPUT
    data/<label>_<YYYY-MM-DD>_<HHMMSS>[_<spot>].csv
        e.g. data/sidewalk_2026-11-01_153300_library.csv
    with --test: data/test/<label>_...csv
    Values are RAW (hundreds to tens of thousands), like TI's own dataset.
        header: classification, bin_6 ... bin_30     (default)
        with --all-bins: classification, bin_0 ... bin_127
        with --meta: ..., frame, time_s, chip_prob at the end
    One row per radar frame (~10 frames/s).

COMBINE (after recording, before importing):
        python surface_capture.py --combine
    -> data/sidewalk_<today>_all.csv and data/road_<today>_all.csv. Import those two.
    -> data/test/sidewalk_<today>_test.csv and road_<today>_test.csv (don't train on these).
    (Files whose units differ from the first file of a surface are skipped, so dB
     and raw never get mixed.)
    For TI's training notebook, use prep_for_ti_notebook.py instead of --combine.

LABELING: the label comes from --label. Every row in sidewalk_*.csv is sidewalk.
    Don't cross between surfaces during one recording. Delete the first/last
    rows if they caught you setting the board down or picking it up.

===============================================================================
TROUBLESHOOTING
    "could not open port"     another program has the port, or wrong --port.
    Stuck on "Waiting for range profile... TLV types seen: []"
                              no data at all: wrong firmware, not in functional
                              mode, or needs RESET_SW.
    TLV types seen: [1031] only
                              this firmware build doesn't send range profiles.
    Dropped count keeps rising
                              close other programs using the port.
"""

#python surface_capture.py --label sidewalk --seconds 45
#python surface_capture.py --label road --seconds 45

import argparse
import csv
import math
import os
import struct
import time

DEFAULT_PORT = "COM9"
DEFAULT_BAUD = 115200
RANGE_TLV_TYPES = (302, 2, 303)       # 302 = range profile (major) from this firmware
TLV_SURFACE = 1031                    # chip's own classification result
MODEL_BIN_START = 6                   # RANGEBIN_START in surface.h
MODEL_NUM_BINS = 25                   # NUM_RANGEBINS_TO_ENQUEUE in surface.h
LABELS = {"sidewalk": 0, "road": 1}   # keep these the same for the whole team

MAGIC = b"\x02\x01\x04\x03\x06\x05\x08\x07"
HEADER_LEN = 40
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPT_NAME = os.path.basename(__file__)
STOP_FILE = os.path.join(SCRIPT_DIR, "surface_capture.stop")


def parse_args():
    p = argparse.ArgumentParser(description="Record range profiles from TI's surface classification firmware to CSV.")
    p.add_argument("--stop", action="store_true", help="stop a running recording and exit")
    p.add_argument("--label", default="unlabeled", help="class name, used in the file name (e.g. sidewalk, road)")
    p.add_argument("--port", default=DEFAULT_PORT, help=f"COM port (default {DEFAULT_PORT})")
    p.add_argument("--baud", type=int, default=DEFAULT_BAUD, help=f"baud rate (default {DEFAULT_BAUD})")
    p.add_argument("--frames", type=int, default=None, help="stop after this many recorded frames")
    p.add_argument("--seconds", type=float, default=None, help="stop after this many seconds")
    p.add_argument("--class", dest="cls", type=int, default=None,
                   help="numeric label (default from --label: sidewalk=0, road=1)")
    p.add_argument("--all-bins", action="store_true", help="save all bins instead of 6-30")
    p.add_argument("--meta", action="store_true", help="add frame, time_s, chip_prob columns at the end")
    p.add_argument("--combine", action="store_true", help="merge CSVs in --outdir into <label>_<date>_all.csv")
    p.add_argument("--db", action="store_true", help="save dB instead of raw values (default raw, what the firmware uses)")
    p.add_argument("--outdir", default="data", help="output folder (default: data)")
    p.add_argument("--spot", default=None, help="where you recorded, added to the file name")
    p.add_argument("--test", action="store_true", help="save into <outdir>/test/ (held-out spots)")
    p.add_argument("--skip", type=int, default=10, help="ignore the first N frames (default 10)")
    return p.parse_args()


def parse_frames(buf):
    """Pull complete frames out of buf. Returns [(frame_num, {tlv_type: payload_bytes})]."""
    results = []
    while True:
        i = buf.find(MAGIC)
        if i < 0:
            if len(buf) > 262144:
                del buf[:-8]
            break
        if len(buf) < i + HEADER_LEN:
            break
        _ver, total_len, _plat, frame_num, _t, _nobj, num_tlv, _sub = struct.unpack(
            "<8I", buf[i + 8:i + HEADER_LEN])
        if total_len < HEADER_LEN or total_len > 500000:
            del buf[:i + 8]          # bad header, resync
            continue
        if len(buf) < i + total_len:
            break                    # rest of the frame hasn't arrived yet
        frame = bytes(buf[i:i + total_len])
        del buf[:i + total_len]

        tlvs, off = {}, HEADER_LEN
        for _ in range(num_tlv):
            if off + 8 > len(frame):
                break
            t, length = struct.unpack("<2I", frame[off:off + 8])
            tlvs[t] = frame[off + 8:off + 8 + length]
            off += 8 + length
        results.append((frame_num, tlvs))
    return results


def decode_bins(payload, use_db):
    n = len(payload) // 4
    vals = struct.unpack(f"<{n}I", payload[:n * 4])
    if use_db:
        return [round(10.0 * math.log10(v), 3) if v > 0 else 0.0 for v in vals]
    return list(vals)


def decode_prob(payload):
    if payload is None or len(payload) < 8:
        return ""
    if len(payload) >= 16:
        # edgeai firmware: 4 floats (type, threshold, classified, probability)
        prob = struct.unpack("<4f", payload[:16])[3]
    else:
        # pytorch-flow firmware (the prebuilt grass demo): uint32 type + float probability
        _surface_type, prob = struct.unpack("<If", payload[:8])
    return round(prob, 4)


def combine(outdir, suffix="all"):
    """Merge every <label>_*.csv in outdir into one <label>_<today>_<suffix>.csv per label."""
    import glob
    groups = {}
    for path in sorted(glob.glob(os.path.join(outdir, "*.csv"))):
        name = os.path.basename(path)
        if name.endswith("_all.csv") or name.endswith("_test.csv"):
            continue
        label = name.split("_")[0].lower()
        with open(path, newline="") as f:
            rows = [r for r in csv.reader(f) if r]
        if len(rows) < 2:
            continue
        header = rows[0]
        if header[0] != "classification":
            print(f"skip  {name}  (first column isn't 'classification'; recorded with an older version)")
            continue
        try:
            is_db = max(float(v) for v in rows[1][1:]) < 200
        except ValueError:
            is_db = False
        if "frame" in header:
            print(f"skip  {name}  (has --meta columns; re-record without --meta)")
            continue
        g = groups.setdefault(label, {"header": header, "rows": [], "files": 0, "db": is_db})
        if is_db != g["db"]:
            print(f"skip  {name}  ({'dB' if is_db else 'raw'} values; other {label} files are {'dB' if g['db'] else 'raw'})")
            continue
        if header != g["header"]:
            print(f"skip  {name}  (different bins from other {label} files)")
            continue
        g["rows"].extend(rows[1:])
        g["files"] += 1
        print(f"read  {name}  {len(rows) - 1} rows")
    for label, g in groups.items():
        out = os.path.join(outdir, f"{label}_{time.strftime('%Y-%m-%d')}_{suffix}.csv")
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(g["header"])
            w.writerows(g["rows"])
        print(f"wrote {out}  {len(g['rows'])} rows")
    if not groups:
        print(f"No CSVs to combine in {os.path.abspath(outdir)}")
        return
    print(f"\nSummary ({suffix}):")
    for label, g in sorted(groups.items()):
        print(f"  {label:10s} {g['files']:3d} recordings  {len(g['rows']):6d} rows")
    counts = [len(g["rows"]) for g in groups.values()]
    if len(counts) > 1 and max(counts) > 1.5 * min(counts):
        print("  Classes are unbalanced: record more of the smaller one.")


def main():
    args = parse_args()

    if args.stop:
        open(STOP_FILE, "w").close()
        print("Stop signal sent. The recorder will finish the file and close the port.")
        return

    if args.combine:
        combine(args.outdir, "all")
        test_dir = os.path.join(args.outdir, "test")
        if os.path.isdir(test_dir):
            print()
            combine(test_dir, "test")
        return

    args.label = args.label.lower()
    if "_" in args.label:
        print("Labels can't contain '_'. Use sidewalk or road.")
        return
    cls = args.cls if args.cls is not None else LABELS.get(args.label)
    if cls is None:
        print(f"Unknown label '{args.label}'. Use --label sidewalk / road, or give --class N.")
        return

    import serial

    if os.path.exists(STOP_FILE):
        os.remove(STOP_FILE)
    save_dir = os.path.join(args.outdir, "test") if args.test else args.outdir
    os.makedirs(save_dir, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d_%H%M%S")
    spot = ("_" + "".join(c if c.isalnum() else "-" for c in args.spot)) if args.spot else ""
    out_path = os.path.join(save_dir, f"{args.label}_{stamp}{spot}.csv")

    try:
        ser = serial.Serial(args.port, args.baud, timeout=0)
    except serial.SerialException as e:
        print(f"Could not open {args.port}: {e}")
        print("Close other programs using the port, or check --port (COM9 on Varsha's laptop).")
        return
    ser.reset_input_buffer()
    print(f"Recording '{args.label}' (classification = {cls}){' [TEST]' if args.test else ''} "
          f"from {args.port}  ->  {out_path}")
    print(f"Stop with Ctrl+C, or from another terminal: python {SCRIPT_NAME} --stop")

    buf = bytearray()
    f = writer = None
    n_bins = None
    lo, hi = 0, None              # slice of bins to save
    chosen_tlv = None
    recorded = frames_total = 0
    first_frame_num = last_frame_num = None
    seen_types = set()
    start = time.time()
    last_status = 0.0
    warned = False
    skipped = 0

    try:
        while True:
            if os.path.exists(STOP_FILE):
                print("\nStop signal received.")
                break
            if args.seconds is not None and time.time() - start >= args.seconds:
                break
            if args.frames is not None and recorded >= args.frames:
                break

            n = ser.in_waiting
            if n:
                buf += ser.read(n)
            else:
                time.sleep(0.002)

            for frame_num, tlvs in parse_frames(buf):
                frames_total += 1
                seen_types.update(tlvs.keys())

                if chosen_tlv is None:
                    for t in RANGE_TLV_TYPES:
                        if t in tlvs:
                            chosen_tlv = t
                            print(f"\nUsing range profile TLV type {t}")
                            break
                if chosen_tlv is None or chosen_tlv not in tlvs:
                    continue

                if skipped < args.skip:                 # let the radar settle
                    skipped += 1
                    continue

                bins = decode_bins(tlvs[chosen_tlv], args.db)

                if writer is None:                      # first frame sets up the file
                    n_bins = len(bins)
                    if args.all_bins:
                        lo, hi = 0, n_bins
                    else:
                        lo, hi = MODEL_BIN_START, MODEL_BIN_START + MODEL_NUM_BINS
                        if hi > n_bins:
                            print(f"Only {n_bins} bins; can't take bins {lo}-{hi - 1}. Saving all bins.")
                            lo, hi = 0, n_bins
                    f = open(out_path, "w", newline="")
                    writer = csv.writer(f)
                    header = ["classification"] + [f"bin_{k}" for k in range(lo, hi)]
                    if args.meta:
                        header += ["frame", "time_s", "chip_prob"]
                    writer.writerow(header)
                    first_frame_num = frame_num
                    print(f"{n_bins} range bins per frame; saving bin_{lo} to bin_{hi - 1}")

                if len(bins) != n_bins:
                    print(f"\nSkipping frame {frame_num}: {len(bins)} bins (expected {n_bins})")
                    continue

                row = [cls] + bins[lo:hi]
                if args.meta:
                    row += [frame_num, round(time.time() - start, 3), decode_prob(tlvs.get(TLV_SURFACE))]
                writer.writerow(row)
                recorded += 1
                last_frame_num = frame_num

            now = time.time()
            if now - last_status > 1.0:
                last_status = now
                if writer is None:
                    print(f"\rWaiting for range profile... frames received: {frames_total}, "
                          f"TLV types seen: {sorted(seen_types)}   ", end="")
                    if frames_total > 20 and not warned:
                        warned = True
                        print("\n  Frames are arriving but none contain a range profile (302/2/303)."
                              "\n  This firmware build isn't sending it.")
                else:
                    dropped = max(0, (last_frame_num - first_frame_num + 1) - recorded)
                    print(f"\rRecorded {recorded} frames  |  {now - start:5.1f} s  |  dropped {dropped}   ", end="")
                    f.flush()
    except KeyboardInterrupt:
        print("\nCtrl+C received.")
    finally:
        ser.close()
        if f:
            f.close()
        if os.path.exists(STOP_FILE):
            os.remove(STOP_FILE)
        if recorded:
            print(f"\nSaved {recorded} frames x {hi - lo} bins to {out_path}")
        else:
            print("\nNo range profiles recorded; no file written.")
            if seen_types:
                print(f"TLV types seen: {sorted(seen_types)}")


if __name__ == "__main__":
    main()