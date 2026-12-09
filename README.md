# Sidewalk vs. road classification on a TI IWRL6432 mmWave radar

Hand-off package from the Fall 2026 Mcity / GEKOT Robotics project team.

> **Brand new to this?** Start with **[docs/GETTING_STARTED.md](docs/GETTING_STARTED.md)**. It goes from an unopened radar box to live classification, step by step: software installs, first power-on, building, flashing, mounting, and your first accuracy test.

A TI **IWRL6432BOOST** 60 GHz radar, mounted on a wagon and pointed at the ground, tells **sidewalk from road live, on the radar chip itself**. A small neural network runs inside TI's surface-classification firmware, with no laptop in the loop. The laptop only displays and logs the results.

**Status (Dec 2026):** the whole pipeline works end to end: record, train, compile, flash, and classify on the chip. On a night neither model trained on (Dec 7), on-chip accuracy was:

| Mount angle | Sidewalk | Road | Notes |
|---|---|---|---|
| **27° from vertical** (TI's recommendation; model v2) | **98.3%** | **97.9%** | walking pace, ~14 min |
| 27° from vertical, **10 mph** (model v2) | 96.3% | 100% | ~4 min, one road stretch |
| 27° from horizontal (original mount; model v1) | 96.7% | 94.8% | walking pace, ~9 min |

All numbers use the smoothed output (average of the last 10 predictions), scored against labels typed in live by the operator. Most of the remaining errors fall in the few seconds around a surface change, when the operator's label lags the real boundary.

> **Angle convention.** Both mounts happen to be "27°", measured from different references. Always say which:
> **27° from vertical** = 63° from horizontal = TI's recommended mount (better).
> **27° from horizontal** = 63° from vertical = the team's first mount.

---

## Contents

1. [How the system works](#1-how-the-system-works)
2. [Repository map](#2-repository-map)
3. [Hardware and software setup](#3-hardware-and-software-setup)
4. [Quick start: run the existing model on the radar](#4-quick-start-run-the-existing-model-on-the-radar)
5. [Full workflow: record, train, compile, deploy, test](#5-full-workflow-record-train-compile-deploy-test)
6. [The two firmware bugs we fixed](#6-the-two-firmware-bugs-we-fixed)
7. [Results in detail](#7-results-in-detail)
8. [What we tried that did not work](#8-what-we-tried-that-did-not-work)
9. [Known issues and open questions](#9-known-issues-and-open-questions)
10. [Recommended next steps](#10-recommended-next-steps)
11. [Troubleshooting](#11-troubleshooting)

---

## 1. How the system works

```
TRAINING (laptop + Google Colab)                         DEPLOYMENT (on the radar)
Radar streams range profile (TLV 302) over USB           Firmware builds the same 125-value input
  -> scripts/surface_capture.py saves labelled CSVs        from rangeProfile[0] (fixed surface.c)
  -> training/sidewalk_road_training_colab.ipynb         -> compiled model (C code from TVM)
  -> my_Linear_model.onnx                                -> p(road) sent back as TLV 1031
  -> TI TVM compiles ONNX -> C (models/*/model/)         -> scripts/live_classifier.py --onchip
                                                            shows it and scores accuracy
```

**What the radar measures.** The IWRL6432 is an FMCW radar (57–64 GHz). Each chirp's echoes are turned into a **range profile**: echo strength at each distance. Distance comes from the beat frequency, and each range bin is about **4.7 cm**. The radar produces about **10 frames per second**.

**What the model sees.** It uses range bins **6–30** (25 bins, about 28 cm to 1.4 m along the beam) from the **last 5 frames** (about 0.5 s), which gives **125 numbers**. They are ordered bin by bin, oldest frame to newest: `index = bin * 5 + frame`. Values are raw counts (uint32) from the firmware's range profile.

**Why road and sidewalk differ.** At the radar's ~5 mm wavelength, asphalt is rough and scatters energy back toward the radar. Concrete is smoother and reflects more like a mirror, away from a tilted radar. So road returns a stronger echo, by up to about 4 dB, mostly in bins 7–20. The steeper mount (27° from vertical) makes this difference larger and spreads it over more bins.

**The model.** A small fully connected network, about 10.6k parameters (about 43 KB as float32):

```
input (125 raw counts) -> 10*log10(max(x,1))  [dB step, inside the model]
  -> BatchNorm -> Linear 125->64 -> ReLU
  -> BatchNorm -> Linear 64->32  -> ReLU
  -> BatchNorm -> Linear 32->1   -> sigmoid = p(road)       (> 0.5 = road)
```

Labels: **sidewalk = 0, road = 1**. Trained in PyTorch with Adam and binary cross-entropy for 150 epochs, keeping the epoch with the lowest validation loss. Exported to ONNX with input name **`input.1`**, then compiled to C with TI's TVM for the Cortex-M4F inside the radar.

---

## 2. Repository map

| Path | What it is |
|---|---|
| `docs/GETTING_STARTED.md` | **Start here if you're new:** full setup from an unopened board to a live accuracy test. |
| `firmware/surface.c` | **Fixed** model-input code for TI's surface-classification firmware. Drop it into the CCS project. See [section 6](#6-the-two-firmware-bugs-we-fixed). |
| `firmware/input_buffer_fix.patch` | Diff of the second firmware fix, the wrong input buffer. |
| `models/v2_27deg_from_vertical/` | **Recommended model.** `model/` = 5 C files for CCS; `my_Linear_model.onnx` = the same model for the laptop. |
| `models/v1_27deg_from_horizontal/` | First model, for the original mount. Same layout. |
| `training/sidewalk_road_training_colab.ipynb` | Colab notebook: loads recordings, trains, tests, exports the ONNX. |
| `training/compile_tvm.sh` | The exact TVM command and the include patch that turn the ONNX into CCS-ready C. |
| `scripts/surface_capture.py` | Record labelled range profiles to CSV (training data). |
| `scripts/range_bin_viewer.py` | Live per-bin view while recording, with comparison against older recordings. Can also record. |
| `scripts/live_classifier.py` | Live display and **deployment accuracy test**. `--onchip` scores the chip's own answers. |
| `scripts/bin_importance.py` | Which range bins separate the surfaces, and which ones the model relies on. |
| `data/data_angle2/` | Training data, **27° from vertical** (Nov 18): train files plus `val/` and `test/`. |
| `data/training_27deg_from_horizontal/` | Training data, **27° from horizontal** (Nov 1 and Nov 8). |
| `data/deployment_tests/` | Logs from the live on-chip tests (Nov 15, Dec 2, Dec 7). See `data/README.md`. |
| `results/charts/`, `results/slides/` | Final figures and the results and recommendation slides. |

---

## 3. Hardware and software setup

**Hardware**
- TI **IWRL6432BOOST** board and a micro-USB cable. Strap the cable down: a loose cable caused data dropouts in early tests.
- Mount: **27° from vertical**, about **18 cm above the ground**, on a wagon or cart. Keep people's legs out of the area the radar faces: anything within about 1.4 m along the beam ends up in the model's bins.
- Board switch **S1**:
  - Switch 1 **down** + press **RESET_SW** = flashing mode.
  - Switch 1 **up** + press **RESET_SW** = run mode.

**Software (Windows laptop)**
- **TI MMWAVE-L-SDK 5.5.x.** The firmware project builds against `MMWAVE_L_SDK_05_05_02_00`. We flashed with the visualizer from `MMWAVE_L_SDK_05_05_04_02`.
- **Code Composer Studio (CCS Theia)** with TI's surface-classification example project `surface_classification_xwrL64xx-SDK5520-GRASS-NOT` (TI's grass / not-grass example, which we repurposed). The radar configuration (chirps, frame rate) is TI's default for this example; we never changed it.
- **Python 3** with `pip install onnxruntime pyserial matplotlib numpy pandas`.
- **Google Colab** for training (free tier is enough).
- **TI TVM** (`tvmc`), for ONNX → C. We ran it in a Linux Python 3.10 virtual environment. See `training/compile_tvm.sh`.

**Not in this repo:** TI's SDK and the full CCS project, which are TI's code. Get them from TI. Only our modified `surface.c` and the model files are here.

---

## 4. Quick start: run the existing model on the radar

1. **Put in the fixed firmware file.** Copy `firmware/surface.c` into the CCS project folder (next to `main.c`, `dpc.c`, `motion_detect.c`), replacing TI's. Keep TI's `surface.h` next to it. Check that `surface.h` has `RANGEBIN_START 6`, `NUM_RANGEBINS_TO_ENQUEUE 25` and `NUM_FRAMES_OF_DATA 5`.
2. **Put in the model.** Close CCS. Copy the 5 files from `models/v2_27deg_from_vertical/model/` into the project's **`model`** folder, replacing what's there. Use the project's own `model` folder, **not** `Debug/model`, which CCS regenerates on every build.
3. **Build.** Open CCS → right-click the project → **Rebuild Project**.
4. **Flash.**
   - Set S1 switch 1 down and press RESET_SW.
   - Run `C:\ti\MMWAVE_L_SDK_05_05_04_02\tools\visualizer\visualizer.exe` → **Flash** → COM port (ours was COM9), 115200 → **XWRL6432** → **Custom Image**.
   - Pick `Debug\surface_classification.Debug.appimage` (**not** the `_auth` one) → Flash.
5. **Run.** Set S1 switch 1 up, press RESET_SW, and **close the visualizer**, which otherwise holds the COM port.
6. **Watch and score it.** Copy `models/v2_27deg_from_vertical/my_Linear_model.onnx` next to `scripts/live_classifier.py`, then:
   ```
   python live_classifier.py --onchip --port COM9
   ```
   - Pick the starting surface. While driving, press **s** / **r** (or click SIDEWALK / ROAD) the moment you cross onto a new surface. Press **q** to stop.
   - It saves `deploy_test_<time>.csv` (predictions), `_frames.csv` (every frame's 25 bins and the chip's answer) and `_report.png`.

---

## 5. Full workflow: record, train, compile, deploy, test

### 5.1 Record training data
- Board in run mode, with any firmware build. The recording scripts only use the range profile (TLV 302).
- One file per stretch of surface. Use many different spots: different roads, sidewalks and days matter more than total minutes.
  ```
  python surface_capture.py --label sidewalk --spot library --seconds 90 --outdir data_angle2
  python surface_capture.py --label road --spot lot_b --seconds 90 --outdir data_angle2
  ```
  `range_bin_viewer.py --record --label road --spot X --outdir data_angle2` does the same while showing every bin live.
- **Keep whole recordings together** when splitting. Put a couple of recordings per surface in `data_angle2/val/` and a couple in `data_angle2/test/`. Never split one recording across train and test: neighbouring frames are nearly identical, so a split like that gives inflated scores.
- **Even better, hold out a whole night** as the test set. See [section 9](#9-known-issues-and-open-questions).
- CSV format: `classification, bin_6 … bin_30`, one row per frame, raw counts, sidewalk = 0 and road = 1.

### 5.2 Train
- Upload the whole `data_angle2` folder (with `val/` and `test/`) to Google Drive.
- Open `training/sidewalk_road_training_colab.ipynb` in Colab → **Runtime → Run all**.
  - The first cell searches your Drive for a folder named `data_angle2`. Change `FOLDER_NAME` to use another folder.
- The notebook prints validation and test accuracy and saves `data_angle2/model/my_Linear_model.onnx` to Drive.
- Our v2 run: **100% sidewalk and 98% road** on the held-out test recordings, which were from the same night as training.

### 5.3 Compile ONNX → C
On Linux, with TI's TVM installed (see `training/compile_tvm.sh` for the full script):
```
tvmc compile --target="c" --target-c-mcpu=cortex-m4 --runtime=crt --executor=aot \
  --executor-aot-interface-api=c --executor-aot-unpacked-api=1 \
  --pass-config tir.disable_vectorize=1 --pass-config tir.usmp.enable=1 \
  --output-format=mlf -o model.tar my_Linear_model.onnx
```
- Then extract `model.tar`, take `codegen/host/src/default_lib0.c` and `default_lib1.c` and `codegen/host/include/tvmgen_default.h`, and replace the TVM runtime includes with `tvm_min.h`. The script does all of this.
- The model's input **must be named `input.1`**, because the firmware uses `inputs.input_1`. If the export renames it (we once got `onnx::Clip_0`), rename it before compiling.
- A model with the built-in dB step shows `logf` in `default_lib1.c` (in `fused_log_divide_multiply_add`). That's expected.

### 5.4 Deploy and test
Follow [section 4](#4-quick-start-run-the-existing-model-on-the-radar), steps 2–6.

To tell which model is in the project, check the size of `default_lib0.c`: **v1 = 173 KB, v2 = 165 KB**. Or search `default_lib1.c` for `log`: only v2 has it.

---

## 6. The two firmware bugs we fixed

Both are in `CreateFeatureVector()` in TI's `surface.c`, the code that builds the model's input on the chip. **Use `firmware/surface.c` from this repo.**

**Bug 1: frame window order (found in November).** TI's code shifted the 5-frame buffer by the wrong amount and wrote the newest frame at the wrong offset, past the end of the array. That scrambles the frames in time. Simulated on our recordings, it dropped road accuracy to 37.5%; with the fix, 99.5%.

**Bug 2: wrong input buffer (found Dec 2).** This was the big one.
- **What happened:** on the chip, the model called almost everything sidewalk (0–2% road), while the same model on the laptop, on the same frames, did much better.
- **Cause:** TI's code read `gMmwMssMCB.detMatrix[0].data[(bin + 6) * numDopplerBins]`. `detMatrix` is the **range × azimuth heatmap** (`numRangeBins × azimuthFftSize`, see `dpc.c`), and it was indexed with the wrong row length. So the model got single heatmap cells, sometimes from the wrong range, instead of the range profile it was trained on (TLV 302, `gMmwMssMCB.rangeProfile[0]`).
- **Fix:** read `gMmwMssMCB.rangeProfile[0][bin + 6]`, the exact buffer the firmware streams over USB as TLV 302. Training and deployment now see identical numbers.
- **Result:** on-chip road accuracy went from 0% (Dec 2) to 97.9% (Dec 7).

**Lesson for the next team:** whenever on-chip results look different from laptop results, first confirm the chip feeds the model exactly the same numbers you trained on. `live_classifier.py --onchip` saves both the chip's answer and the recorded range profile for every frame, so you can rerun the ONNX model on the same frames and compare.

---

## 7. Results in detail

**Offline (recorded data, before deployment)**

| Model | Test data | Sidewalk | Road |
|---|---|---|---|
| v2 (27° from vertical) | Nov 18 held-out test recordings, same night as training | 100% | 98.1% |
| v1 (27° from horizontal) | all Nov 1/8 recordings, mostly training data, so optimistic | 97.9% | 94.1% |
| v1 | 8 held-out recordings (team's earlier split) | 96.9% overall | |

**Mount angle (signal level).** Comparing the two mounts on Dec 7, the same night, the road − sidewalk echo difference was:
- **27° from vertical:** at least 2 dB in **15 of 25 bins**, up to 4.0 dB at bin 12.
- **27° from horizontal:** at least 2 dB in **9 of 25 bins**, up to 3.7 dB at bin 8, gone by about bin 17.

See `results/charts/road_sidewalk_gap_by_bin_dec7.png`.

**On chip, Dec 7 (fixed firmware, a night neither model trained on)**

| Run | Sidewalk | Road | Excluding 5 s around each surface change |
|---|---|---|---|
| v2, 27° from vertical, walking (8,252 frames) | 98.3% | 97.9% | 99.6% / 99.2% |
| v2, 27° from vertical, 10 mph (2,428 frames) | 96.3% | 100% | 98.1% / 100% (100% / 100% excluding 10 s) |
| v1, 27° from horizontal, walking (5,592 frames) | 96.7% | 94.8% | 98.3% / 97.7% |

**Speed.** At 10 mph the range profile was nearly identical to walking pace, and frame-to-frame noise was no higher. All errors in that run were in the 8 s before the operator pressed the road label: the model detected the change before the operator did. That run had only one road stretch, so treat it as promising, not final.

**Stopped wagon.** When the wagon stood still on sidewalk, the chip still said sidewalk, though p(road) wobbled up to about 0.4. Standing still on road wasn't tested.

**Before the fix (Dec 2, for reference):**
- v2 on chip: 99.2% sidewalk, 0% road.
- The same frames run through v2 on the laptop: 97.6% sidewalk, 50.2% road.

That night the overall signal was about 1–3 dB weaker than in training ([section 9](#9-known-issues-and-open-questions)).

---

## 8. What we tried that did not work

- **Mean-centering (level normalization).** Idea: subtract each window's average dB, so the model judges the shape of the profile, not its overall loudness, which should help with night-to-night drift.
  - Trained on Nov 18 and tested on the unseen Dec 2 night, road accuracy **dropped** from 49–63% to 20–47% (four random seeds each).
  - Absolute echo level carries real information (road really is louder), and Dec 2's change wasn't a uniform offset.
  - **Dropped. Not in any deployed model.**
- **TI's original training recipe (SGD + MSE on raw counts).** Training was unstable: loss bounced around and the model got stuck predicting one class. Fixed by the dB step inside the model, plus Adam and BCE.
- **"Two-night" models** (Nov 18 + Dec 2 data). Built but **never validated on a new night and not deployed**, so they're not included. See [next steps](#10-recommended-next-steps).

---

## 9. Known issues and open questions

1. **Night-to-night signal drift is the main remaining risk.** On Dec 2 the whole range profile came in about 1–3 dB weaker than in training, and road accuracy fell to about 50% even on the laptop. On Dec 7 the levels matched training (within about 1 dB), and both models scored 95–98%. Every model so far was trained on one or two sessions. We don't know yet what causes the drift: mounting differences, temperature, moisture.
2. **Transitions.** Smoothing (10 frames) and the 5-frame window add about 1 s of lag at a surface change, and manual labels lag the real boundary by a few seconds. Report full-run numbers as the main result, and transition-excluded numbers only as a secondary figure.
3. **Limited variety.** All recordings are from a handful of campus roads and sidewalks in Ann Arbor, in the evening, in dry conditions. Not tested: wet surfaces (water reflects strongly and could make sidewalk look like road), snow, leaves, gravel, brick, painted lines, or other sidewalk materials.
4. **Uncertain run.** In the Dec 2 log `deploy_test_2026-12-02_205339` (v1 retest), the mount may already have been changed to 27° from vertical, which is the wrong angle for v1. Don't use it as a v1 result.
5. **Speed** was tested once: about 4 min, one road stretch, on smooth pavement. Rough surfaces at speed may add vibration.

---

## 10. Recommended next steps

1. **Multi-night training data (highest priority).** Record on 3–4 different nights or days, with varied conditions (dry/damp, warm/cold, different spots), re-mounting the radar each time. Train on all but one night and **test on the held-out night**. That's the honest measure of robustness. The Dec 2 and Dec 7 `_frames.csv` logs contain every frame's range profile plus a label, so they can be used as extra data.
2. **Test the conditions the model hasn't seen:** wet pavement, other sidewalk materials, curbs and driveways, and stopping on road.
3. **Record speed variety** (slow, walking, 10 mph, faster) for both surfaces, and check rough terrain at speed.
4. **Automate ground-truth labelling** (for example GPS plus a map, or a camera) to remove the operator's click lag at transitions.
5. **If drift persists with more data,** try per-session calibration (for example, a short sidewalk reference at start-up), or give the model both the raw level and the shape as inputs. Plain mean-centering hurt, as described in [section 8](#8-what-we-tried-that-did-not-work).

---

## 11. Troubleshooting

| Problem | Fix |
|---|---|
| `python: can't open file …` | You're in the wrong folder: `cd` into the folder with the script first. |
| Script shows **NO DATA** | Close the visualizer (it holds the COM port). Check S1 switch 1 is **up** and press RESET_SW. After re-plugging USB, check the COM number in Device Manager and use `--port COMx`. |
| Need to reflash after unplugging? | No: the firmware stays in flash memory. Only reflash to change the firmware or the model. |
| CCS: `'surface.h' file not found` | `surface.h` was deleted or overwritten; restore TI's copy next to `surface.c`. |
| Pasting into the CCS `model` folder makes nested `model\model\…` folders | Close CCS and copy the files in File Explorer instead. |
| The flasher's file picker shows nothing | It only lists `.appimage` files. Browse to the project's `Debug` folder. |
| Chip says sidewalk for everything | Check `surface.c` contains `rangeProfileData` (bug 2 fix), that the model matches the mount angle, and compare chip vs laptop on the `_frames.csv`. |
| Colab can't find data | The notebook searches Drive for a folder named `data_angle2`. For a shared folder: right-click → Organize → Add shortcut → My Drive. |
| CUDA/CPU device error in Colab | Already handled in the notebook (`model.to(device)`, `summary(..., device='cpu')`). Re-run from the top. |
| TVM output uses `onnx::Clip_0` as the input name | Re-export with `input_names=['input.1']` (the notebook does), or rename the ONNX input before compiling. |

---

*Firmware context: TI's surface-classification example (MMWAVE-L-SDK 5.5). The radar streams TLV 302 (range profile, uint32 per range bin) and TLV 1031 (surface type plus p(road) as a float). TI code isn't redistributed here apart from our modified `surface.c`, which keeps TI's structure.*
