# Data

All files: one row per radar frame (about 10 per second), raw range-profile counts (TLV 302, uint32) for range bins 6–30 (about 4.7 cm each).

## Training recordings
CSV columns: `classification, bin_6 … bin_30` (sidewalk = 0, road = 1). The surface is also in the file name.

| Folder | Mount | Dates | Layout |
|---|---|---|---|
| `data_angle2/` | **27° from vertical** (TI's, recommended) | Nov 18 | training files at the top level, `val/` and `test/` subfolders: the layout the Colab notebook expects |
| `training_27deg_from_horizontal/` | 27° from horizontal (original) | Nov 1 (spots road1–5 / side1–5), Nov 8 (Oakland) | flat folder; these were stored in dB originally and converted back to raw counts (`round(10^(dB/10))`) so every file has the same units |

## Deployment tests (`deployment_tests/`)
Written by `scripts/live_classifier.py`.
- `deploy_test_<time>.csv`: one row per prediction (`time_s, p_road_frame, p_road_avg, decision, truth, counted`). `counted = 0` for the frames right after a label key press.
- `deploy_test_<time>_frames.csv`: every frame's 25 bins, the operator's label, and the chip's p(road). Use it to re-run any model on exactly what the chip saw.

| File | Model / mount | Firmware | Notes |
|---|---|---|---|
| `2026-11-15_163738` | v1, 27° from horizontal | **before** input-buffer fix | 97.9% sidewalk / 93.2% road (unexplained given bug 2; treat with caution) |
| `2026-12-02_195229` | v2, 27° from vertical | **before** fix | 99.2% sidewalk / 0% road on chip |
| `2026-12-02_202332_frames` | v2, 27° from vertical | before fix | frames only; signal ~1–3 dB weaker than training |
| `2026-12-02_205339` | v1 retest | before fix | **mount angle uncertain** (may already have been 27° from vertical); don't use as a v1 result |
| `2026-12-07_211237` | v1, 27° from horizontal | **fixed** | 96.7% / 94.8% |
| `2026-12-07_215612` | v2, 27° from vertical | **fixed** | 98.3% / 97.9% |
| `2026-12-07_10mph` | v2, 27° from vertical, 10 mph | **fixed** | 96.3% / 100%; first ~45 s and ~120–130 s the wagon was stopped |
