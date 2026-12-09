# Models

| Folder | Mount angle | Trained on | Held-out test (same night) | On chip, Dec 7 (new night) |
|---|---|---|---|---|
| `v2_27deg_from_vertical/` (**recommended**) | 27° from vertical (TI's) | Nov 18 (`data/data_angle2`) | 100% sidewalk / 98.1% road | 98.3% / 97.9% |
| `v1_27deg_from_horizontal/` | 27° from horizontal (original) | Nov 1 + Nov 8 | 96.9% overall (8 recordings) | 96.7% / 94.8% |

Each folder has:
- `model/`: the 5 files for the CCS project's `model` folder (`default_lib0.c` = weights, `default_lib1.c` = math, `tvmgen_default.h`, `tvm_min.h`, `mod.a`).
- `my_Linear_model.onnx`: the same model, for `scripts/live_classifier.py` and `scripts/bin_importance.py` on the laptop.

The C files and the ONNX give the same output on the same input (checked). Input: 125 raw range-profile counts (bins 6–30 × 5 frames, bin-major). Output: p(road).
v2 converts to dB inside the model (`logf` in `default_lib1.c`); v1 uses raw counts directly.

Use each model only at its own mount angle. To tell them apart inside CCS: `default_lib0.c` is 173 KB for v1 and 165 KB for v2.
