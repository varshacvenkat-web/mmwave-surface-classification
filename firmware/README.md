# Firmware change

`surface.c` replaces the file of the same name in TI's surface-classification CCS project
(`surface_classification_xwrL64xx-SDK5520-GRASS-NOT`, MMWAVE-L-SDK 5.5). Keep TI's `surface.h` next to it
(`RANGEBIN_START 6`, `NUM_RANGEBINS_TO_ENQUEUE 25`, `NUM_FRAMES_OF_DATA 5`).

It contains two fixes to `CreateFeatureVector()`, both explained in the main README (section 6):
1. **Frame window:** shift by `(NUM_FRAMES_OF_DATA - 1) * NUM_RANGEBINS_TO_ENQUEUE` and write the newest frame at offset `(NUM_FRAMES_OF_DATA - 1) * NUM_RANGEBINS_TO_ENQUEUE` (TI's version wrote past the array end).
2. **Input buffer:** read `gMmwMssMCB.rangeProfile[0][bin + RANGEBIN_START]` (the TLV 302 range profile the models were trained on), not cells of the range-azimuth heatmap `detMatrix`. `input_buffer_fix.patch` shows this change.

Check that you have the fixed file: it contains `rangeProfileData`.
