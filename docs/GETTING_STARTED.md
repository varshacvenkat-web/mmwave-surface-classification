# Getting started from zero

You've just been handed an IWRL6432BOOST radar and this repo. This guide takes you from an unopened box to the radar classifying sidewalk vs. road live, running our model. It takes a day or two the first time, mostly installs and a test drive. Once it works, the [main README](../README.md) covers training your own models.

Steps marked **check** tell you how to confirm a stage worked before moving on. Don't skip them: most problems we hit came from a missed earlier step.

---

## 0. What you need

**Hardware**
- [ ] **IWRL6432BOOST** evaluation board (TI's 60 GHz low-power radar EVM)
- [ ] **Micro-USB cable** that carries data, not just power. A charge-only cable gives no COM ports.
- [ ] **Windows laptop**, used for flashing, recording and the live display. Keep it charged; you'll run it from the wagon.
- [ ] A **wagon or cart** to carry the radar and laptop, plus a rigid **mount** for the board (we used a 3D-printed bracket; anything stiff works)
- [ ] Tape or cable ties to **strap down the USB cable**. A loose cable caused data dropouts for us.
- [ ] A phone with an **inclinometer / level app**, to set the mount angle

**Accounts and access**
- [ ] A **TI account** (free, at ti.com) to download the SDK and tools
- [ ] A **Google account** for Colab (training) and Drive (data)
- [ ] Access to **Linux, macOS or WSL**, or a Windows Python 3.10 environment, for compiling models with TI's TVM compiler. Only needed when you train a new model.

---

## 1. Install the software (Windows laptop)

Install in this order.

1. **Code Composer Studio (CCS)**, TI's IDE. Download it from ti.com (search "CCSTUDIO"). Include support for the **mmWave / low-power radar (xWRL6432) devices** when the installer asks. CCS also installs the **XDS110 USB drivers** the board needs.
2. **MMWAVE-L-SDK 5.x**, TI's low-power radar SDK for the xWRL6432. Download it from ti.com (search "MMWAVE-L-SDK") and install it to the default `C:\ti\`.
   - Our project builds against `MMWAVE_L_SDK_05_05_02_00`.
   - We flashed with the visualizer from `MMWAVE_L_SDK_05_05_04_02`.
   - Installing a 5.5.x version is safest. If CCS complains about a missing SDK version, install the version it names.
3. **TI Radar Toolbox**, which contains the **Surface Classification** example (TI's grass vs. not-grass demo) that our firmware is built on. Find it in TI Resource Explorer (dev.ti.com → Radar Toolbox → Example Projects → Robotics → Surface Classification), or download the Radar Toolbox from ti.com.
4. **Python 3** (3.10 or newer) from python.org. Tick **"Add Python to PATH"** during install. Then, in a terminal (VS Code or PowerShell):
   ```
   pip install onnxruntime pyserial matplotlib numpy pandas
   ```
5. **VS Code** (optional, but easiest for running the scripts), and **Git**, to clone this repo:
   ```
   git clone https://github.com/varshacvenkat-web/mmwave-surface-classification
   ```

**Check:** CCS opens; `C:\ti\MMWAVE_L_SDK_05_05_...\tools\visualizer\visualizer.exe` exists; `python --version` works in a terminal.

---

## 2. First power-on: is the board alive?

1. Plug the micro-USB cable into the board's **XDS110 USB** port and into the laptop. USB powers the board; no barrel-jack supply is needed.
2. Open **Device Manager → Ports (COM & LPT)**. You should see **two XDS110 COM ports**. The one named **"XDS110 Class Application/User UART"** is the one you use for flashing and data. Note its number; ours was **COM9**.
   - No ports? Try another cable (it may be charge-only) or reinstall CCS with the XDS110 drivers.
3. **Learn the switches.** Switch bank **S1** sets the boot mode:
   - **Flashing mode:** S1 switch 1 **down**, then press **RESET_SW**.
   - **Run (functional) mode:** S1 switch 1 **up**, then press **RESET_SW**.
   - Always press RESET_SW after changing the switches. The visualizer's Flash page also shows the switch picture.
4. **Flash TI's out-of-box demo** to prove the hardware works:
   - Flashing mode → open `visualizer.exe` → **Flash** → choose the COM port, 115200 → device **XWRL6432** → **Custom Image**.
   - Pick the prebuilt out-of-box image: `C:\ti\MMWAVE_L_SDK_...\examples\mmw_demo\motion_and_presence_detection\prebuilt_binaries\xwrL64xx\…release.appimage`.
   - Click **Flash**.
5. Switch to **run mode**, press RESET_SW, and use the visualizer's plotting page to start the demo.

**Check:** the visualizer shows live radar plots that change when you wave a hand in front of the board.

---

## 3. Build TI's surface-classification firmware (unchanged first)

Build TI's example once, unmodified, before changing anything, so you know the toolchain works.

1. In CCS: **File → Import Projects** (or import from TI Resource Explorer), and import TI's **Surface Classification** project for the **xWRL6432**. Our copy was named `surface_classification_xwrL64xx-SDK5520-GRASS-NOT` and lived at `C:\Users\<you>\workspace_ccstheia\surface_classification_xwrL64xx-SDK5520-GRASS-NOT`.
2. Right-click the project → **Rebuild Project**. A warning that a SysConfig version isn't installed and another will be used is normal.
3. The output is in the project's **`Debug`** folder: `surface_classification.Debug.appimage`. That's the file you flash. Ignore the `_auth` one.

**Check:** the build ends without errors, and the `.appimage` in `Debug` shows the current time.

> **About the project files.** `main.c`, `dpc.c`, `motion_detect.c`, `surface.c` and `surface.h` are the firmware. The `model` folder holds the neural network as C code, generated by TVM. `Debug/` is build output that CCS regenerates on every build; never put your own files in `Debug/model`.

---

## 4. Install our fixes and model

1. **Close CCS.** Then, in File Explorer:
   - Copy this repo's `firmware/surface.c` into the project folder, replacing TI's `surface.c`. **Don't delete `surface.h`**: the build fails without it.
   - Copy the 5 files in `models/v2_27deg_from_vertical/model/` into the project's **`model`** folder, choosing **Replace**.
2. Open CCS → **Rebuild Project**.

**Check:**
- `surface.c` contains the word `rangeProfileData` (Ctrl+F). That's our input-buffer fix.
- `model/default_lib0.c` is about **165 KB**, which is model v2.
- The build has no errors.

Why these changes matter: TI's original `surface.c` feeds the model the wrong numbers, and our models score about 0% on road with it. See section 6 of the [README](../README.md#6-the-two-firmware-bugs-we-fixed).

---

## 5. Flash it

1. Flashing mode: S1 switch 1 **down**, press **RESET_SW**.
2. `visualizer.exe` → **Flash** → your COM port, 115200 → **XWRL6432** → **Custom Image** → select `Debug\surface_classification.Debug.appimage` → **Flash**. Wait for the success message.
3. Run mode: S1 switch 1 **up**, press **RESET_SW**.
4. **Close the visualizer.** Only one program can use the COM port at a time.

The firmware stays on the board when it's unplugged. You only reflash to change the firmware or the model.

---

## 6. Mount the radar

- **Angle: 27° from vertical** (tilted 27° away from pointing straight down, which is the same as 63° from horizontal), facing the direction of travel. This is TI's recommended angle and gave our best results. Set it with a phone level app laid along the board.
- **Height: about 18 cm** from the radar to the ground.
- **Nothing else in the beam:** the model looks about 28 cm to 1.4 m along the beam. Keep the person pushing, the cable and the cart frame out of that area.
- **Make it rigid:** a mount that flexes changes the angle while moving, and a few degrees noticeably changes the signal.
- **Strap down the USB cable** at the board and along the cart.

**Check:** with the board in run mode and the visualizer closed, run
```
cd <this repo>\scripts
python range_bin_viewer.py --port COM9
```
You should see a live range profile: echo strength rising near the start of the green band (bins 6–30) and falling off with distance. Move the cart from sidewalk onto road: the curve should rise by a few dB in the first part of the band.

---

## 7. Run the live classifier and get your first accuracy number

1. Copy `models/v2_27deg_from_vertical/my_Linear_model.onnx` into `scripts/`, next to `live_classifier.py`.
2. Run:
   ```
   cd <this repo>\scripts
   python live_classifier.py --onchip --port COM9
   ```
3. When it asks, pick the surface you're starting on. Push at a steady walking pace. Each time you cross onto the other surface, press **s** (sidewalk) or **r** (road), or click the button, **right at the boundary**.
4. Do a few minutes of each surface over several spots, then press **q**.
5. It prints the accuracy and saves three files in `scripts/`:
   - `deploy_test_<time>.csv`: predictions
   - `deploy_test_<time>_frames.csv`: every frame's bins and the chip's answer
   - `deploy_test_<time>_report.png`: the accuracy chart

**Check:** both sidewalk and road are well above 50%. On a night similar to our training data we got about 98% on both. If road is near 0%, see the troubleshooting table in the [README](../README.md#11-troubleshooting).

---

## 8. Where to go next

- **Record your own data and train:** README section 5. Start with `scripts/surface_capture.py` and `training/sidewalk_road_training_colab.ipynb`.
- **Compile a new model for the chip:** `training/compile_tvm.sh`. You need TI's TVM-based compiler on Linux, macOS or WSL, in a Python 3.10 virtual environment.
  - We used `ti-tvm` 0.16.0.
  - TI now distributes it as the **TI Neural Network Compiler for MCUs**: `pip install --extra-index-url https://software-dl.ti.com/mctools/esd/tvm/mcu ti_mcu_nnc`. Check that `tvmc` runs afterwards.
  - Newer versions may change command options. If the command fails, compare with TI's NNC user guide.
- **What's still open:** README sections 9 and 10. The biggest open item is night-to-night signal drift, which needs training data from several nights.

## Useful TI resources
- IWRL6432BOOST EVM user guide (TI document **SWRU596**): board layout, switches, flashing.
- "Getting Started With xWRL6432" page in TI Resource Explorer (Radar Toolbox).
- TI Radar Toolbox → Surface Classification example: TI's original grass vs. not-grass project and documentation.
- TI E2E forum (e2e.ti.com, Sensors): search for your error message; TI engineers answer there.
