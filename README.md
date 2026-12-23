<p align="center">
  <img src="https://raw.githubusercontent.com/QBioImaging/myopari/main/images/myopari_logo.png" alt="myopari logo" width="220">
</p>

<h1 align="center">myopari</h1>

<p align="center">
  <b>An Open-Source Edge AI Framework for Automated Quantitative Cardiac MRI Analysis</b><br>
  <i>User-friendly AI software for automated quantitative CMR reporting on low-cost, energy-efficient devices</i>
</p>

<p align="center">
  <a href="https://github.com/minhnhattrinh312/myopari/blob/main/LICENSE"><img src="https://img.shields.io/pypi/l/myopari.svg?color=green" alt="License MIT"></a>
  <a href="https://pypi.org/project/myopari"><img src="https://img.shields.io/pypi/v/myopari.svg?color=green" alt="PyPI"></a>
  <a href="https://python.org"><img src="https://img.shields.io/pypi/pyversions/myopari.svg?color=green" alt="Python Version"></a>
  <a href="https://napari-hub.org/plugins/myopari"><img src="https://img.shields.io/endpoint?url=https://api.napari-hub.org/shields/myopari" alt="napari hub"></a>
</p>

<p align="center">
  <a href="#-introduction">Introduction</a> ·
  <a href="#-installation-guide-no-code--highly-recommended">Install</a> ·
  <a href="#-usage">Usage</a> ·
  <a href="#-authors">Authors</a>
</p>

---

## 💓 Introduction

myopari is a [napari](https://napari.org/) plugin for cardiac MRI segmentation and quantitative report generation. It brings ONNX-based AI inference to edge devices through an interactive interface that works with both 2D images and 3D volumes.

### ✨ Main features

- 🧠 Built-in NATA-Net ONNX segmentation models for CINE and LGE (SAX, 2CH, 4CH, RAS, SAX infarct). The code used to develop NATA-Net is at [minhnhattrinh312/NATA-Net](https://github.com/minhnhattrinh312/NATA-Net)
- 🖥️ Local, edge-friendly ONNX inference: runs on a Raspberry Pi 5, a Jetson Nano or a desktop GPU, and falls back to the CPU when CUDA is unavailable
- 🧊 Works with 2D images, 3D volumes and 4D (time series) cine data
- 🦀 Optional [Rust version](#-faster-version-rust-one-file) of the pre/post-processing for faster segmentation
- 📥 Model weights are downloaded automatically on first use, so the PyPI package stays small
- 🫀 Optional myocardium-only segmentation
- 📊 Per-class volume measurements and myocardium mass estimates
- 📄 PDF report generation with a banner with the lab logo, a middle-slice preview with legend and optional patient information
- 🤖 Optional LLM-assisted report rewriting with `llama-cpp-python`

### 🎯 Model segmentation outputs

The output label groups for each model are defined as below:

| Model | Segmentation output | Label value(s) |
| --- | --- | --- |
| `NATA_NET_CINE_SAX` | Left ventricle | `1` |
| `NATA_NET_CINE_SAX` | Myocardium | `2` |
| `NATA_NET_CINE_SAX` | Right ventricle | `3` |
| `NATA_NET_CINE_2CH` | Left ventricle | `1` |
| `NATA_NET_CINE_2CH` | Myocardium | `2` |
| `NATA_NET_CINE_4CH` | Left ventricle | `1` |
| `NATA_NET_CINE_4CH` | Myocardium | `2` |
| `NATA_NET_CINE_4CH` | Right ventricle | `3` |
| `NATA_NET_CINE_4CH` | Right atrium | `4` |
| `NATA_NET_CINE_4CH` | Left atrium | `5` |
| `NATA_NET_LGE_SAX` | Left ventricle | `1` |
| `NATA_NET_LGE_SAX` | Myocardium | `2`, `3` |
| `NATA_NET_LGE_SAX` | Scar | `3` |
| `NATA_NET_LGE_SAX` | Right ventricle | `4` |
| `NATA_NET_LGE_2CH` | Left ventricle | `1` |
| `NATA_NET_LGE_2CH` | Myocardium | `2`, `3` |
| `NATA_NET_LGE_2CH` | Scar | `3` |
| `NATA_NET_LGE_4CH` | Left ventricle | `1` |
| `NATA_NET_LGE_4CH` | Myocardium | `2`, `3` |
| `NATA_NET_LGE_4CH` | Scar | `3` |
| `NATA_NET_LGE_4CH` | Right ventricle | `4` |
| `NATA_NET_LGE_RAS` | Right atrium | `1` |
| `NATA_NET_LGE_SAX_INFARCT` | Cavity | `1` |
| `NATA_NET_LGE_SAX_INFARCT` | Myocardium | `2`, `3`, `4` |
| `NATA_NET_LGE_SAX_INFARCT` | Infarction | `3`, `4` |
| `NATA_NET_LGE_SAX_INFARCT` | No reflow | `4` |

Some `NATA_NET_LGE_SAX_INFARCT` groups intentionally overlap: infarction and no-reflow are included in the broader myocardium group for quantitative reporting.

## 🚀 Usage

1. Launch napari.
2. Load a cardiac MRI image or volume.
3. Open `Plugins → myopari → myopari`.
4. Click **Select image layer** and choose the image to analyze.
5. Select the edge device and segmentation model.
6. Optionally enable **Myocardium only**.
7. Click **Segment**. On the very first run the model weights are downloaded automatically (internet needed, once). The result appears as a new labels layer named `segmentation_<input_layer_name>_<count>`.

**A single 2D slice** can be segmented too. The mask clean-up removes small connected structures (200 voxels or fewer, counted over the whole volume), so on one slice a small structure, for example near the apex or the base, can be missing although the same slice keeps it when the whole 3D volume is segmented.

### 📝 Create a report

After segmentation:

1. Optionally click **Choose patient info files** and select `.cfg`, `.txt`, or `.md` files.
2. Optionally enable **Use LLM for report**.
3. Click **Create report (PDF)** and choose where to save the `.pdf` file.

The PDF opens with a banner (a rounded colour-gradient bar with the lab logo and name, in the style of clinical CMR reports), the clinical information, the middle slice of the image next to its segmentation with a colour legend, then the results as a **Left ventricle (LV)** table (EDV, ESV, SV, EF and myocardial mass for a 4D series; volume and mass for a 3D volume; scar if the model has it), a **Right ventricle (RV)** table, other structures and the patient information. The AHA analysis closes the report (only for the NATA-Net CINE SAX model, with at least 4 slices): polar maps in the style of clinical CMR reports (the wall thickness for a 3D volume; for a 4D series wall thickening in %, wall motion in mm and the wall thickness at end-diastole and end-systole, each with its colour bar and the LV length), followed by the 17 segments drawn on the slices. The AHA model describes the left ventricle only, so there is no RV polar map. With **Use LLM for report** the LLM text replaces the results tables. **Use LLM for AHA interpretation** is a separate option, because it needs more time and memory (an edge device may prefer to leave it off): the LLM then writes an interpretation of the AHA plots. It reads the AHA figures (Gemma 4 accepts images; the first use downloads its ~1 GB vision file `mmproj-F16.gguf`) and the exact per-segment numbers, which are computed in code, not read off the figures. If the images cannot be encoded (e.g. not enough GPU memory) it interprets the numbers alone.

**CINE and LGE of one patient.** Segment the short-axis CINE (`NATA_NET_CINE_SAX`) and the short-axis LGE (`NATA_NET_LGE_SAX` or `NATA_NET_LGE_SAX_INFARCT`) in the same session, then click **Create report**: when both segmentations exist as layers, the report combines them automatically. The CINE gives the volumes, ejection fraction, mass and the AHA analysis, the LGE adds a second preview and a **Late gadolinium enhancement** table (LV cavity and myocardium volume of that single phase, scar or infarction volume and fraction of the myocardium). The LGE is one cardiac phase, so its volumes are not used for the ejection fraction, and the LLM is told to take scar and infarction only from it. The report uses the most recent segmentation of each kind and the image and model that produced it, whatever is selected in the panel. Close the layer of one of them to report a single segmentation.

## 🧩 Installation Guide (No Code — Highly Recommended)

Just download and click. 🎉 No Conda, no `pip`, no programming needed.

1. Download the launcher for your system into an empty folder (keep the path short, e.g. `C:\myopari`):
   - 🪟 **Windows:** [myopari_launcher.bat](https://raw.githubusercontent.com/QBioImaging/myopari/main/myopari_launcher.bat) (right-click → *Save link as…*)
   - 🐧 **Linux:** [myopari_launcher.sh](https://raw.githubusercontent.com/QBioImaging/myopari/main/myopari_launcher.sh)
2. Double-click it (Linux: `bash myopari_launcher.sh`).
3. Wait a few minutes on the first run (internet needed). napari opens with myopari ready. ✅

Next time, click the same file and myopari opens straight away. To reinstall from scratch, run it with `--reinstall`.

### 🦀 Faster version (Rust), one file

The same segmentation, faster. On a 30-phase CINE short-axis series with an NVIDIA RTX 4070 SUPER, segmentation took about 12 s with Rust and 32 s without it. The masks were checked to be identical on the CPU of an x86-64 Linux machine.

Download **one file** and run it. No terminal commands, no ZIP file; the computer needs internet and you may need its administrator password. The file downloads everything else, including the ready-made Rust part, so no compiler is needed. If that Rust download fails, it builds that part instead (on Windows this installs the Visual Studio C++ Build Tools, several GB).

1. Download the file for your system (right-click the link → *Save link as…*):
   - 🪟 **Windows** (10 or 11, 64-bit): [myopari_fast_launcher.bat](https://raw.githubusercontent.com/minhnhattrinh312/myopari/main/myopari_fast_launcher.bat)
   - 🐧 **Linux** (Ubuntu): [myopari_fast_launcher.sh](https://raw.githubusercontent.com/minhnhattrinh312/myopari/main/myopari_fast_launcher.sh)
2. Run it:
   - **Windows:** double-click the file. If Windows shows *Windows protected your PC*, press **More info → Run anyway**. Answer **Yes** when Windows asks for permission.
   - **Linux:** in the *Files* app, right-click the file → **Properties** and switch on **Executable as Program** (on Ubuntu 22.04: tab **Permissions** → **Allow executing file as program**). This is needed only once. Then right-click the file → **Run as a Program**, and type your password when asked.
3. Wait on the first run (it downloads several GB). napari opens with myopari ready. ✅

A text window shows the progress; keep it open while you use myopari. Next time, run the same file the same way.

To update or install again from scratch, delete the `myopari-fast` folder in your user folder (Windows: `C:\Users\<your name>`; Linux: *Home*), then run the file again.

## ⌨️ Installation Guide (Command Line)

The commands below use [uv](https://docs.astral.sh/uv/) (install it once: `curl -LsSf https://astral.sh/uv/install.sh | sh` on Linux/macOS, `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"` on Windows). They create a Python 3.13 virtual environment, install the latest napari with the PySide6 Qt backend and the optional extras, select the appropriate CPU or CUDA wheel for `llama-cpp-python`, and install myopari:

```bash
uv venv --python 3.13 myopari-env
source myopari-env/bin/activate      # Windows: myopari-env\Scripts\activate
uv pip install "napari[pyside6,optional]"

# Check your CUDA version. If nvidia-smi is unavailable, use the CPU command.
# CPU:
uv pip install "llama-cpp-python==0.3.36" --only-binary llama-cpp-python \
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
# CUDA (replace cu130 with your CUDA wheel tag, for example cu118, cu121 or cu124):
uv pip install "llama-cpp-python==0.3.36" --only-binary llama-cpp-python \
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu130
uv pip install myopari

napari
```

After napari opens, select `Plugins → myopari → myopari`.

### 🦀 Optional: faster pre/post-processing (Rust)

The Rust package `myopari-core` replaces the NumPy, SciPy and ITK code of the anisotropic diffusion, N4 bias correction, intensity scaling, resizing and mask clean-up, with the same results. myopari uses it when it is installed and the Python code otherwise; `MYOPARI_NO_RUST=1` switches it off.

The myopari release on PyPI (1.0.7) does not use it yet, so install myopari from GitHub, then the ready-made wheel (Linux x86-64 and arm64, Windows x64, macOS). Run this in the environment made above:

```bash
uv pip install "myopari @ https://github.com/minhnhattrinh312/myopari/archive/refs/heads/main.zip"
uv pip install --no-index --no-deps "myopari-core==0.1.0" \
    --find-links https://github.com/minhnhattrinh312/myopari/releases/download/core-v0.1.0/index.html
```

On Windows PowerShell, write each command on one line, without the `\`.

To build it yourself instead, from a clone of this repository, with [Rust](https://rustup.rs) installed and the virtual environment in `.venv`:

```bash
uv pip install maturin
.venv/bin/maturin develop --release --uv -m rust/myopari-core/Cargo.toml
```

## 🛠️ Troubleshooting

- **Segmentation runtime/provider issues:** Check whether `onnxruntime` or `onnxruntime-gpu` is installed (myopari depends on `onnxruntime-gpu[cuda,cudnn]`, which installs the CUDA and cuDNN runtime libraries from PyPI, so only an NVIDIA driver is needed; it falls back to the CPU when no CUDA GPU is available). If the GPU is not used, update the NVIDIA driver so that it supports the CUDA version of the installed ONNX Runtime build.
- **Weights download fails or `.onnx` not found:** The NATA-Net weights are not part of the PyPI package. On the first segmentation myopari downloads [`NATA-Net_onnx.zip`](https://github.com/QBioImaging/myopari/releases/download/v1.0.2/NATA-Net_onnx.zip) (~66 MB), unzips it and deletes the zip. Check the internet connection and click **Segment** again. With the launcher they are downloaded at install time into `src/myopari/Resources/onnx` of the myopari folder. Otherwise the files are stored in a per-user folder: `~/.local/share/myopari/onnx` on Linux, `%LOCALAPPDATA%\myopari\onnx` on Windows and `~/Library/Application Support/myopari/onnx` on macOS (versions 1.0.0 and 1.0.1 used `~/.myopari/onnx`, which is still read). To use another folder, set the environment variable `MYOPARI_WEIGHTS_DIR`. On a machine without internet, download the zip elsewhere and copy its `.onnx` files into that folder. The folder must be writable and have ~80 MB free.
- **LLM report generation fails:** Install `llama-cpp-python==0.3.36` in napari's environment (with the launcher: re-run it with `--reinstall`) and ensure internet access is available for the first model download. Disable **Use LLM for report** to continue with standard report generation.
- **Plugin is missing after installation:** Restart napari and check `Plugins → Install/Uninstall Plugins` to confirm that myopari is installed and enabled.

## 🧪 Development

```bash
git clone https://github.com/minhnhattrinh312/myopari.git
cd myopari
python -m venv .venv && source .venv/bin/activate
python -m pip install -e .
pre-commit install            # Black, isort, Flake8 and napari plugin checks
python -m pytest tests        # unit tests; the Rust parity tests are skipped without myopari-core
python plugin_test.py         # opens napari with the widget for manual checks
```

De-identified sample images for manual testing are in `data/` (ACDC, EMIDEC, and the CINE/LGE short-axis examples). Use only de-identified data, and do not commit generated reports unless they are intentional examples.

**Rust kernels** ([rust/myopari-core](rust/myopari-core)): after a change, rebuild with `maturin develop` (see above), then run the tests again. `plugin_test.py` uses the Rust kernels when `myopari-core` is installed in the same environment.

**Publishing the wheels:** raise `version` in `rust/myopari-core/Cargo.toml`, commit and push, then push the tag `core-v<version>`. GitHub Actions builds the wheels for all platforms and puts them into a release, where the launchers download the one matching the version of their source. Without a new version the launchers keep installing the old wheel. Also update the version in the command-line instructions above.

## 👥 Authors

<p>
  <img src="https://raw.githubusercontent.com/QBioImaging/myopari/main/src/myopari/Resources/qbi_logo.png" alt="Quantitative Bio-imaging Lab" width="120">
</p>

- **Minh Nhat Trinh** — Quantitative Bio-imaging Lab, CCMAR/CIMAR-LA, Universidade do Algarve, Faro, Portugal
- **Teresa M Correia** — Quantitative Bio-imaging Lab, CCMAR/CIMAR-LA, Universidade do Algarve, Faro, Portugal, and School of Biomedical Engineering and Imaging Sciences, King's College London, UK

## 📜 License

myopari is open-source software licensed under the [MIT License](LICENSE).
