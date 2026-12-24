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

myopari is a [napari](https://napari.org/) plugin for cardiac MRI segmentation and quantitative reporting, built to run on edge devices.

- 🧠 Built-in NATA-Net ONNX models for CINE and LGE, running locally on a Raspberry Pi 5 (CPU), a Jetson Orin Nano (GPU or CPU), or a desktop (GPU or CPU)
- 🧊 2D images, 3D volumes and 4D cine series
- 📊 Volumes, ejection fraction, myocardial mass and AHA analysis in a PDF report, optionally rewritten by a local LLM
- 🦀 Pre/post-processing in Rust: about 13 s instead of 30 s for a 30-phase CINE series on an NVIDIA RTX 4070 SUPER
- 📥 Model weights are downloaded automatically on first use

### 🎯 Model outputs

NATA-Net is developed and evaluated in [minhnhattrinh312/NATA-Net](https://github.com/minhnhattrinh312/NATA-Net). The label values in the segmentation are:

| Model (`NATA_NET_…`) | Labels |
| --- | --- |
| `CINE_SAX` | `1` LV · `2` myocardium · `3` RV |
| `CINE_2CH` | `1` LV · `2` myocardium |
| `CINE_4CH` | `1` LV · `2` myocardium · `3` RV · `4` right atrium · `5` left atrium |
| `LGE_SAX` | `1` LV · `2` + `3` myocardium (`3` scar) · `4` RV |
| `LGE_2CH` | `1` LV · `2` + `3` myocardium (`3` scar) |
| `LGE_4CH` | `1` LV · `2` + `3` myocardium (`3` scar) · `4` RV |
| `LGE_RAS` | `1` right atrium |
| `LGE_SAX_INFARCT` | `1` cavity · `2` + `3` + `4` myocardium (`3` + `4` infarction, `4` no reflow) |

## 🚀 Usage

1. Start napari and open `Plugins → myopari → myopari`.
2. Load a cardiac MRI image and pick it with **Select image layer**.
3. Select the edge device and the model; optionally **Myocardium only**.
4. Click **Segment**. The result is a new labels layer, `segmentation_<image>_<count>`.

On a single 2D slice, small structures (200 voxels or fewer) are removed, so some can be missing compared with segmenting the whole 3D volume.

### 📝 Create a report

After segmentation, click **Create report (PDF)**. Before that you can add patient information files (`.cfg`, `.txt`, `.md`), and tick **Use LLM for report** (LLM text replaces the results tables) or **Use LLM for AHA interpretation** (needs more memory; downloads ~1 GB more on first use).

The report shows the middle slice with its segmentation, LV and RV tables (volumes, mass and, for 4D series, ejection fraction) and, for CINE SAX with at least 4 slices, AHA 17-segment polar maps.

**CINE + LGE:** segment both short-axis series of one patient in the same session, and the report combines them, adding the scar or infarction volume from the LGE. It uses the latest segmentation of each.

## 🧩 Installation Guide (No Code — Highly Recommended)

Download **one file** and run it. No terminal commands or programming; you need internet and possibly the administrator password.

1. Download the file for your system (right-click the link → *Save link as…*):
   - 🪟 **Windows** (10/11, 64-bit): [myopari_launcher.bat](https://raw.githubusercontent.com/minhnhattrinh312/myopari/main/myopari_launcher.bat)
   - 🐧 **Linux** (Ubuntu, Raspberry Pi OS, Jetson): [myopari_launcher.sh](https://raw.githubusercontent.com/minhnhattrinh312/myopari/main/myopari_launcher.sh)
2. Run it:
   - **Windows:** double-click. If you see *Windows protected your PC*, press **More info → Run anyway**, then **Yes** when asked for permission.
   - **Linux:** in *Files*, right-click the file → **Properties** → switch on **Executable as Program** (Ubuntu 22.04: **Permissions** → **Allow executing file as program**). Then right-click → **Run as a Program**.
   - **Raspberry Pi OS:** right-click the file → **Properties** → **Permissions** → allow executing it. Then double-click → **Execute in Terminal**.
3. The first run downloads several GB. napari opens with myopari; keep the text window open while you use it. ✅

Next time, run the same file. To update or reinstall, delete the `myopari` folder in your user folder first.

### 🔌 ARM boards

| Board | System | Runs on |
| --- | --- | --- |
| Raspberry Pi 5 | Raspberry Pi OS (64-bit) Bookworm or Trixie | ✅ CPU |
| Jetson Orin Nano | JetPack 6.1 or 6.2 | ✅ GPU |
| Jetson Orin Nano | JetPack 5 or 6.0 | ✅ CPU |
| Jetson Nano (first generation) | JetPack 4 | ❌ system too old |

For the Jetson GPU, the launcher uses Python 3.10 and installs only the `onnxruntime-gpu` wheel of the [Jetson AI Lab](https://pypi.jetson-ai-lab.io/jp6/cu128). The wheel needs CUDA and cuDNN: if the system has none, the launcher installs CUDA 12.8 and cuDNN 9.8 from NVIDIA (about 1 GB), the versions [jetson-containers](https://github.com/dusty-nv/jetson-containers) uses with it. If the GPU cannot be used, the window says so and myopari runs on the CPU; to try again, delete the `myopari` folder and run the launcher.

With the command line instead, on such a Jetson with CUDA and cuDNN installed: create the environment with Python 3.10, install `"napari[pyside6]"` (without `optional`), follow the steps below, then:

```bash
uv pip uninstall onnxruntime
uv pip install --no-deps "onnxruntime-gpu==1.24.0" \
    --index-url https://pypi.jetson-ai-lab.io/jp6/cu128/+simple/
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/compat   # only with CUDA 12.8
```

## ⌨️ Installation Guide (Command Line)

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then (Windows PowerShell: each command on one line, without `\`):

```bash
uv venv --python 3.13 myopari-env
source myopari-env/bin/activate      # Windows: myopari-env\Scripts\activate
uv pip install "napari[pyside6,optional]"

# llama-cpp-python: cpu, or your CUDA tag such as cu121, cu124 or cu130
uv pip install "llama-cpp-python==0.3.36" --only-binary llama-cpp-python \
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu

# myopari from GitHub, and its Rust kernels
uv pip install "myopari @ https://github.com/minhnhattrinh312/myopari/archive/refs/heads/main.zip"
uv pip install --no-index --no-deps "myopari-core==0.2.0" \
    --find-links https://github.com/minhnhattrinh312/myopari/releases/download/core-v0.2.0/index.html

napari
```

The PyPI release (`myopari` 1.0.7) is older: it has no Rust kernels and installs the CUDA build of ONNX Runtime on every computer.

### 🦀 Rust kernels

`myopari-core`, installed by the launcher and by the commands above, runs the pre/post-processing faster and gives the results of the Python code (on ARM boards the bias correction differs very slightly). `MYOPARI_NO_RUST=1` switches it off. To build it from a clone, see [rust/myopari-core](rust/myopari-core).

## 🛠️ Troubleshooting

- **GPU not used:** update the NVIDIA driver; no separate CUDA install is needed on x86-64 computers. Without a CUDA GPU myopari runs on the CPU. On ARM boards see [ARM boards](#-arm-boards).
- **Weights download fails:** check the internet connection and click **Segment** again. Offline: download [`NATA-Net_onnx.zip`](https://github.com/QBioImaging/myopari/releases/download/v1.0.2/NATA-Net_onnx.zip) (~66 MB) elsewhere, copy its `.onnx` files to a folder and set `MYOPARI_WEIGHTS_DIR` to it.
- **LLM report fails:** reinstall (launcher: delete the `myopari` folder and run it again) and check the internet connection for the first model download, or untick **Use LLM for report**.
- **Plugin missing:** restart napari and check it under `Plugins → Install/Uninstall Plugins`.

## 🧪 Development

```bash
git clone https://github.com/minhnhattrinh312/myopari.git
cd myopari
python -m venv .venv && source .venv/bin/activate
python -m pip install -e .
pre-commit install            # Black, isort, Flake8 and napari plugin checks
python -m pytest tests        # Rust parity tests are skipped without myopari-core
python plugin_test.py         # opens napari with the widget
```

Sample de-identified images are in `data/`: `git clone` downloads them, the ZIP download and the launcher do not. Use only de-identified data, and commit generated reports only as intentional examples.

GitHub Actions runs the tests on x86-64, and installs myopari with the launcher and segments a series on the Raspberry Pi 5 and Jetson Orin Nano operating systems (ARM64 containers, not the boards themselves).

**Release new Rust wheels:** raise `version` in `rust/myopari-core/Cargo.toml` (and in the command above), commit, push, then push the tag `core-v<version>`. GitHub Actions publishes the wheels that the launchers download.

## 👥 Authors

<p>
  <img src="https://raw.githubusercontent.com/QBioImaging/myopari/main/src/myopari/Resources/qbi_logo.png" alt="Quantitative Bio-imaging Lab" width="120">
</p>

- **Minh Nhat Trinh** — Quantitative Bio-imaging Lab, CCMAR/CIMAR-LA, Universidade do Algarve, Faro, Portugal
- **Teresa M Correia** — Quantitative Bio-imaging Lab, CCMAR/CIMAR-LA, Universidade do Algarve, Faro, Portugal, and School of Biomedical Engineering and Imaging Sciences, King's College London, UK

## 📜 License

myopari is open-source software licensed under the [MIT License](LICENSE).
