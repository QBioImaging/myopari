#!/usr/bin/env bash
# ============================================================================
# myopari launcher (Linux): install from source and start napari with myopari
#
# Based on the ImSwitchOPT launcher. Run it from an empty folder or from inside
# a myopari checkout:
#   1. gets the myopari source (uses the checkout it is in, else downloads it),
#   2. creates a Python 3.13 virtual environment (.venv) with uv,
#   3. installs napari[pyside6,optional], llama-cpp-python (CPU or CUDA wheel chosen from
#      the NVIDIA driver) and myopari from the source folder (which brings
#      onnxruntime-gpu[cuda,cudnn], scikit-image, huggingface-hub, ...),
#   4. downloads the ONNX model weights into src/myopari/Resources/onnx (once),
#   5. launches napari with the myopari widget docked.
# Later runs skip the installation and launch straight away.
#
# Usage:   bash myopari_launcher.sh [--reinstall] [napari arguments...]
#            --reinstall  rebuild the environment from scratch
# Env:     MYOPARI_REF=main     branch or tag to download (default: main)
#          MYOPARI_PYTHON=3.13  Python version of the environment
# ============================================================================
set -euo pipefail

NAPARI_SPEC="napari[pyside6,optional]"
LLAMA_SPEC="llama-cpp-python==0.3.36"
LLAMA_INDEX="https://abetlen.github.io/llama-cpp-python/whl"
PYTHON_VERSION="${MYOPARI_PYTHON:-3.13}"
REF="${MYOPARI_REF:-main}"
archive_url="https://github.com/QBioImaging/myopari/archive/${REF}.zip"

reinstall=0
if [[ "${1:-}" == "--reinstall" ]]; then
    reinstall=1
    shift
fi

download_dir=""
trap 'if [[ -n "$download_dir" ]]; then rm -rf -- "$download_dir"; fi' EXIT

is_myopari_dir() {
    [[ -f "$1/pyproject.toml" && -d "$1/src/myopari" ]]
}

# ---------------------------------------------------------------------------
# 1. Locate or download the myopari source
# ---------------------------------------------------------------------------
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if is_myopari_dir "$script_dir"; then
    project_dir="$script_dir"
elif is_myopari_dir "$PWD"; then
    project_dir="$PWD"
else
    project_dir="$PWD/myopari"
fi

if [[ ! -d "$project_dir" ]]; then
    for command in curl unzip; do
        if ! command -v "$command" >/dev/null 2>&1; then
            echo "Error: $command must be installed first." >&2
            exit 1
        fi
    done
    # Keep extraction on the same filesystem as the destination.
    download_dir="$(mktemp -d "$PWD/.myopari-download.XXXXXX")"
    echo "Downloading myopari ($REF)..."
    curl -fL --retry 3 "$archive_url" -o "$download_dir/myopari.zip"
    unzip -q "$download_dir/myopari.zip" -d "$download_dir"
    mv "$download_dir"/myopari-* "$project_dir"
fi

if ! is_myopari_dir "$project_dir"; then
    echo "Error: $project_dir is not a myopari source folder." >&2
    exit 1
fi

cd "$project_dir"
venv_dir="$project_dir/.venv"
python_exe="$venv_dir/bin/python"
marker="$venv_dir/.myopari_installed"

# Download the ONNX weights (NATA-Net) into the myopari folder, once. The
# package finds them there on its own (Resources/onnx inside the source tree).
# A failure is not fatal: myopari downloads them on first use instead.
fetch_weights() {
    "$python_exe" - <<'PY' || echo "[WARN] Could not download the model weights now; myopari will retry on first use."
import os, tempfile
from myopari import _weights as w

target = w.BUNDLED_DIR
os.makedirs(target, exist_ok=True)
if any(f.lower().endswith(".onnx") for f in os.listdir(target)):
    print("[OK] ONNX model weights already in", target)
else:
    print("Downloading ONNX model weights to", target, "...")
    fd, zip_path = tempfile.mkstemp(suffix=".zip", dir=target)
    os.close(fd)
    try:
        w._download(w.WEIGHTS_URL, zip_path, print)
        names = w._extract_onnx(zip_path, target)
        print("[OK] Model weights ready:", ", ".join(names))
    finally:
        os.remove(zip_path)
PY
}

launch() {
    fetch_weights
    echo "Launching napari with myopari..."
    # Also available from the napari menu: Plugins -> myopari -> myopari.
    exec "$python_exe" -m napari -w myopari "$@"
}

# ---------------------------------------------------------------------------
# 2. Already installed? Launch straight away
# ---------------------------------------------------------------------------
if [[ $reinstall -eq 0 && -f "$marker" && -x "$python_exe" ]] \
    && "$python_exe" -c "import napari, myopari" >/dev/null 2>&1; then
    launch "$@"
fi

echo "Setting up myopari with Python $PYTHON_VERSION in $venv_dir ..."

# ---------------------------------------------------------------------------
# 3. uv and the virtual environment
# ---------------------------------------------------------------------------
# Include uv's default install directory, including on subsequent script runs.
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
    if ! command -v curl >/dev/null 2>&1; then
        echo "Error: curl must be installed first." >&2
        exit 1
    fi
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi

if [[ $reinstall -eq 1 ]]; then
    rm -rf -- "$venv_dir"
fi
rm -f "$marker"
uv venv --python "$PYTHON_VERSION" --allow-existing "$venv_dir"
uv_pip=(uv pip install --python "$python_exe")

# ---------------------------------------------------------------------------
# 4. Detect the CUDA version supported by the NVIDIA driver (if any)
# ---------------------------------------------------------------------------
cuda_version=""
cuda_tag=""
if command -v nvidia-smi >/dev/null 2>&1; then
    cuda_version="$(
        nvidia-smi 2>/dev/null \
            | grep -oE 'CUDA( UMD)? Version: [0-9]+\.[0-9]+' \
            | awk 'NR == 1 { print $NF }' || true
    )"
fi

if [[ -n "$cuda_version" ]]; then
    echo "[OK] NVIDIA driver supports CUDA $cuda_version"
    cuda_code=$((10#${cuda_version%%.*} * 100 + 10#${cuda_version#*.}))
    # Newest llama-cpp-python wheel that the installed driver can run.
    if ((cuda_code >= 1108)); then cuda_tag="cu118"; fi
    if ((cuda_code >= 1201)); then cuda_tag="cu121"; fi
    if ((cuda_code >= 1202)); then cuda_tag="cu122"; fi
    if ((cuda_code >= 1203)); then cuda_tag="cu123"; fi
    if ((cuda_code >= 1204)); then cuda_tag="cu124"; fi
    if ((cuda_code >= 1205)); then cuda_tag="cu125"; fi
    if ((cuda_code >= 1300)); then cuda_tag="cu130"; fi
    if ((cuda_code >= 1302)); then cuda_tag="cu132"; fi
else
    echo "[INFO] No NVIDIA GPU / CUDA detected; using the CPU wheel."
fi

# ---------------------------------------------------------------------------
# 5. Dependencies and myopari (from source)
# ---------------------------------------------------------------------------
echo "Installing napari (PySide6 + optional extras)..."
"${uv_pip[@]}" "$NAPARI_SPEC"

install_llama() {
    "${uv_pip[@]}" "$LLAMA_SPEC" --only-binary llama-cpp-python \
        --extra-index-url "$LLAMA_INDEX/$1" --reinstall-package llama-cpp-python
}

echo "Installing llama-cpp-python..."
if [[ -n "$cuda_tag" ]]; then
    echo "[INFO] Using the $cuda_tag wheel"
    if ! install_llama "$cuda_tag" || ! "$python_exe" -c "import llama_cpp" >/dev/null 2>&1; then
        echo "[WARN] CUDA wheel $cuda_tag is not usable here; falling back to the CPU wheel."
        install_llama cpu
    fi
else
    install_llama cpu
fi

echo "Installing myopari from source..."
"${uv_pip[@]}" -e "$project_dir"

touch "$marker"
echo "Installation complete."
launch "$@"
