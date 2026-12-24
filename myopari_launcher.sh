#!/usr/bin/env bash
# ============================================================================
# myopari launcher (Linux): install and start napari with myopari
#
# Works on a new machine. It:
#   1. installs the missing system packages (curl, unzip and the libraries Qt
#      needs) with the system package manager (asks for sudo),
#   2. gets the myopari source (the checkout it is in, else downloads it),
#   3. creates a Python 3.13 environment (.venv) with uv,
#   4. installs napari, llama-cpp-python (CPU or CUDA) and myopari,
#      (on a Jetson with JetPack 6.1 or later: Python 3.10, and only the
#      onnxruntime-gpu wheel of the Jetson AI Lab, plus CUDA and cuDNN if the
#      system has none),
#   5. installs the Rust package myopari-core: a ready-made wheel from a
#      "wheels" folder next to this file or in the source if there is one, else
#      the wheel of the GitHub release core-v<version>; without one, it installs
#      a C compiler and Rust and builds it from the source,
#   6. downloads the model weights and launches napari with myopari.
# Later runs launch straight away. If the Rust package cannot be installed,
# myopari still starts, with the slower Python code (same results).
#
# Without a terminal, in the Files app: right-click this file, make it executable
# in Properties (once), then right-click -> "Run as a Program" (see the README).
#
# No uv cache is left behind: uv works in <myopari folder>/.uv-cache, which is
# deleted after the installation. A uv cache that was already on the machine is
# not touched. Rust and cargo keep their files, so a later build is faster.
#
# Outside a checkout, the source goes into ~/myopari. To start again from
# nothing, delete that folder.
#
# Usage:   bash myopari_launcher.sh [--reinstall] [napari arguments...]
#            --reinstall  rebuild the environment (also after a source update)
# Env:     MYOPARI_REPO, MYOPARI_REF          GitHub repository and branch to
#                                             download instead of the default
#          MYOPARI_PYTHON=3.13               Python version of the environment
#                                             (Jetson GPU: only with 3.10)
#          MYOPARI_SETUP_ONLY=1              install, but do not start napari
#
# A GPU needs the NVIDIA driver; this script does not install it.
# myopari-core is never installed by name from PyPI, only from these places.
# ============================================================================
set -euo pipefail

NAPARI_SPEC="napari[pyside6,optional]"
LLAMA_SPEC="llama-cpp-python==0.3.36"
LLAMA_INDEX="https://abetlen.github.io/llama-cpp-python/whl"
PYTHON_VERSION="${MYOPARI_PYTHON:-3.13}"

# NVIDIA Jetson with JetPack 6.1 or later (L4T R36.4+): the GPU is used through
# the onnxruntime-gpu wheel of the Jetson AI Lab, built for Python 3.10. It needs
# CUDA 12 and cuDNN 9; where they are missing, the versions that
# github.com/dusty-nv/jetson-containers pairs with these wheels are installed.
JETSON_INDEX="https://pypi.jetson-ai-lab.io/jp6/cu128/+simple/"
JETSON_ORT_SPEC="onnxruntime-gpu==1.24.0"
CUDA_REPO="https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/arm64"
CUDA_KEY="3bf863cc.pub"
CUDA_SPEC="cuda-libraries-12-8 cuda-compat-12-8"
CUDNN_SPEC="libcudnn9-cuda-12=9.8.0.87-1"
CUDA_COMPAT="/usr/local/cuda-12.8/compat"
jetson_gpu=0
if [[ "$(uname -m)" == aarch64 ]] \
    && grep -qE '^# R36 .*REVISION: ([4-9]|[1-9][0-9])\.' /etc/nv_tegra_release 2>/dev/null; then
    PYTHON_VERSION="${MYOPARI_PYTHON:-3.10}"
    if [[ "$PYTHON_VERSION" == 3.10* ]]; then
        jetson_gpu=1
        # the "optional" extra needs numcodecs, which has no ARM wheel for 3.10
        NAPARI_SPEC="napari[pyside6]"
    fi
fi

# CUDA 12.8 is newer than the JetPack driver: NVIDIA's compatibility libraries
# have to be found first.
use_cuda_compat() {
    if [[ $jetson_gpu -eq 1 && -d "$CUDA_COMPAT" && ":${LD_LIBRARY_PATH:-}:" != *":$CUDA_COMPAT:"* ]]; then
        export LD_LIBRARY_PATH="$CUDA_COMPAT${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
}
use_cuda_compat
# "repository:branch" to download
if [[ -n "${MYOPARI_REPO:-}${MYOPARI_REF:-}" ]]; then
    SOURCES=("${MYOPARI_REPO:-minhnhattrinh312/myopari}:${MYOPARI_REF:-main}")
else
    SOURCES=(minhnhattrinh312/myopari:main)
fi
# GitHub releases with the ready-made wheels of myopari-core (tag core-v<version>)
CORE_RELEASES="https://github.com/${MYOPARI_REPO:-minhnhattrinh312/myopari}/releases/download"
# oldest Rust that builds myopari-core (rust-version in its Cargo.toml)
MIN_RUST_MINOR=85

reinstall=0
if [[ "${1:-}" == "--reinstall" ]]; then
    reinstall=1
    shift
fi

download_dir=""
cache_dir=""   # set only while installing
remove_cache() {
    if [[ -n "$cache_dir" ]]; then rm -rf -- "$cache_dir"; fi
}
on_exit() {
    local status=$?
    if [[ -n "$download_dir" ]]; then rm -rf -- "$download_dir"; fi
    remove_cache
    # a window opened by double-click would close before the message is read
    if [[ $status -ne 0 && -t 0 ]]; then
        echo
        echo "myopari could not start. See the message above."
        read -r -p "Press Enter to close this window." || true
    fi
}
trap on_exit EXIT

is_myopari_dir() {
    [[ -f "$1/pyproject.toml" && -d "$1/src/myopari" ]]
}

# ---------------------------------------------------------------------------
# 1. System packages a new machine may lack
# ---------------------------------------------------------------------------
# Run as administrator; on a desktop the password is asked in a dialog window.
as_root() {
    if [[ $(id -u) -eq 0 ]]; then
        "$@"
    elif [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]] && command -v pkexec >/dev/null 2>&1; then
        pkexec "$@"
    elif command -v sudo >/dev/null 2>&1; then
        sudo "$@"
    else
        echo "Error: run this once as root, or install: $*" >&2
        return 1
    fi
}

# "library file:Debian package", for what Qt loads at start-up
QT_LIBRARIES=(
    libGL.so.1:libgl1 libEGL.so.1:libegl1 libfontconfig.so.1:libfontconfig1
    libdbus-1.so.3:libdbus-1-3 libglib-2.0.so.0:libglib2.0-0
    libxkbcommon-x11.so.0:libxkbcommon-x11-0 libxcb-cursor.so.0:libxcb-cursor0
    libxcb-icccm.so.4:libxcb-icccm4 libxcb-keysyms.so.1:libxcb-keysyms1
    libxcb-shape.so.0:libxcb-shape0 libxcb-image.so.0:libxcb-image0
    libxcb-render-util.so.0:libxcb-render-util0
)

# Everything in one go, so the password is asked only once.
install_system_packages() {
    local missing=() command libraries entry
    for command in curl unzip; do
        command -v "$command" >/dev/null 2>&1 || missing+=("$command")
    done
    if command -v apt-get >/dev/null 2>&1; then
        libraries="$(PATH="$PATH:/sbin:/usr/sbin" ldconfig -p 2>/dev/null || true)"
        for entry in "${QT_LIBRARIES[@]}"; do
            [[ "$libraries" == *"${entry%%:*}"* ]] || missing+=("${entry#*:}")
        done
        if [[ ${#missing[@]} -gt 0 ]]; then
            echo "Installing system packages: ${missing[*]}"
            # a new system may be updating itself: wait for it to finish
            as_root sh -c "apt-get update && apt-get -o DPkg::Lock::Timeout=900 install -y ca-certificates ${missing[*]}"
        fi
        return 0
    fi
    if [[ ${#missing[@]} -gt 0 ]]; then
        echo "Installing system packages: ${missing[*]}"
        if command -v dnf >/dev/null 2>&1; then
            as_root dnf install -y "${missing[@]}" xcb-util-cursor
        elif command -v pacman >/dev/null 2>&1; then
            as_root pacman -Sy --needed --noconfirm "${missing[@]}" xcb-util-cursor
        elif command -v zypper >/dev/null 2>&1; then
            as_root zypper install -y "${missing[@]}" libxcb-cursor0
        else
            echo "Error: unknown package manager. Please install: ${missing[*]}" >&2
            exit 1
        fi
    fi
}

install_c_compiler() {
    command -v cc >/dev/null 2>&1 && return 0
    echo "Installing a C compiler (needed to build the Rust package)..."
    if command -v apt-get >/dev/null 2>&1; then
        as_root sh -c "apt-get update && apt-get -o DPkg::Lock::Timeout=900 install -y build-essential"
    elif command -v dnf >/dev/null 2>&1; then
        as_root dnf install -y gcc
    elif command -v pacman >/dev/null 2>&1; then
        as_root pacman -Sy --needed --noconfirm gcc
    elif command -v zypper >/dev/null 2>&1; then
        as_root zypper install -y gcc
    else
        return 1
    fi
}

# ---------------------------------------------------------------------------
# 2. Locate or download the myopari source
# ---------------------------------------------------------------------------
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if is_myopari_dir "$script_dir"; then
    project_dir="$script_dir"
elif is_myopari_dir "$PWD"; then
    project_dir="$PWD"
else
    project_dir="$HOME/myopari"
fi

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
    if [[ "${MYOPARI_SETUP_ONLY:-0}" == "1" ]]; then
        echo "Setup finished (MYOPARI_SETUP_ONLY=1)."
        exit 0
    fi
    echo "Launching napari with myopari... (keep this window open)"
    # Also available from the napari menu: Plugins -> myopari -> myopari.
    "$python_exe" -m napari -w myopari "$@"
    exit $?
}

# the newest kernel: an older myopari-core does not count as installed
rust_ready() {
    "$python_exe" -c "import myopari_core; myopari_core.aha17_labels" >/dev/null 2>&1
}

# ---------------------------------------------------------------------------
# 3. Already installed? Launch straight away
# ---------------------------------------------------------------------------
# A Jetson set up before its GPU was supported (other Python): set it up again.
if [[ $jetson_gpu -eq 1 && -x "$python_exe" ]] \
    && ! "$python_exe" -c "import sys; sys.exit(sys.version_info[:2] != (3, 10))" >/dev/null 2>&1; then
    reinstall=1
fi
if [[ $reinstall -eq 0 && -f "$marker" && -x "$python_exe" ]] \
    && "$python_exe" -c "import napari, myopari" >/dev/null 2>&1 && rust_ready; then
    launch "$@"
fi

install_system_packages

download_source() {
    local source repo ref part number=0
    # Keep extraction on the same filesystem as the destination.
    download_dir="$(mktemp -d "$(dirname "$project_dir")/.myopari-download.XXXXXX")"
    for source in "${SOURCES[@]}"; do
        repo="${source%%:*}"
        ref="${source#*:}"
        number=$((number + 1))
        part="$download_dir/$number"
        mkdir "$part"
        echo "Downloading myopari ($repo, $ref)..."
        curl -fL --retry 3 "https://github.com/$repo/archive/$ref.zip" -o "$part/myopari.zip" || continue
        unzip -q "$part/myopari.zip" -d "$part"
        if compgen -G "$part/myopari-*/rust/myopari-core/Cargo.toml" >/dev/null; then
            mv "$part"/myopari-*/ "$project_dir"
            return 0
        fi
    done
    echo "Error: could not download the myopari source with the Rust code." >&2
    echo "       Check the internet connection, then try again." >&2
    return 1
}

if [[ ! -d "$project_dir" ]]; then
    download_source
fi

if ! is_myopari_dir "$project_dir"; then
    echo "Error: $project_dir is not a myopari source folder." >&2
    exit 1
fi
core_dir="$project_dir/rust/myopari-core"
if [[ ! -f "$core_dir/Cargo.toml" ]]; then
    echo "Error: $project_dir has no rust/myopari-core folder, so it has no Rust code." >&2
    echo "       Delete or rename that folder, then start again." >&2
    exit 1
fi

cd "$project_dir"
echo "Setting up myopari with Python $PYTHON_VERSION in $venv_dir ..."

# ---------------------------------------------------------------------------
# 4. uv and the virtual environment
# ---------------------------------------------------------------------------
# Include uv's default install directory, including on subsequent script runs.
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi

if [[ $reinstall -eq 1 ]]; then
    rm -rf -- "$venv_dir"
fi
rm -f "$marker"
# A cache of our own, deleted afterwards. Same disk as the environment, so the
# files are hard-linked, not copied, and stay when the cache is removed.
cache_dir="$project_dir/.uv-cache"
export UV_CACHE_DIR="$cache_dir"
export UV_LINK_MODE=hardlink   # a symlink would break with the cache deleted
uv venv --python "$PYTHON_VERSION" --allow-existing "$venv_dir"
uv_pip=(uv pip install --python "$python_exe")

# ---------------------------------------------------------------------------
# 5. Detect the CUDA version supported by the NVIDIA driver (if any)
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
# the CUDA wheels of llama-cpp-python are for PCs: on a Jetson, use the CPU one
if [[ $jetson_gpu -eq 1 ]]; then cuda_tag=""; fi

# ---------------------------------------------------------------------------
# 6. Dependencies and myopari (from source)
# ---------------------------------------------------------------------------
echo "Installing $NAPARI_SPEC..."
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
myopari_args=(-e "$project_dir")
if [[ $jetson_gpu -eq 1 ]]; then
    # myopari asks for the CPU package "onnxruntime" on ARM: leave it out, the
    # Jetson wheel takes its place
    mkdir -p "$cache_dir"
    echo "onnxruntime ; sys_platform == 'never'" > "$cache_dir/jetson-overrides.txt"
    myopari_args+=(--override "$cache_dir/jetson-overrides.txt")
fi
"${uv_pip[@]}" "${myopari_args[@]}"

# Install what is missing of CUDA and cuDNN, from NVIDIA's repository for Jetson.
install_jetson_cuda() {
    local libraries packages=""
    libraries="$(PATH="$PATH:/sbin:/usr/sbin" ldconfig -p 2>/dev/null || true)"
    if [[ "$libraries" != *libcudart.so.12* || "$libraries" != *libcublas.so.12* \
        || "$libraries" != *libcufft.so.11* ]]; then
        packages="$CUDA_SPEC"
    fi
    if [[ "$libraries" != *libcudnn.so.9* ]]; then
        packages="$packages $CUDNN_SPEC"
    fi
    [[ -n "$packages" ]] || return 0
    echo "Installing from NVIDIA (a large download): $packages"
    mkdir -p "$cache_dir"
    curl -fsSL --retry 3 "$CUDA_REPO/$CUDA_KEY" -o "$cache_dir/nvidia-cuda.asc" || return 1
    # the repository is added for this installation only
    as_root sh -c '
        key=/usr/share/keyrings/myopari-cuda.asc
        list=/etc/apt/sources.list.d/myopari-cuda.list
        install -m 644 "$1" "$key" || exit 1
        echo "deb [signed-by=$key] $2/ /" > "$list"
        apt-get update &&
            apt-get -o DPkg::Lock::Timeout=900 install -y --no-install-recommends $3
        status=$?
        rm -f "$list" "$key"
        exit $status
    ' sh "$cache_dir/nvidia-cuda.asc" "$CUDA_REPO" "$packages"
}

# Run a one-convolution model, so that cuDNN is used too. In its own process:
# a build that does not fit the machine can crash it.
# Exit status: 0 on the GPU, 3 if the wheel works but only on the CPU.
gpu_works() {
    "$python_exe" - >/dev/null <<'PY'
import base64, sys
import numpy as np
import onnxruntime as ort

model = base64.b64decode(
    "CAc6gwEKDwoBeAoBdxIBeSIEQ29udhIBZyozCAEIAQgDCAMQAUIBd0okAACAPwAAgD8AAIA/"
    "AACAPwAAgD8AAIA/AACAPwAAgD8AAIA/WhsKAXgSFgoUCAESEAoCCAEKAggBCgIICAoCCAhi"
    "GwoBeRIWChQIARIQCgIIAQoCCAEKAggGCgIIBkIECgAQDQ=="
)
session = ort.InferenceSession(
    model, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
)
session.run(None, {"x": np.zeros((1, 1, 8, 8), np.float32)})
sys.exit(0 if session.get_providers()[0] == "CUDAExecutionProvider" else 3)
PY
}

# The Jetson wheel also runs on the CPU. The CPU package of PyPI is only used if
# the wheel cannot be installed or does not run here at all.
install_jetson_onnxruntime() {
    local status=1
    install_jetson_cuda || echo "[WARN] Could not install CUDA and cuDNN."
    use_cuda_compat
    echo "Installing $JETSON_ORT_SPEC for the Jetson..."
    uv pip uninstall --python "$python_exe" onnxruntime >/dev/null 2>&1 || true
    # its dependencies from PyPI, the wheel itself from the Jetson AI Lab
    if "${uv_pip[@]}" flatbuffers packaging protobuf sympy \
        && "${uv_pip[@]}" --no-deps --reinstall-package onnxruntime-gpu \
            --index-url "$JETSON_INDEX" "$JETSON_ORT_SPEC"; then
        status=0
        gpu_works || status=$?
    fi
    case $status in
        0) echo "[OK] ONNX Runtime uses the Jetson GPU." ;;
        3) echo "[WARN] The Jetson GPU cannot be used; myopari runs on the CPU." ;;
        *)
            echo "[WARN] The Jetson wheel does not work here; using the CPU build of ONNX Runtime."
            uv pip uninstall --python "$python_exe" onnxruntime-gpu
            "${uv_pip[@]}" --reinstall-package onnxruntime onnxruntime
            ;;
    esac
}

if [[ $jetson_gpu -eq 1 ]]; then
    install_jetson_onnxruntime
fi

# ---------------------------------------------------------------------------
# 7. The Rust package: a ready-made wheel, else build it
# ---------------------------------------------------------------------------
install_core_wheel() {
    local folder
    for folder in "$script_dir/wheels" "$project_dir/wheels"; do
        compgen -G "$folder/myopari_core-*.whl" >/dev/null || continue
        echo "Installing myopari-core from $folder ..."
        # --no-index: only the files in this folder; uv picks the right platform
        if "${uv_pip[@]}" --no-index --no-deps --find-links "$folder" \
            --reinstall-package myopari-core myopari-core && rust_ready; then
            return 0
        fi
        echo "[WARN] No usable wheel for this machine in $folder."
    done
    return 1
}

# The published wheel of this version of the Rust code: no compiler needed.
install_core_release() {
    local version
    # a git checkout may have local changes to the Rust code: build those
    [[ -e "$project_dir/.git" ]] && return 1
    version="$(sed -nE 's/^version = "([^"]+)".*/\1/p' "$core_dir/Cargo.toml" | head -n 1)"
    echo "Downloading myopari-core $version..."
    "${uv_pip[@]}" --no-index --no-deps --find-links "$CORE_RELEASES/core-v$version/index.html" \
        --reinstall-package myopari-core --refresh-package myopari-core "myopari-core==$version" \
        && rust_ready
}

rust_is_recent() {
    local minor
    minor="$(cargo --version 2>/dev/null | sed -nE 's/^cargo 1\.([0-9]+)\..*/\1/p')"
    [[ -n "$minor" ]] && ((minor >= MIN_RUST_MINOR))
}

build_core() {
    install_c_compiler || return 1
    export PATH="$HOME/.cargo/bin:$PATH"
    if ! rust_is_recent; then
        if command -v rustup >/dev/null 2>&1; then
            rustup toolchain install stable --profile minimal || return 1
        else
            echo "Installing Rust (rustup)..."
            curl --proto '=https' --tlsv1.2 -sSfL https://sh.rustup.rs \
                | sh -s -- -y --profile minimal --no-modify-path || return 1
        fi
        export RUSTUP_TOOLCHAIN=stable
    fi
    echo "Building myopari-core (a few minutes)..."
    "${uv_pip[@]}" --reinstall-package myopari-core --refresh-package myopari-core "$core_dir"
}

if install_core_wheel || install_core_release || { build_core && rust_ready; }; then
    echo "[OK] Rust kernels installed."
    touch "$marker"
else
    echo "[WARN] The Rust package could not be installed. myopari starts with the"
    echo "       slower Python code (same results); the next start tries again."
fi
remove_cache
echo "Installation complete."
launch "$@"
