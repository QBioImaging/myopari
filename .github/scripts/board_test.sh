#!/usr/bin/env bash
# Run inside a container of a board's operating system, as root: install myopari
# with its launcher, then check that it works there. The results are printed as
# annotations, so they show on the summary page of the run.
set -uo pipefail
export DEBIAN_FRONTEND=noninteractive
export MYOPARI_SETUP_ONLY=1
failed=0

# annotate notice|error title   (the text comes from stdin)
annotate() {
    local text title="$BOARD - $2"
    title="${title//,/%2C}"  # a comma would end the title
    text="$(tail -c 3500)"
    text="${text//'%'/%25}"
    text="${text//$'\r'/}"
    text="${text//$'\n'/%0A}"
    echo "::$1 title=$title::$text"
}

# what the desktop of the board already has and Qt needs
apt-get update -qq >/dev/null
apt-get install -y -qq libegl1 libgl1 libgl1-mesa-dri libxkbcommon0 libxkbcommon-x11-0 \
    libdbus-1-3 libfontconfig1 libglib2.0-0 libxcb-cursor0 libxcb-icccm4 libxcb-keysyms1 \
    libxcb-shape0 libxcb-xinerama0 libxcb-randr0 libxcb-render-util0 libxcb-image0 \
    xvfb xauth fonts-dejavu-core >/dev/null || echo "some desktop libraries are missing"

# A container has no Jetson release file. With one, the launcher takes its Jetson
# path: it installs CUDA, cuDNN and the Jetson GPU wheel of ONNX Runtime, which
# finds no GPU here and so runs on the CPU.
if [[ -n "${TEGRA_RELEASE:-}" ]]; then
    echo "$TEGRA_RELEASE" > /etc/nv_tegra_release
    # every Jetson has this package of Jetson Linux, and CUDA depends on it:
    # an empty stand-in
    mkdir -p /tmp/l4t-core/DEBIAN
    printf 'Package: nvidia-l4t-core\nVersion: 36.4.3\nArchitecture: arm64\nMaintainer: ci\nDescription: stand-in\n' \
        > /tmp/l4t-core/DEBIAN/control
    dpkg-deb -b /tmp/l4t-core /tmp/l4t-core.deb >/dev/null && dpkg -i /tmp/l4t-core.deb >/dev/null ||
        echo "could not make the stand-in" | annotate error "nvidia-l4t-core"
fi

# a copy without .git, so the launcher installs like on a user's computer
cp -r /src /root/co
rm -rf /root/co/.git
cd /root

start=$SECONDS
if ! bash co/myopari_launcher.sh > launcher.log 2>&1; then
    cat launcher.log
    grep -vE '^\s*$' launcher.log | tail -25 | annotate error "launcher failed"
    exit 1
fi
install_time=$((SECONDS - start))
cat launcher.log

cd /root/co
python=.venv/bin/python
uv=/root/.local/bin/uv
{
    echo "installed in ${install_time} s, .venv $(du -sh .venv | cut -f1)"
    ldd --version | head -1
    "$python" --version
    grep -E '^\[OK\]|^\[WARN\]|^\[INFO\]' /root/launcher.log | cut -c1-160
    "$uv" pip list --python "$python" 2>/dev/null |
        grep -iE '^(myopari|onnxruntime|pyside6-essentials|numpy|simpleitk|llama|napari |nvidia)' | tr -s ' '
} | annotate notice "installed"
if [[ ! -f .venv/.myopari_installed ]]; then
    echo "the Rust package is not installed" | annotate error "no Rust"
    failed=1
fi

if [[ -n "${TEGRA_RELEASE:-}" ]]; then
    packages="$("$uv" pip list --python "$python" 2>/dev/null)"
    libraries="$(ldconfig -p | grep -E 'libcu(dart|blas|fft|dnn)\.so' || true)"
    echo "$libraries" | annotate notice "CUDA libraries"
    # the Jetson wheel alone, and the libraries it loads
    if ! "$python" --version | grep -q ' 3\.10\.' ||
        ! echo "$packages" | grep -q '^onnxruntime-gpu ' ||
        echo "$packages" | grep -q '^onnxruntime ' ||
        [[ "$libraries" != *libcudart.so.12* || "$libraries" != *libcublas.so.12* ||
            "$libraries" != *libcufft.so.11* || "$libraries" != *libcudnn.so.9* ]] ||
        ! grep -q 'The Jetson GPU cannot be used' /root/launcher.log; then
        grep -iE 'jetson|nvidia|onnxruntime|python 3|^E:' /root/launcher.log | annotate error "Jetson setup"
        failed=1
    fi
elif "$uv" pip list --python "$python" 2>/dev/null | grep -qiE '^(nvidia-|onnxruntime-gpu)'; then
    echo "CUDA packages were installed on an ARM board" | annotate error "CUDA packages"
    failed=1
fi

"$uv" pip install -q --python "$python" pytest
QT_QPA_PLATFORM=offscreen "$python" -m pytest tests --tb=short -p no:warnings > pytest.log 2>&1
if [[ $? -eq 0 ]]; then
    tail -1 pytest.log | annotate notice "tests passed"
else
    failed=1
    grep -E '^FAILED|passed|failed' pytest.log | annotate error "tests failed"
    grep -E '^E |^tests/|^_{5,}' pytest.log | head -60 | annotate error "test details"
fi
cat pytest.log

if xvfb-run -a "$python" -c '
import napari
viewer = napari.Viewer(show=True)
viewer.window.add_plugin_dock_widget("myopari")
print("napari opens with the myopari widget")
' > gui.log 2>&1; then
    tail -1 gui.log | annotate notice "window"
else
    failed=1
    tail -20 gui.log | annotate error "napari does not open"
fi
cat gui.log

if "$python" /src/.github/scripts/e2e_compare.py data/ACDC2017_test/patient101_4d.nii.gz > e2e.log 2>&1; then
    grep -v '^\[' e2e.log | annotate notice "Rust and Python agree"
else
    failed=1
    grep -v '^\[' e2e.log | tail -30 | annotate error "Rust and Python differ"
fi
cat e2e.log

exit "$failed"
