"""NATA-Net ONNX weights: located locally, downloaded on first use.

The weights are too large for PyPI, so they are published as a GitHub release
asset. The first time a model is needed and its file is missing, the zip is
downloaded, the ``.onnx`` files are extracted and the zip is deleted.

Search order for the weights directory:

1. ``$MYOPARI_WEIGHTS_DIR`` if set (always used, and downloaded into if needed);
2. ``Resources/onnx`` inside the package, if it already holds the file
   (development checkout);
3. the per-user data folder (default download location, always writable):
   ``~/.local/share/myopari/onnx`` on Linux,
   ``%LOCALAPPDATA%\\myopari\\onnx`` on Windows,
   ``~/Library/Application Support/myopari/onnx`` on macOS;
4. ``~/.myopari/onnx``, where versions 1.0.0 and 1.0.1 downloaded the weights
   (still read so that nobody downloads them twice).
"""

import os
import shutil
import tempfile
import threading
import urllib.request
import zipfile

from platformdirs import user_data_dir

WEIGHTS_URL = "https://github.com/QBioImaging/myopari/releases/download/v1.0.2/NATA-Net_onnx.zip"

ENV_VAR = "MYOPARI_WEIGHTS_DIR"
BUNDLED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Resources", "onnx")
USER_DIR = os.path.join(user_data_dir("myopari", appauthor=False), "onnx")
LEGACY_DIR = os.path.join(os.path.expanduser("~"), ".myopari", "onnx")  # myopari 1.0.0 / 1.0.1

_lock = threading.Lock()


def _download_dir():
    return os.environ.get(ENV_VAR) or USER_DIR


def find_weight(filename):
    """Path of an already available weight file, or None."""
    candidates = []
    if os.environ.get(ENV_VAR):
        candidates.append(os.environ[ENV_VAR])
    candidates += [BUNDLED_DIR, USER_DIR, LEGACY_DIR]
    for directory in candidates:
        path = os.path.join(directory, filename)
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            return path
    return None


def _download(url, dest, log):
    request = urllib.request.Request(url, headers={"User-Agent": "myopari"})
    with urllib.request.urlopen(request, timeout=60) as response, open(dest, "wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        next_report = 10  # percent
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total and done * 100 // total >= next_report:
                log(f"  downloaded {done * 100 // total}% ({done / 1e6:.0f}/{total / 1e6:.0f} MB)")
                next_report = done * 100 // total + 10


def _extract_onnx(zip_path, target_dir):
    """Extract every ``.onnx`` of the zip flat into `target_dir`.

    Only the base name of each member is used, so a crafted archive cannot
    write outside `target_dir`, and the zip may or may not have a top folder.
    """
    names = []
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            name = os.path.basename(member.filename)
            if member.is_dir() or not name.lower().endswith(".onnx"):
                continue
            partial = os.path.join(target_dir, name + ".part")
            with archive.open(member) as src, open(partial, "wb") as dst:
                shutil.copyfileobj(src, dst)
            os.replace(partial, os.path.join(target_dir, name))  # atomic
            names.append(name)
    return names


def ensure_weight(filename, log=print):
    """Return the path of weight `filename`, downloading the weights if missing.

    Raises RuntimeError if the download fails or the file is not in the zip.
    """
    path = find_weight(filename)
    if path:
        return path

    with _lock:  # one download at a time
        path = find_weight(filename)  # another thread may have just finished
        if path:
            return path

        target_dir = _download_dir()
        os.makedirs(target_dir, exist_ok=True)
        log(f"Model weights not found. Downloading them once from {WEIGHTS_URL} (internet needed)...")
        fd, zip_path = tempfile.mkstemp(suffix=".zip", dir=target_dir)
        os.close(fd)
        try:
            _download(WEIGHTS_URL, zip_path, log)
            log("Unzipping model weights...")
            names = _extract_onnx(zip_path, target_dir)
        except Exception as exc:
            raise RuntimeError(
                f"Could not download the model weights from {WEIGHTS_URL}: {exc}. "
                f"Connect to the internet, or download the zip manually and unzip "
                f"its .onnx files into {target_dir}."
            ) from exc
        finally:
            if os.path.exists(zip_path):
                os.remove(zip_path)  # the zip is no longer needed

        log(f"Model weights ready in {target_dir} ({len(names)} files).")

    path = find_weight(filename)
    if not path:
        raise RuntimeError(f"{filename} is not in the downloaded weights archive ({WEIGHTS_URL}).")
    return path
