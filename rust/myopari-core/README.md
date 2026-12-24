# myopari-core

Rust kernels for [myopari](https://github.com/QBioImaging/myopari): anisotropic
diffusion, N4 bias correction, percentile scaling, crop/resize, mask clean-up,
temporal smoothing, the AHA 17-segment geometry and the report's voxel counts.
They give the results of the NumPy / SciPy / scikit-image / SimpleITK code of
myopari (on ARM64 the N4 bias correction differs very slightly), which is used
when this package is not installed or when `MYOPARI_NO_RUST=1` is set.

`src/n4.rs` and `src/itk.rs` are derived from ITK (Copyright NumFOCUS, Apache
License 2.0).

Ready-made wheels are in the `core-v<version>`
[releases](https://github.com/minhnhattrinh312/myopari/releases); see the
[main README](https://github.com/minhnhattrinh312/myopari#readme) to install one.

Build it into the project's virtual environment, from the repository root, with
[Rust](https://rustup.rs) installed:

```bash
uv pip install maturin
.venv/bin/maturin develop --release --uv -m rust/myopari-core/Cargo.toml
```

Test:

```bash
PYO3_PYTHON=$PWD/.venv/bin/python cargo test --no-default-features --manifest-path rust/myopari-core/Cargo.toml
.venv/bin/python -m pytest tests/test_rust_parity.py
```
