# myopari-core

Rust kernels for [myopari](https://github.com/QBioImaging/myopari): anisotropic
diffusion, N4 bias field, percentile scaling, crop/resize and mask clean-up. They
give the same results as the NumPy / SciPy / scikit-image / SimpleITK code of
myopari, which is used when this package is not installed or when
`MYOPARI_NO_RUST=1` is set.

`src/n4.rs` is derived from ITK (Copyright NumFOCUS, Apache License 2.0).

Build it into the project's virtual environment, from the repository root:

```bash
.venv/bin/maturin develop --release --uv -m rust/myopari-core/Cargo.toml
```

Test:

```bash
PYO3_PYTHON=$PWD/.venv/bin/python cargo test --no-default-features --manifest-path rust/myopari-core/Cargo.toml
.venv/bin/python -m pytest tests/test_rust_parity.py
```
