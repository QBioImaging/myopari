"""Optional Rust versions of the pre/post-processing functions.

The Rust code is in the separate package ``myopari-core`` (``rust/myopari-core``
in the repository). Without it, or with the environment variable
``MYOPARI_NO_RUST=1``, the Python functions run; both give the same results.
"""

import functools
import inspect
import os

import numpy as np

core = None
if os.environ.get("MYOPARI_NO_RUST", "").strip().lower() in ("", "0", "false"):
    try:
        import myopari_core as core
    except ImportError:
        pass


def accelerated(*dtypes, ndim=3):
    """Run the ``myopari_core`` function of the same name instead, if possible.

    The Rust version is called with the same arguments, defaults included. It is
    used when the first argument is a non-empty array of `ndim` dimensions and
    of one of the `dtypes`. The Python version stays available as
    ``function.__wrapped__``.
    """
    dtypes = tuple(np.dtype(d) for d in dtypes)

    def decorate(python):
        # an older myopari_core may not have every function
        rust = getattr(core, python.__name__.lstrip("_"), None)
        if rust is None:
            rust = python
        signature = inspect.signature(python)

        @functools.wraps(python)
        def wrapper(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            array = next(iter(bound.arguments.values()))
            usable = (
                isinstance(array, np.ndarray)
                and array.ndim == ndim
                and array.size > 0
                and array.dtype in dtypes
            )
            # every accelerated function takes plain arguments (no * or **)
            return (rust if usable else python)(**bound.arguments)

        return wrapper

    return decorate
