"""Shared first cell of the notebooks.

A notebook puts `src/` of the project folder first on the path, imports nhsm and then calls `setup(ROOT)`:

    ROOT = Path.cwd().resolve().parent
    sys.path.insert(0, str(ROOT / "src"))
    from nhsm.notebook import Markdown, display, np, pd, pytest, setup, source
    data, cfg = setup(ROOT)
"""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from IPython.display import Code, Markdown, display

import nhsm

from . import inputs, style

__all__ = ["Markdown", "display", "np", "pd", "pytest", "setup", "source"]


def setup(root: Path):
    """Check that nhsm is this folder's package, switch on autoreload and sharp inline figures, apply the
    figure style and read every input once (pandera checks). Returns (data, cfg)."""
    root = Path(root).resolve()
    pkg = Path(nhsm.__file__).resolve()
    if not pkg.is_relative_to(root):
        raise ImportError(f"wrong nhsm package: {pkg} is not in {root}")
    try:
        ip = get_ipython()  # noqa: F821  (defined inside IPython/Jupyter only)
    except NameError:
        ip = None
    if ip is not None:
        if "autoreload" not in ip.extension_manager.loaded:
            ip.run_line_magic("load_ext", "autoreload")
        ip.run_line_magic("autoreload", "2")
        ip.run_line_magic("config", "InlineBackend.figure_formats = ['retina']")
    style.apply()                       # seaborn theme, final figure width (16 cm), one colour table
    data = inputs.load_data()           # every CBS and manual file, read once and checked
    print(f"nhsm {nhsm.__version__} from {pkg.parent.relative_to(root)}")
    return data, data.cfg


def source(obj) -> None:
    """Show the code of a package function (like %psource, but kept in the saved notebook)."""
    display(Code(inspect.getsource(obj), language="python"))
