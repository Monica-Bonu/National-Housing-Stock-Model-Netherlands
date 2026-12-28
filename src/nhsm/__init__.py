"""National Housing Stock Model (NHSM) for the Netherlands, 2025-2050.

A stock-driven dynamic housing stock model. Private households set the
dwelling stock that is needed; the model calculates the new construction
required to reach it, the materials that construction needs, and the
cradle-to-gate (EN 15978 A1-A3) embodied emissions of those materials.
"""

from pathlib import Path

__version__ = "3.0.0"

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config"
DATA_RAW = ROOT / "data" / "raw"
DATA_MANUAL = ROOT / "data" / "manual"
DATA_SOURCES = ROOT / "data" / "sources"
OUT_TABLES = ROOT / "outputs" / "tables"
OUT_FIGURES = ROOT / "outputs" / "figures"
