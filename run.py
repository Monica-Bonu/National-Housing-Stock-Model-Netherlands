"""Run a module of this folder's nhsm package:  python run.py [module] [args]

    python run.py                 # = run_all: model, sensitivity, checks, tables, figures
    python run.py oekobaudat      # rebuild data/manual emission factors from the OEKOBAUDAT export
    python run.py cbs             # download the CBS tables into data/raw (the only download step)

If another copy of nhsm is installed in the Python environment, `python -m nhsm.<module>` imports that
copy. This launcher puts this folder's src/ first, so the code and data of this folder are always used.
"""

import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

import nhsm  # noqa: E402

if Path(nhsm.__file__).resolve().parents[2] != HERE:
    raise SystemExit(f"Imported the wrong nhsm package: {nhsm.__file__}")

if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "run_all"
    module = importlib.import_module(f"nhsm.{name}")
    result = module.main(sys.argv[2:]) if name in ("oekobaudat", "cbs") else module.main()
    sys.exit(result if isinstance(result, int) else 0)
