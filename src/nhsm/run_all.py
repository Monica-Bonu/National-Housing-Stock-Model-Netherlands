"""Rebuild every output from the data in one command:  python run.py   (or python run.py run_all)

Steps: read and check the inputs -> central run (S0-S3) -> sensitivity reruns -> checks -> CSV tables -> figures.
Nothing is downloaded: every input is read from data/ (file names in config/parameters.yaml, `files:`).
"""

from __future__ import annotations

import sys

from . import figures, inputs, model, outputs, sensitivity
from .checks import run_checks


def main() -> int:
    data = inputs.load_data()
    base = model.central_settings(data.cfg)
    res = model.run(data, base)
    sens = sensitivity.run(data, base)
    chk = run_checks(data, res)
    outputs.write_all(data, res, sens, chk)
    figures.make_all(res, sens, data)

    print(f"lambda = {res.lam:.2f} yr (mean lifetime {res.mean_lifetime:.1f} yr), r = {res.r.iloc[0]:.5f}")
    for metric in ("new_dwellings", "mass_t_all", "emissions_total_tco2e"):
        if metric in res.attribution:
            cs = model.cumulative_split(res, metric)
            p, s = cs["parts"], cs["shares"]
            print(f"{metric:>18}: S1 = {p['total_S1']:,.0f} | replacement {s['replacement']:.1%}, "
                  f"household size {s['household_size']:.1%}, population {s['population']:.1%}")
    print(chk[["check", "result"]].to_string(index=False))
    return 0 if (chk["result"] != "FAIL").all() else 1


if __name__ == "__main__":
    sys.exit(main())
