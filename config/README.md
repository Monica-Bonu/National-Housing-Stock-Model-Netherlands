# Model settings

`parameters.yaml` holds the choices and assumptions behind the housing stock model. You can read it to see
what the model assumes, or change it to test your own assumptions.

## What is in the file

| Section | What it sets |
|---|---|
| `time`, `files` | Model years and input files |
| `households`, `household_intervals` | CBS household forecast and its 67% interval |
| `stock`, `cohorts`, `demolition` | Dwelling stock in 2025, its age groups and the demolition curve |
| `dwellings_per_household`, `conversions`, `other_withdrawals` | Dwellings per household, converted buildings and dwellings that leave the stock without demolition |
| `floor_area`, `gross_floor_area`, `material_intensity`, `emission_factors` | Floor area, materials and emissions |
| `benchmarks`, `pass_criteria` | Values used to check the results |
| `sensitivity` | Low and high cases for the eleven sensitivity tests |

Most sections name their source. Values calculated from the data, such as the average dwelling size, are not in this
file. They are in `outputs/tables/parameter_register.csv`.

## How to use it

1. Change a value in `parameters.yaml`.
2. Run `python run.py` from the main project folder.
3. Find the new results in `outputs/`. This replaces the existing tables and figures.

The automatic tests compare results with the published ones, so some will fail after a change. That is expected.
