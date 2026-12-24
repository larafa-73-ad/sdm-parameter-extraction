# sdm-parameter-extraction
Code and per-run results for SDM parameter extraction benchmark (PSO, GA, GWO, L-SHADE, CMA-ES)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25559111.svg)](https://doi.org/10.5281/zenodo.25559111)

# SDM parameter extraction benchmark — MS-LM vs metaheuristics

Code and per-run results for the single-diode model (SDM) parameter
extraction benchmark comparing multi-start bounded least squares (MS-LM)
with five metaheuristics (PSO, GA, GWO, L-SHADE, CMA-ES) on four
Sandia PV-IV-EL modules.

## Data

Download the Sandia PV-IV-EL dataset from OSTI (ID 1466434):
https://www.osti.gov/biblio/1466434

## Files

- `benchmark_4_logRsh.ipynb` — v1 notebook (5 metaheuristics, 4 modules, 600 runs)
- `benchmark_5_MSLM.py` — v2 script (5 metaheuristics + MS-LM, 120 MS-LM runs)
- `runs.csv` — per-run results (RMSE, parameters, time)
- `runs_mslm.csv` — per-run results (120 MS-LM runs)
## Reproducing

    python benchmark_5_MSLM.py

## Key results

- MS-LM reaches the lowest RMSE found on each module in 120/120 runs
- CMA-ES ranks first among metaheuristics (63–83% success rate)
- L-SHADE second (27–43%)
- PSO, GA, GWO: ≤ 3.3%

See the manuscript for details and the external validation on RTC France
and Photowatt PWP201 benchmarks.
