# Cargo forecasts and staff scheduling for sorting centers

This repository contains the correction experiments for 57 sorting centers. The [daily comparison](results/forecast/comparison/daily.csv) and [hourly comparison](results/forecast/comparison/hourly.csv) each report eleven models. [Methods and changes to Table 8](code/forecast/comparison/README.md) describes the revised CNN, the RBF network and the correspondence with the published models.

| Task | Observations available at prediction time | Lowest MAE | Lowest RMSE | Highest mean R² |
| --- | --- | --- | --- | --- |
| Daily, days 87–122 | First 86 days plus observations through the previous day | LSTM (2020.51) | LSTM (3417.37) | LSTM (0.3794) |
| Hourly, hours 506–720 | First 505 hours only, one fixed origin | RF (117.13) | SARIMA-LSTM (168.26) | SARIMA-LSTM (0.6325) |

MAE and RMSE are in pieces. Each metric is computed per station and seed, averaged equally over stations and then over the available seeds. The original study used interpolation to correct anomalous observations. To give every model the same data in this reproduction, we retained all observed cargo volumes, including outliers, at all 57 stations. The two tasks have different horizons and information sets.

## Check the saved results

Run these commands from the repository root with Python 3.10 and the pinned dependencies. The first check uses stored predictions and metric records to verify both tables, calculate mean ranks and reproduce the statistical comparisons. No training is needed for these checks.

```bash
python -m pip install -r requirements.txt
python code/forecast/comparison/build_tables.py
python code/optimization/validate_results.py
```

For an optional pixel comparison in a temporary directory, install the plotting check dependencies. Exact matches depend on the rendering environment, including Times New Roman.

```bash
python -m pip install -r code/forecast/comparison/figure-requirements.txt
python code/forecast/comparison/verify_figures.py
```

## Reproduce the experiments

The commands below use new output paths. Choose unused paths for each run. The first command reruns the six additional baselines. The remaining commands rerun the five reference models and combine both sets. For a check against the archived reference results, run only the first command and then use `python code/forecast/comparison/build_tables.py --baselines rerun/baselines.csv.gz`.

```bash
python code/forecast/comparison/run_baselines.py --workers 4 --output rerun/baselines.csv.gz
python code/forecast/daily/run_five_models.py --workers 4 --save-pred --outdir rerun/daily
python code/forecast/pure_runner.py --datasets hourly --device cpu --output rerun/hourly
python code/forecast/comparison/build_tables.py --baselines rerun/baselines.csv.gz --daily rerun/daily/station_metrics.csv --hourly rerun/hourly/pure_metrics.csv --output rerun/comparison
```

The daily reference runner selects CUDA when available. To request CPU execution, set `TORCH_DEVICE=cpu` in the environment before running it. In PowerShell use `$env:TORCH_DEVICE='cpu'`. Results may vary across devices and software builds.

## Code and records

- [Forecasting](code/forecast/) contains the [daily reference models](code/forecast/daily/METHODS.md), the hourly implementation and the [additional baselines and checks](code/forecast/comparison/).
- [Comparison results](results/forecast/comparison/) contains two summary tables, seed and station results, and point forecasts for the six additional baselines.
- [Daily figures](results/forecast/daily/figures/) show LSTM. [Hourly figures](results/forecast/hourly/figures/) show SARIMA-LSTM. The red line is the mean of three predictions. The tables average the three sets of metrics separately. The original plot scripts regenerate the archived visuals in place.
- [Input data](data/) and the original five-model records under [daily](results/forecast/daily/), [hourly](results/forecast/hourly/) and [pure.csv](results/forecast/pure.csv) remain available. The root files `SOURCE_MANIFEST.json` and `VALIDATION.json` retain the earlier forecast records and include updated SC1 input hashes and validation results.
- [SC1 scheduling](code/optimization/README.md) uses [168 hourly SARIMA-LSTM forecasts](data/SC1_forecast.csv) for hours 721–888. The [seven-day schedule](results/SC1/daily_summary.csv) requires **1,200 regular and 443 temporary worker-days**, or **1,643 in total**. Each of the [200 regular employees](results/SC1/employee_schedule.csv) works six days. The model allows [cross-day shifts with no break](results/SC1/shift_transitions.csv), so this research schedule requires a rest constraint before operational use.
- The [supplementary gate](supplementary/dual_threshold_gate/) stays separate from the correction tables and figures.
