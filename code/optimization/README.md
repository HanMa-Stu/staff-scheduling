# SC1 seven-day schedule using SARIMA-LSTM

This case uses the [SC1 hourly observations](../../data/hourly/SC1.csv) and the same two-stage genetic algorithms as the earlier schedule. The [hourly comparison](../../results/forecast/comparison/hourly.csv) evaluates hours 506–720 at 57 centers. The scheduling case prioritizes larger prediction errors and uses SARIMA-LSTM because it had the lowest mean hourly RMSE. The choice does not establish statistical superiority over RF or demonstrate cost savings.

## Input for the seven-day schedule

SARIMA-LSTM was refitted to all 720 observed hours of SC1. At a fixed origin, it forecast hours 721–888 recursively without future observations. The run used seed label 42 and training seed 20042. SARIMA selected (1,1,1) × (1,0,1) with period 24. A two-layer LSTM with 128 units per layer predicted residuals from a 48-hour window.

The [168 forecasts](../../data/SC1_forecast.csv) sum to 310,292.68 items before rounding to whole items. The optimizer reads the unrounded `y_pred_for_schedule` column. Every raw prediction was nonnegative. [Forecast metadata](../../results/SC1/forecast_run.json) records the fit, seeds, versions and input hashes. In the [solver summary](../../results/SC1/summary.json), `forecast_retrained: false` refers to the optimizer, which reads the saved file. The forecast step records `forecast_retrained: true`.

## Verified results

| Day | Regular | Temporary | Total |
| --- | ---: | ---: | ---: |
| 1 | 172 | 68 | 240 |
| 2 | 175 | 63 | 238 |
| 3 | 171 | 66 | 237 |
| 4 | 170 | 65 | 235 |
| 5 | 170 | 63 | 233 |
| 6 | 170 | 61 | 231 |
| 7 | 172 | 57 | 229 |
| **Worker-days** | **1,200** | **443** | **1,643** |

- [Table C3](../../results/SC1/shift_counts.csv) uses the first six rows. The two stages agree on all 42 shifts. Day 1 regular counts are **20, 21, 20, 20, 18, 73** in shift order. All 68 temporary workers on day 1 are assigned to S6.
- [Table C4](../../results/SC1/day1_staff_ids.csv) lists the 172 regular employees on duty on day 1. The [weekly roster](../../results/SC1/employee_schedule.csv) uses model IDs 1–200 and `OFF` for rest. Each employee works six days with at most one shift per day. Temporary staff are represented by counts.
- Shifts are S1 00:00–08:00, S2 05:00–13:00, S3 08:00–16:00, S4 12:00–20:00, S5 14:00–22:00 and S6 16:00–24:00.

**Operational limitation.** The model has no minimum rest interval between days. The [handover audit](../../results/SC1/shift_transitions.csv) identifies 44 direct S6-to-S1 transitions involving 39 employees across the six boundaries within the week. A deployment would require adding a rest constraint and solving again. The reported solution is feasible under the stated constraints and carries no global optimality guarantee.

## Reproduction

Run from the repository root. Use Python 3.10 with the [pinned dependencies](../../requirements.txt). To check the stored forecast and assignments without training or optimization, run the following commands.

```bash
python code/optimization/validate_results.py
python code/optimization/audit_SC1.py
```

The [validator](../../results/SC1/validation.json) checks the input hash, staffing, attendance, shift IDs and Eqs. (25) and (29). The [additional audit](../../results/SC1/audit.json) reconstructs the [42 cumulative capacity checks](../../results/SC1/checkpoints.csv) and reports zero-rest transitions. At the first five checkpoints, cumulative capacity cannot exceed cumulative demand. At 24:00 it must cover the day’s demand. This permits a backlog within the day.

To reproduce just the schedule using the saved forecast, run the next two commands. The validator compares four CSV files and the solver summary against the published results.

```bash
python code/optimization/run_SC1.py
python code/optimization/validate_results.py --results results/SC1_reproduced --compare results/SC1
```

To refit the model and rebuild the entire case in a separate folder, run the following commands. The first script prints the forecast hash and its match status. Exact floating-point results can depend on the software and hardware environment.

```bash
python code/optimization/forecast_SC1.py --out rerun
python code/optimization/run_SC1.py --forecast rerun/SC1_forecast.csv --out rerun/SC1
python code/optimization/validate_results.py --forecast rerun/SC1_forecast.csv --results rerun/SC1 --compare results/SC1
python code/optimization/audit_SC1.py --forecast rerun/SC1_forecast.csv --results rerun/SC1
```

## Optimization and candidate selection

[Parameters](parameters.json) specify 200 regular employees and capacities of 25 and 20 items per person per hour for regular and temporary workers, respectively. The 0.85 threshold allows hiring temporary staff once at least 170 regular employees are on duty that day. The individual attendance cap is six days per week.

Stage 1 uses seed 20042, a population of 20 and 100 generations. It ranks candidates by total worker-days plus 5,000 times the regular-shift imbalance. The search retained 1,401 distinct candidates. Single-day crossovers expanded the pool to 4,559. The highest-ranked candidate needed 1,214 regular worker-days, exceeding the available 1,200.

Stage 2 checks candidates in score order and keeps the shift counts fixed. It accepted the candidate ranked 4,291. The assignment algorithm used seed 42, a population of 30 and a limit of 100 generations. It stopped at generation 31 after 30 generations without improvement.

Related article — H. Ma, S. Wang, and X. Gu, “Research on Staff Scheduling in Sorting Centers Based on SARIMA-CEEMD-LSTM Model and Two-Stage Optimization Model,” IEEE Access, vol. 13, pp. 179419–179437, 2025, doi: 10.1109/ACCESS.2025.3621615.
