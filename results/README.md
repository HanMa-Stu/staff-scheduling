# Results

The [eleven-model comparison](forecast/comparison/) provides [daily](forecast/comparison/daily.csv) and [hourly](forecast/comparison/hourly.csv) tables for the correction. [Methods](../code/forecast/comparison/README.md) explains the 11 models, outlier handling and rank calculations.

The [daily](forecast/daily/) and [hourly](forecast/hourly/) directories and [pure.csv](forecast/pure.csv) preserve the earlier five-model reference data. The supplementary gate remains outside the comparison.

## SC1 scheduling

The [SC1 case](../code/optimization/README.md) uses [SARIMA-LSTM forecasts](../data/SC1_forecast.csv) for hours 721–888. The [daily totals](SC1/daily_summary.csv) sum to 1,643 worker-days. [Shift counts](SC1/shift_counts.csv) and [first-day IDs](SC1/day1_staff_ids.csv) supply Tables C3 and C4. The [roster](SC1/employee_schedule.csv) lists all 200 regular employees. [Zero-rest transitions](SC1/shift_transitions.csv) are flagged separately.
