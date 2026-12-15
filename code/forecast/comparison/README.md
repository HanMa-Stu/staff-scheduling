# Ten-model forecast comparison

The [daily table](../../../results/forecast/comparison/daily.csv) covers days 87–122. The [hourly table](../../../results/forecast/comparison/hourly.csv) covers hours 506–720. The two sets of forecasts answer different questions. Compare models within each table.

## Changes to the original Table 8

The earlier comparison cannot support the published rankings. The correction identified decomposition before the chronological split, external evaluation labels and a mislabeled daily hybrid. The present evaluation uses the observed cargo series as ground truth. It replaces the earlier numerical comparisons. The new values are re-evaluations under the protocols below. Some original hyperparameters were unspecified.

| Original entry | Treatment in this comparison |
| --- | --- |
| CNN | A one-dimensional CNN uses one daily lag or 48 hourly lags. |
| BP | A feedforward neural network has two sigmoid hidden layers, with dropout after each. |
| Random Forest | RF uses 100 regression trees. |
| SVM | SVR denotes support vector regression for the continuous cargo target. |
| Radial Basis Function Network | Excluded after evaluation. The diagnostic results and rationale are given below. |
| ARIMA | ARIMA(1,1,1) uses no seasonal terms or drift. |
| SARIMA | Re-evaluated using the training segment to select the order. |
| LSTM | Re-evaluated under the respective daily and hourly protocols. |
| SARIMA-CEEMD-LSTM | The original daily implementation omitted SARIMA. Its model identity corresponds to CEEMDAN-LSTM. The hourly implementation used SARIMA-CEEMDAN-LSTM. Both models are now shown separately for each task. |

SARIMA-LSTM is an additional ablation. Both CEEMDAN-LSTM and the full hybrid are evaluated on both tasks, so a missing SARIMA stage can be distinguished from removal of the decomposition stage.

## Why the standalone RBF network was excluded

This was a **post-evaluation decision**. A trial used 16 Gaussian units, K-means centers fitted to training inputs, a common width equal to the mean nearest-center distance, and an unregularized linear least-squares readout with an intercept. The paper did not specify enough detail to identify a unique historical configuration.

On the daily task, 8 of 171 design matrices had rank below 17. Even a full-rank matrix could be ill-conditioned. For SC63 with seed 44, its condition number was about 3.62 × 10¹³. On day 109 the preceding volume was 9,973 pieces, above the maximum training input of 7,504. The forecast was about 1.68 billion pieces for an observed 2,167. Across all 57 stations, 50 had a negative mean R². The median of the station MAEs was 10,563.40 pieces. Dropping a single run would leave widespread instability.

The ten-model tables omit this configuration on both tasks to keep the model sets identical. The hourly trial did not exhibit the same failure. Its full-sample means were MAE 184.96, RMSE 245.24 and R² 0.0779. These observations apply to the tested configuration. They do not establish a general limitation of RBF networks. The SVR baseline uses a Gaussian kernel with a different estimation procedure and remains in both tables.

No station, seed or high-error case was removed from any retained model. In particular, the hourly CNN result includes SC49 at seed 42, whose large recursive error strongly affects the aggregate. The exclusion was specific to the diagnosed RBF fit, with no general outlier cutoff. Alternative BP architectures were also examined on this test data. Treat the rankings as descriptive for the selected configurations. The comparison does not provide an independent test of model selection.

## Experiments

| Setting | Daily | Hourly |
| --- | --- | --- |
| Observations per station | 122 | 720 |
| Training and test sizes | 86 and 36 | 505 and 215 |
| Prediction | Rolling one step, observed history | Fixed origin, no test feedback |
| BP, CNN, RF and SVR inputs | One observed lag | 48 lags |
| Target for these four models | Daily change, 70 training pairs on days 17–86 | Next scaled level, 457 training pairs |
| BP widths | 64 and 64 | 128 and 128 |
| CNN | 32 filters of width 1, no pooling | 32 filters of width 3, max pooling of width 2 |
| Neural training | 400 epochs, decay factor 0.1 at 200 and 300 | 160 epochs, decay factor 0.2 at 80 and 120 |
| Seed labels | 42, 43, 44 | 42, 43, 44 |
| Effective seeds for stochastic fits | 42, 43, 44 | 20042, 20043, 20044 |

BP and CNN use Adam, MSE, batch size 32, initial learning rate 0.001, weight decay 0.0001 and gradient clipping at norm 5. BP has dropout 0.2. The BP and standalone LSTM widths, layer counts and dropout rates agree, while their parameter counts differ. CNN uses ReLU and a linear output. With one daily input the CNN has no temporal receptive field beyond that observation. RF has unlimited depth. SVR uses C = 1, epsilon = 0.1 and gamma = scale.

For BP, CNN, RF and SVR, the daily input and target are scaled separately on training pairs. The predicted change is added to the last observed volume. Hourly scaling uses the training minimum and range. ARIMA uses the training mean and standard deviation. Daily ARIMA updates state after each observation with fixed coefficients. Hourly ARIMA forecasts from the training endpoint. See [daily reference methods](../daily/METHODS.md) and the [hourly implementation](../unified_models.py) for the five reference models.

## Files and verification

From the repository root run `python code/forecast/comparison/build_tables.py` to verify the stored results. The [main README](../../../README.md) provides training and figure commands.

- `results/forecast/comparison/baseline_predictions.csv.gz` contains 157,377 predictions from the five added baselines. Indices start at one. Blank seeds indicate a single deterministic fit of ARIMA or SVR per station and task.
- `station_metrics.csv` contains 2,964 task, station, model and seed records. SARIMA retains the three identical seed-labeled records from the reference release. They represent the same fitted path.
- `seed_summary.csv` contains 52 model and seed means. Within each task the code computes MAE, RMSE and R² per station and seed. It then averages scores equally across the 57 stations and finally across seed labels. This preserves the station as the unit of analysis.
- `daily.csv` and `hourly.csv` report the resulting model means. The original five-model tables are preserved as source data.
- The checker compares the reference records with the combined and per-seed files. It verifies all 30,780 daily reference predictions and all 73,530 archived hourly predictions for SARIMA-LSTM and the full hybrid against the observations and metrics. Hourly SARIMA, LSTM and CEEMDAN-LSTM have archived metrics only. Their individual forecasts cannot be verified from those records.
- The daily LSTM and hourly SARIMA-LSTM curves average the three seed predictions at each time point. The optional figure check rebuilds plots in a temporary directory and compares decoded PNG pixels and PDF pages rendered at 144 dpi. Rendering can vary with fonts and platform.
