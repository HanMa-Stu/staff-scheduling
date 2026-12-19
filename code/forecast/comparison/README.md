# Eleven-model forecast comparison

The [daily table](../../../results/forecast/comparison/daily.csv) covers days 87–122. The [hourly table](../../../results/forecast/comparison/hourly.csv) covers hours 506–720. The two sets of forecasts answer different questions. Compare models within each table.

## Changes to the original Table 8

The earlier comparison cannot support the published rankings. The correction identified decomposition before the chronological split, external evaluation labels and a mislabeled daily hybrid. The present evaluation uses the observed cargo series as ground truth. It replaces the earlier numerical comparisons. The new values are re-evaluations under the protocols below. Some original hyperparameters were unspecified.

| Original entry | Treatment in this comparison |
| --- | --- |
| CNN | A one-dimensional CNN uses one daily lag or 48 hourly lags. |
| BP | A feedforward neural network has two sigmoid hidden layers, with dropout after each. |
| Random Forest | RF uses 100 regression trees. |
| SVM | SVR denotes support vector regression for the continuous cargo target. |
| Radial Basis Function Network | RBF uses regularized Gaussian networks for both tasks. |
| ARIMA | ARIMA(1,1,1) uses no seasonal terms or drift. |
| SARIMA | Re-evaluated using the training segment to select the order. |
| LSTM | Re-evaluated under the respective daily and hourly protocols. |
| SARIMA-CEEMD-LSTM | The original daily implementation omitted SARIMA. Its model identity corresponds to CEEMDAN-LSTM. The hourly implementation used SARIMA-CEEMDAN-LSTM. Both models are now shown separately for each task. |

SARIMA-LSTM is an additional ablation. Both CEEMDAN-LSTM and the full hybrid are evaluated on both tasks, so a missing SARIMA stage can be distinguished from removal of the decomposition stage.

## Data preparation and baseline definitions

Section IV-A of the original article used the Clemente–Montañés–Reyes test to locate structural breaks and Lagrange interpolation to correct anomalous values after those breaks. For a fair comparison, the reproduction retains all observed values, including outliers, in both tasks. All models use the same unaltered cargo records and evaluation dates. No observation, station or seed is discarded on the basis of its error. Model-specific output constraints affect forecasts only.

The hourly CNN uses the raw 48-hour window and predicts one step at a time. Each predicted value enters the next input window. No observed test value is used. The network applies Conv1d (32 filters, width 3), ReLU, max pooling (width 2), flattening, dropout, a 270-unit fully connected layer, ReLU, dropout and a scalar linear output. Both dropout rates are 0.2. The 2,930 negative hourly CNN forecasts remain in the scores. The prior hourly CNN implementation and its scores have been superseded. The daily CNN and both BP implementations are unchanged.

The RBF network uses Gaussian units with K-means centers. The base width is the mean distance from each center to its nearest other center. Daily fitting uses eight units and ridge regression with an unpenalized intercept and penalty 1 on the scaled change. After adding the predicted change to the previous observation, a nonnegative output activation enforces the lower bound of zero. This affects three forecasts at one time point and leaves every observation in the evaluation.

Hourly RBF uses 16 units. With lags ordered from oldest to newest, lags 48 and 24 each receive weight 23 in the squared Euclidean distance used by K-means and the Gaussian kernels. The width is 0.25 times the base width. Gaussian responses sum to one after normalization. Unit outputs are fitted in the scaled training range [0, 1] by bounded least squares with a penalty of 0.1 on squared deviations from the training mean. Forecasts are recursive. Only the final RBF configurations are implemented here. Validation used days 69–86 after fitting days 1–68 and hours 338–505 after fitting hours 1–337, respectively, followed by refitting on the full training segments.

The evaluation periods were also inspected during earlier model development. Results describe these configurations on these observations. They do not constitute independent confirmation of a model selection rule.

## Statistical comparisons

For each task, average the scores over available seeds within each station. Rank the 11 models separately at each station, using rank 1 for lower MAE and RMSE or higher R², and average tied positions. The last three columns of each summary table contain the means of these ranks. They are distinct from the arithmetic means of scores used for model selection.

The table builder runs a Friedman test for each metric across the 57 stations. For the Nemenyi comparison it uses the studentized range for 11 models and infinite degrees of freedom. The critical difference at 0.05 is 1.9996. It also prints two-sided paired t tests of station-level scores. The t-test p values are unadjusted. Individual seeds are never treated as independent stations.

The earlier 10-model daily comparison gave Nemenyi p = 0.0467 for LSTM versus BP on R². Table C1 includes RBF, so both within-station ranks and the number of models in the reference distribution change. The 11-model value is p = 0.0544. The builder prints both values with separate labels.

## Experiments

| Setting | Daily | Hourly |
| --- | --- | --- |
| Observations per station | 122 | 720 |
| Training and test sizes | 86 and 36 | 505 and 215 |
| Prediction | Rolling one step, observed history | Fixed origin, no test feedback |
| BP, CNN, RF, SVR and RBF inputs | One observed lag | 48 lags |
| Target for these five models | Daily change, 70 training pairs on days 17–86 | Next scaled level, 457 training pairs |
| BP widths | 64 and 64 | 128 and 128 |
| CNN | 32 filters of width 1, no pooling | 32 filters of width 3, max pooling of width 2, 270 hidden units |
| Neural training | 400 epochs, decay factor 0.1 at 200 and 300 | 160 epochs, decay factor 0.2 at 80 and 120 |
| Seed labels | 42, 43, 44 | 42, 43, 44 |
| Effective seeds for stochastic fits | 42, 43, 44 | 20042, 20043, 20044 |

BP and CNN use Adam, MSE, batch size 32, initial learning rate 0.001, weight decay 0.0001 and gradient clipping at norm 5. BP has dropout 0.2. CNN uses ReLU and a linear output. With one daily input the CNN has no temporal receptive field beyond that observation. RF has unlimited depth.

Both SVR fits use the Gaussian kernel with gamma = scale. Daily SVR uses C = 1 and epsilon = 0.1. Hourly SVR uses C = 0.1 and epsilon = 0.03. We selected one common hourly setting for all 57 stations by maximizing mean station R² across four forecast origins within the first 505 hours. Training ended at hours 241, 290, 337 and 409. The respective recursive validation horizons were 168, 215, 168 and 96 hours. The validation windows overlap. We considered C in {0.1, 1, 10}, epsilon in {0.001, 0.01, 0.03, 0.1} and gamma multipliers in {0.01, 0.1, 1} relative to scale. After refitting on 505 hours, every raw prediction, including negative values, entered the next input window and the evaluation. The test segment had already been inspected during the earlier error analysis.

For BP, CNN, RF and SVR, the daily input and target are scaled separately on training pairs. The predicted change is added to the last observed volume. Hourly scaling uses the training minimum and range. ARIMA uses the training mean and standard deviation. Daily ARIMA updates state after each observation with fixed coefficients. Hourly ARIMA forecasts from the training endpoint. See [daily reference methods](../daily/METHODS.md) and the [hourly implementation](../unified_models.py) for the five reference models.

## Files and verification

From the repository root run `python code/forecast/comparison/build_tables.py` to verify the stored results. The [main README](../../../README.md) provides training and figure commands.

- `results/forecast/comparison/baseline_predictions.csv.gz` contains 200,298 predictions from the six added baselines. Indices start at one. Blank seeds indicate a single deterministic fit of ARIMA or SVR per station and task.
- `station_metrics.csv` contains 3,306 task, station, model and seed records. SARIMA retains the three identical seed-labeled records from the reference release. They represent the same fitted path.
- `seed_summary.csv` contains 58 model and seed means. Within each task the code computes MAE, RMSE and R² per station and seed. It then averages scores equally across the 57 stations and finally across seed labels. This preserves the station as the unit of analysis.
- `daily.csv` and `hourly.csv` report the resulting model means. The original five-model tables are preserved as source data.
- The checker compares the reference records with the combined and per-seed files. It verifies all 30,780 daily reference predictions and all 73,530 archived hourly predictions for SARIMA-LSTM and the full hybrid against the observations and metrics. Hourly SARIMA, LSTM and CEEMDAN-LSTM have archived metrics only. Their individual forecasts cannot be verified from those records.
- The daily LSTM and hourly SARIMA-LSTM curves average the three seed predictions at each time point. The optional figure check rebuilds plots in a temporary directory and compares decoded PNG pixels and PDF pages rendered at 144 dpi. Rendering can vary with fonts and platform.
