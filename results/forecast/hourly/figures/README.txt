Hourly SARIMA-LSTM forecast figures

The atlas and station PNGs show SARIMA-LSTM, the model with the lowest mean RMSE and highest mean R2 across the eleven-model comparison. Random Forest has the lowest mean MAE. In the archived five-model comparison, SARIMA-LSTM led all three metrics.

Blue shows all 720 observations. Red shows the arithmetic mean of the fixed-origin forecasts for seed labels 42, 43 and 44. The dashed line falls between hours 505 and 506. The 215-step forecast receives no observed test values. Each reported score is averaged over individual runs, so scoring the red curve directly can produce a different value.

The archive contains 57 station PNGs at 400 dpi, a PDF atlas, and the SC1 and SC2 example in PNG and PDF. Run python code/forecast/plot_hourly_forecasts.py from the repository root to regenerate them in place. Run python code/forecast/comparison/verify_figures.py to check the figures in a temporary folder.
