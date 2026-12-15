"""Reproduce the five additional baselines using cargo volumes only."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
import gzip
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from statsmodels.tsa.arima.model import ARIMA
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/forecast"))
from unified_models import set_seed

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
MODELS = ("CNN", "BP", "RF", "SVR", "ARIMA")
SEEDS = (42, 43, 44)


def arima_forecast(train, steps, previous_updates):
    """Only the daily path updates state after observing a new value."""
    mu = train.mean()
    sd = train.std() or 1.0
    fit = ARIMA((train - mu) / sd, order=(1, 1, 1), trend="n",
                enforce_stationarity=True, enforce_invertibility=True).fit(
                    method="statespace", method_kwargs={"maxiter": 250, "disp": False})
    if not fit.mle_retvals["converged"]:
        raise RuntimeError("ARIMA(1,1,1) failed to converge")
    if previous_updates is None:
        return fit.forecast(steps) * sd + mu
    result = [fit.forecast(1)[0]]
    for observed in previous_updates:
        fit = fit.extend([(observed - mu) / sd])
        result.append(fit.forecast(1)[0])
    return np.array(result) * sd + mu


def network(name, daily):
    window = 1 if daily else 48
    if name == "BP":
        h = 64 if daily else 128
        return nn.Sequential(nn.Linear(window, h), nn.Sigmoid(), nn.Dropout(0.2),
                             nn.Linear(h, h), nn.Sigmoid(), nn.Dropout(0.2), nn.Linear(h, 1))
    if name != "CNN":
        raise ValueError(name)
    # The daily input has only one lag, so a width-1 kernel is used without pooling.
    if daily:
        return nn.Sequential(nn.Unflatten(1, (1, 1)), nn.Conv1d(1, 32, 1), nn.ReLU(),
                             nn.Flatten(), nn.Linear(32, 1))
    return nn.Sequential(nn.Unflatten(1, (1, 48)), nn.Conv1d(1, 32, 3), nn.ReLU(),
                         nn.MaxPool1d(2), nn.Flatten(), nn.Linear(32 * 23, 1))


def fit_model(name, x, y, seed, daily):
    if name == "RF":
        return RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=1).fit(x, y)
    if name == "SVR":
        return SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale").fit(x, y)
    set_seed(seed)
    samples = TensorDataset(torch.tensor(x, dtype=torch.float32),
                            torch.tensor(y[:, None], dtype=torch.float32))
    generator = None if daily else torch.Generator().manual_seed(seed)
    loader = DataLoader(samples, batch_size=32, shuffle=True, generator=generator, num_workers=0)
    net = network(name, daily)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001, weight_decay=0.0001)
    epochs = 400 if daily else 160
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, [epochs // 2, epochs * 3 // 4], gamma=0.1 if daily else 0.2)
    for _ in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(net(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
        scheduler.step()
    return net.eval()


def daily_forecast(name, train, previous, seed):
    """Train on 70 changes (days 17-86). Each input precedes its target by one day."""
    x = train[15:85, None].astype(np.float32)
    delta = np.diff(train[15:86]).astype(np.float32)
    xmin, ymin = float(x.min()), float(delta.min())
    xs = float(x.max()) - xmin + 1e-8
    ys = float(delta.max()) - ymin + 1e-8
    model = fit_model(name, (x - xmin) / xs, (delta - ymin) / ys, seed, True)
    previous = previous.astype(np.float32)
    features = (previous[:, None] - xmin) / xs
    if isinstance(model, nn.Module):
        with torch.no_grad():
            change = model(torch.tensor(features)).numpy()[:, 0]
    else:
        change = model.predict(features)
    return (previous + (change * ys + ymin)).astype(float)


def hourly_forecast(name, train, steps, seed):
    """Predict from a fixed origin. No test-period observations enter this function."""
    low, span = train.min(), np.ptp(train) or 1.0
    scaled = (train - low) / span
    seq = np.lib.stride_tricks.sliding_window_view(scaled, 49)
    x, y = seq[:, :-1].copy(), seq[:, -1].copy()
    model = fit_model(name, x, y, seed, False)
    if isinstance(model, nn.Module):
        with torch.inference_mode():
            history = torch.empty(48 + steps)
            history[:48] = torch.tensor(scaled[-48:], dtype=torch.float32)
            for t in range(steps):
                history[48 + t] = model(history[t:t + 48].reshape(1, -1))[0, 0]
            pred = history[48:].numpy().astype(float)
    else:
        history = np.empty(48 + steps)
        history[:48] = scaled[-48:]
        for t in range(steps):
            history[48 + t] = model.predict(history[t:t + 48].reshape(1, -1))[0]
        pred = history[48:]
    return pred * span + low


def run_site(site):
    rows = []
    for level, cut, steps in (("daily", 86, 36), ("hourly", 505, 215)):
        obs = np.loadtxt(ROOT / "data" / level / f"{site}.csv", delimiter=",")
        if obs.shape != (cut + steps,) or not np.isfinite(obs).all():
            raise ValueError((site, level, "invalid data"))
        train = obs[:cut]
        for name in MODELS:
            for seed in ((None,) if name in {"ARIMA", "SVR"} else SEEDS):
                if name == "ARIMA":
                    updates = obs[cut:-1] if level == "daily" else None
                    pred = arima_forecast(train, steps, updates)
                elif level == "daily":
                    pred = daily_forecast(name, train, obs[cut - 1:-1], seed)
                else:
                    actual_seed = seed + 20000 if seed is not None else None
                    pred = hourly_forecast(name, train, steps, actual_seed)
                if pred.shape != (steps,) or not np.isfinite(pred).all():
                    raise ValueError((site, level, name, seed, "invalid predictions"))
                rows.extend((level, site, name, seed, cut + i, float(y), float(p))
                            for i, (y, p) in enumerate(zip(obs[cut:], pred), 1))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True, help="New .csv.gz file")
    args = parser.parse_args()
    sites = sorted((p.stem for p in (ROOT / "data/daily").glob("SC*.csv")),
                   key=lambda x: int(x[2:]))
    if len(sites) != 57 or set(sites) != {p.stem for p in (ROOT / "data/hourly").glob("SC*.csv")}:
        raise ValueError("Expected the same 57 sites for both tasks")
    dest = args.output
    if dest.exists() or not dest.name.endswith(".csv.gz"):
        parser.error("Choose an unused .csv.gz output path")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    start = time.monotonic()
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        with gzip.open(tmp, "wt", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["level", "site", "model", "seed", "index_1based", "y_true", "y_pred"])
            for i, rows in enumerate(pool.map(run_site, sites), 1):
                writer.writerows(rows)
                if i % 5 == 0 or i == len(sites):
                    print(f"{i}/{len(sites)} sites in {time.monotonic() - start:.1f}s", flush=True)
    tmp.replace(dest)


if __name__ == "__main__":
    main()
