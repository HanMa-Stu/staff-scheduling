"""Build or verify the 11-model tables and reproduce the comparisons in the correction."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "results/forecast"
SAVED = BASE / "comparison"
LEVELS = {"daily": (86, 36), "hourly": (505, 215)}
CORE = ["SARIMA", "LSTM", "SARIMA-LSTM", "CEEMDAN-LSTM", "SARIMA-CEEMDAN-LSTM"]
EXTRA = ["CNN", "BP", "RF", "SVR", "RBF", "ARIMA"]
MODELS = EXTRA + CORE
SEEDS = [42, 43, 44]
SCORES = ["MAE", "RMSE", "R2"]
KEY = ["level", "site", "model", "seed"]
RENAME = {"prediction_level": "level", "model_name": "model",
          "day": "index_1based", "source_row_1based": "index_1based"}


def read(path):
    data = pd.read_csv(path, float_precision="round_trip").rename(columns=RENAME)
    if "status" in data and not data.status.eq("ok").all():
        raise ValueError(f"Unsuccessful run in {path}")
    if "seed" in data:
        data["seed"] = data.seed.astype("Int64")
    return data


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sites_and_truth():
    sites = sorted((p.stem for p in (ROOT / "data/daily").glob("SC*.csv")),
                   key=lambda s: int(s[2:]))
    require(len(sites) == 57, "Expected 57 stations")
    truth = {}
    for level, (cut, steps) in LEVELS.items():
        folder = ROOT / "data" / level
        require({p.stem for p in folder.glob("SC*.csv")} == set(sites), level)
        for site in sites:
            y = np.loadtxt(folder / f"{site}.csv", delimiter=",")
            require(y.shape == (cut + steps,) and np.isfinite(y).all(), site)
            truth[level, site] = y[cut:]
    return sites, truth


def validate_keys(frame, sites, levels, models):
    expected = {(level, site, model, seed) for level in levels for site in sites
                for model in models for seed in ([None] if model in {"SVR", "ARIMA"} else SEEDS)}
    actual = {(l, s, m, None if pd.isna(k) else int(k))
              for l, s, m, k in frame[KEY].itertuples(index=False, name=None)}
    require(actual == expected and len(frame) == len(expected), "Missing, duplicate or extra runs")
    require(np.isfinite(frame[SCORES].to_numpy()).all(), "Nonfinite score")


def score_predictions(frame, truth):
    rows = []
    for key, part in frame.groupby(KEY, dropna=False, sort=False):
        level, site, model, seed = key
        y = truth[level, site]
        start, n = LEVELS[level]
        part = part.sort_values("index_1based")
        np.testing.assert_array_equal(part.index_1based, np.arange(start + 1, start + n + 1))
        np.testing.assert_array_equal(part.y_true, y)
        e = part.y_pred.to_numpy() - y
        mae, rmse = np.abs(e).mean(), np.sqrt(np.mean(e ** 2))
        r2 = 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()
        rows.append([level, site, model, seed, mae, rmse, r2])
    return pd.DataFrame(rows, columns=KEY + SCORES).astype({"seed": "Int64"})


def compare(left, right, keys=KEY, values=SCORES, tol=1e-8):
    a = left.set_index(keys, verify_integrity=True)[values].sort_index()
    b = right.set_index(keys, verify_integrity=True)[values].sort_index()
    pd.testing.assert_frame_equal(a, b, check_dtype=False, check_exact=False, atol=tol, rtol=1e-11)
    return float(np.abs(a.to_numpy() - b.to_numpy()).max())


def check_reference(level, ref, sites, truth):
    folder = BASE / level
    pure = read(BASE / "pure.csv")
    compare(ref, pure[pure.level == level])
    parts = [read(folder / f"seed{k}" / f"{site}.csv") for site in sites for k in SEEDS]
    compare(ref, pd.concat(parts, ignore_index=True), KEY[1:])
    by_seed = ref.groupby(["model", "seed"], as_index=False)[SCORES].mean()
    compare(by_seed, read(folder / "seed_summary.csv"), ["model", "seed"])
    overall = by_seed.groupby("model", as_index=False)[SCORES].mean()
    compare(overall, read(folder / "model_summary.csv"), ["model"], tol=5.1e-7)
    if level == "daily":
        pred = read(folder / "daily_predictions.csv")
        pred["level"] = level
        models = CORE
        wide_keys = ["site", "seed", "index_1based", "y_true"]
        wide = pred.pivot(index=wide_keys, columns="model", values="y_pred").reset_index()
        wide.columns.name = None
        compare(wide, read(folder / "daily_predictions_wide.csv"), wide_keys, CORE)
        plot_keys = ["site", "index_1based", "y_true"]
        lines = pred[pred.model == "LSTM"].pivot(index=plot_keys, columns="seed", values="y_pred")
        lines.columns = [f"seed{n}" for n in lines.columns]
        lines["prediction_mean"] = lines.mean(axis=1)
        compare(lines.reset_index(), read(folder / "figures/Daily_LSTM_predictions.csv"),
                plot_keys, list(lines.columns))
    else:
        models = ["SARIMA-LSTM", "SARIMA-CEEMDAN-LSTM"]
        pred = pd.concat([read(folder / filename) for filename in
                          ("SARIMA_LSTM_predictions.csv.gz", "main_predictions.csv.gz")])
        require(pred.protocol.eq("pure").all(), "Unexpected hourly protocol")
        np.testing.assert_array_equal(pred.horizon, pred.index_1based - 505)
    computed = score_predictions(pred, truth)
    validate_keys(computed, sites, [level], models)
    delta = compare(computed, ref[ref.model.isin(models)])
    print(f"{level}: verified {len(ref)} reference rows and {len(pred)} archived points, "
          f"maximum score deviation {delta:.3g}")


def rank_summary(runs, level):
    """Use one score per station and model. Smaller mean ranks are better."""
    grouped = runs[runs.level == level].groupby(["site", "model"])[SCORES].mean()
    pairs = [("LSTM", "BP") if level == "daily" else ("RF", "SARIMA-LSTM"),
             ("SARIMA-CEEMDAN-LSTM", "SARIMA-LSTM")]
    out = pd.DataFrame(index=MODELS)
    n, k = grouped.index.get_level_values("site").nunique(), len(MODELS)
    se = np.sqrt(k * (k + 1) / (6 * n))
    cd = stats.studentized_range.ppf(.95, k, np.inf) * se / np.sqrt(2)
    print(f"{level}: {n} stations, {k} models, Nemenyi CD at 0.05 = {cd:.6f}")
    for metric in SCORES:
        x = grouped[metric].unstack("model")[MODELS]
        require(x.shape == (57, 11) and not x.isna().any().any(), "Incomplete station scores")
        ranks = x.rank(axis=1, method="average", ascending=metric != "R2").mean()
        out[metric + "_mean_rank"] = ranks
        if level == "daily" and metric == "R2":
            # The correction explicitly distinguishes the earlier comparison from Table C1.
            previous = x.drop(columns="RBF")
            r = previous.rank(axis=1, method="average", ascending=False).mean()
            m = previous.shape[1]
            q = abs(r["LSTM"] - r["BP"]) / np.sqrt(m * (m + 1) / (12 * n))
            prior_p = stats.studentized_range.sf(q, m, np.inf)
            print(f"Earlier {m}-model daily R2 comparison, LSTM vs BP: Nemenyi p = {prior_p:.6g}")
        test = stats.friedmanchisquare(*x.to_numpy().T)
        print(f"{metric}: Friedman chi2 = {test.statistic:.6f}, p = {test.pvalue:.6g}")
        for a, b in pairs:
            delta = abs(ranks[a] - ranks[b])
            p = stats.studentized_range.sf(delta * np.sqrt(2) / se, k, np.inf)
            t = stats.ttest_rel(x[a], x[b], alternative="two-sided")
            print(f"  {a} vs {b}: rank gap = {delta:.6f}, Nemenyi p = {p:.6g}, "
                  f"paired t({n-1}) = {t.statistic:.6f}, p = {t.pvalue:.6g}")
    return out


def tables(args):
    sites, truth = sites_and_truth()
    pred = read(args.baselines)
    extra = score_predictions(pred, truth)
    validate_keys(extra, sites, LEVELS, EXTRA)
    print(f"Verified {len(pred)} baseline points from {len(extra)} runs")
    blocks = [extra]
    for level, source in [("daily", args.daily), ("hourly", args.hourly)]:
        core = read(source)
        if "level" not in core:
            core["level"] = level
        validate_keys(core, sites, [level], CORE)
        if source.resolve() == (BASE / level / "station_metrics.csv").resolve():
            check_reference(level, core, sites, truth)
        blocks.append(core[KEY + SCORES])
    runs = pd.concat(blocks, ignore_index=True)
    validate_keys(runs, sites, LEVELS, MODELS)
    runs = runs.assign(model_order=runs.model.map(MODELS.index), site_order=runs.site.map(sites.index))
    runs = runs.sort_values(["level", "model_order", "site_order", "seed"])[KEY + SCORES]
    seed = runs.groupby(["level", "model", "seed"], dropna=False, sort=False, as_index=False)[SCORES].mean()
    means = seed.groupby(["level", "model"], sort=False, as_index=False)[SCORES].mean()
    output = {"station_metrics.csv": runs, "seed_summary.csv": seed}
    for level in LEVELS:
        part = means[means.level == level].drop(columns="level")
        output[level + ".csv"] = part.join(rank_summary(runs, level), on="model")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baselines", type=Path, default=SAVED / "baseline_predictions.csv.gz")
    parser.add_argument("--daily", type=Path, default=BASE / "daily/station_metrics.csv")
    parser.add_argument("--hourly", type=Path, default=BASE / "hourly/station_metrics.csv")
    parser.add_argument("--output", type=Path, help="Write CSVs to a new directory instead of checking the saved tables")
    args = parser.parse_args()
    result = tables(args)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        for file, df in result.items():
            df.to_csv(args.output / file, index=False, lineterminator="\n")
    else:
        for file, df in result.items():
            saved = read(SAVED / file)
            pd.testing.assert_frame_equal(df.reset_index(drop=True), saved, check_dtype=False,
                                          check_exact=False, atol=1e-8, rtol=1e-11)
        print("All four comparison tables match.")
    for level in LEVELS:
        print(level, result[f"{level}.csv"].to_string(index=False), sep="\n")


if __name__ == "__main__":
    main()
