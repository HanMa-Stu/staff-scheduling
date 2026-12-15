"""Rebuild plots in isolation and compare pixels. Requires the original fonts."""
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import subprocess
import sys

from PIL import Image, ImageChops
import pandas as pd
import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parents[3]


def check_pdf(a, b):
    with pdfium.PdfDocument(str(a)) as left, pdfium.PdfDocument(str(b)) as right:
        if len(left) != len(right):
            raise ValueError(f"Different page counts: {a.name}")
        mismatches = []
        for page in range(len(left)):
            with closing(left[page]) as x, closing(right[page]) as y:
                px = x.render(scale=2).to_pil().convert("RGB")
                py = y.render(scale=2).to_pil().convert("RGB")
                if px.size != py.size or ImageChops.difference(px, py).getbbox():
                    mismatches.append(page + 1)
        return len(left), mismatches


def main():
    scripts = ["code/forecast/daily/plot_daily_lstm.py", "code/forecast/plot_hourly_forecasts.py"]
    inputs = ["results/forecast/daily/daily_predictions.csv",
              "results/forecast/hourly/SARIMA_LSTM_predictions.csv.gz"]
    errors = []
    with TemporaryDirectory() as d:
        temp = Path(d)
        for relative in scripts + inputs:
            (temp / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, temp / relative)
        for level in ["daily", "hourly"]:
            shutil.copytree(ROOT / "data" / level, temp / "data" / level)
        for script in scripts:
            subprocess.run([sys.executable, str(temp / script)], cwd=temp, check=True)
        for level in ["daily", "hourly"]:
            fig = Path("results/forecast") / level / "figures"
            if level == "daily":
                table = fig / "Daily_LSTM_predictions.csv"
                pd.testing.assert_frame_equal(pd.read_csv(ROOT / table), pd.read_csv(temp / table),
                                              check_exact=False, rtol=1e-12, atol=1e-9)
            count = 0
            for ext, expected in [("png", 58), ("pdf", 2)]:
                def inventory(folder):
                    return {p.relative_to(folder) for p in (folder / fig).rglob("*." + ext)}
                files = inventory(ROOT)
                if files != inventory(temp) or len(files) != expected:
                    raise ValueError(f"Unexpected {level} {ext} inventory")
                for rel in sorted(files):
                    a, b = ROOT / rel, temp / rel
                    if ext == "png":
                        if a.read_bytes() == b.read_bytes():
                            continue
                        with Image.open(a) as x, Image.open(b) as y:
                            if x.size != y.size or ImageChops.difference(
                                    x.convert("RGBA"), y.convert("RGBA")).getextrema() != ((0, 0),) * 4:
                                errors.append(rel.name)
                    else:
                        pages, mismatches = check_pdf(a, b)
                        count += pages
                        if mismatches:
                            errors.append(f"{rel.name} pages {mismatches}")
            print(f"{level}: compared 58 PNGs and {count} PDF pages")
    if errors:
        raise ValueError("Check fonts and plot data for differences: " + ", ".join(errors))
    print("All PNG pixels and PDF page renderings match.")


if __name__ == "__main__":
    main()
