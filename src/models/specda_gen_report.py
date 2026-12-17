"""Summarize three-seed experiment JSONs and plot the pooled rank histograms."""
import argparse
import json
from pathlib import Path

import numpy as np

from src.models.specda_gen_run import CDIP, NDBC, SPLITS

HEADS = ("noise", "flow", "cvae")
BUCKET_NAMES = ("0-23h", "24-71h", "72-119h", "120-168h")


def read_runs(directory, split, variant):
    runs = []
    for seed in range(3):
        path = directory / f"{split}_{variant}_s{seed}.json"
        result = json.loads(path.read_text())
        if result["seed"] != seed or result["split"] != split:
            raise ValueError(f"Unexpected run metadata in {path}")
        runs.append(result["scores"])
    return runs


def metric(runs, station, bucket, key):
    cells = [seed[station][bucket] for seed in runs]
    if len({c["count"] for c in cells}) != 1 or any(not c["count"] for c in cells):
        raise ValueError(f"Missing or inconsistent observations for {station}, {bucket}")
    return np.array([c[key] for c in cells])


def markdown_table(rows, first_column):
    header = (first_column, *BUCKET_NAMES)
    return "\n".join("| " + " | ".join(r) + " |" for r in
                     [header, ["---"] * len(header), *rows])


def summarize_heads(directory, split):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 4, sharex=True, sharey=True, figsize=(12, 6.8),
                             layout="constrained")
    # Published pooled means, in metres, from docs/results/specda-8yr.md.
    gaussian_reference = {"validation": ("0.067", "0.073", "0.083", "0.102"),
                          "test": ("0.059", "0.066", "0.075", "0.093")}
    errors = [["Gaussian SpecDA (published)", *gaussian_reference[split]]]
    spread = []
    for row, head in enumerate(HEADS):
        runs = read_runs(directory, split, head)
        if row == 0:
            errors.append(["EMOS", *(f"{metric(runs, 'pooled', b, 'emos_crps_m').mean():.4f}"
                                       for b in BUCKET_NAMES)])
        error_row, spread_row = [head], [head]
        for col, bucket in enumerate(BUCKET_NAMES):
            values = metric(runs, "pooled", bucket, "fair_crps_m")
            error_row.append(f"{values.mean():.4f} ± {values.std(ddof=1):.4f}")
            spread_row.append(f"{metric(runs, 'pooled', bucket, 'spread_skill').mean():.3f}")
            counts = metric(runs, "pooled", bucket, "rank_counts").sum(0)
            ax = axes[row, col]
            ax.bar(np.arange(len(counts)), counts / counts.sum(), width=.9, color="#176c82")
            ax.axhline(1 / len(counts), color="#b44d27", linestyle="--", linewidth=1)
            if row == 0:
                ax.set_title(bucket)
            if col == 0:
                ax.set_ylabel(head)
        errors.append(error_row)
        spread.append(spread_row)
    fig.supxlabel("Rank of observation among 32 generated members (0–32)")
    fig.supylabel("Fraction of observations")
    fig.suptitle(f"SpecDA rank histograms · {split} · three NDBC buoys")
    fig.savefig(directory / f"{split}_ranks.png", dpi=160)
    plt.close(fig)
    return (f"# Generative heads · {split}\n\nFair CRPS in metres, mean ± sample SD over "
            f"three seeds for the generative heads. The Gaussian reference uses the published three-seed means.\n\n{markdown_table(errors, 'Head')}\n\nSpread–skill ratio, averaged "
            f"over seeds.\n\n{markdown_table(spread, 'Head')}\n\n"
            f"![Pooled rank histograms]({split}_ranks.png)\n")


def summarize_transfer(directory, split):
    source = read_runs(directory, split, "transfer_ndbc_only")
    both = read_runs(directory, split, "transfer_all_seven")
    rows = []
    for station in CDIP:
        cells = []
        for bucket in BUCKET_NAMES:
            neural = metric(source, station, bucket, "specda_crps_m").mean()
            emos = metric(source, station, bucket, "emos_crps_m").mean()
            cells.append(f"{neural:.4f} / {emos:.4f}")
        rows.append([station, *cells])
    text = (f"# Station transfer · {split}\n\nMean CRPS in metres over three seeds. "
            f"Each CDIP cell shows the transferred model / local EMOS.\n\n"
            f"{markdown_table(rows, 'CDIP buoy')}\n\n")
    rows = []
    for station in (*NDBC, "NDBC_pooled"):
        cells = []
        for bucket in BUCKET_NAMES:
            three = metric(source, station, bucket, "specda_crps_m").mean()
            seven = metric(both, station, bucket, "specda_crps_m").mean()
            cells.append(f"{three:.4f} / {seven:.4f} ({100*(seven/three-1):+.1f}%)")
        rows.append([station, *cells])
    return (text + "Each NDBC cell shows the three-station / seven-station fit and the "
            "relative change in CRPS. Negative percentages indicate improvement.\n\n"
            + markdown_table(rows, "NDBC buoy") + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=Path("results/specda_gen_heads"))
    p.add_argument("--split", choices=SPLITS, default="validation")
    p.add_argument("--experiment", choices=("heads", "transfer"), required=True)
    args = p.parse_args()
    summarize = summarize_heads if args.experiment == "heads" else summarize_transfer
    summary = summarize(args.directory, args.split)
    path = args.directory / f"{args.split}_{args.experiment}.md"
    path.write_text(summary)
    print(path)


if __name__ == "__main__":
    main()
