"""Evaluate Gaussian SpecDA on held-out CDIP stations and retrain on all seven."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.eval.metrics import crps_gaussian
from src.models.f7_generator import gaussian_crps
from src.models.specda import BUCKETS, SpecDA, predict
from src.models.specda_gen_run import CDIP, NDBC, SPLITS, load_data, train


def run_transfer(data, tr, ev, leads, seed, epochs, train_all):
    names = NDBC + CDIP
    n_trained = len(names) if train_all else len(NDBC)
    torch.manual_seed(seed)
    model = SpecDA(data["spec"].shape[-1], len(leads), data["obs"].shape[-1],
                   data["inn"].shape[1], len(names), d=32, layers=1)

    def loss(batch):
        mu, log_sd = predict(model, batch)
        obs = batch["obs"]
        return gaussian_crps(mu, log_sd, obs.nan_to_num())[obs.isfinite()].mean()

    train(model, data, tr & (data["sid"].numpy() < n_trained), loss, epochs, seed)
    predictions = []
    with torch.no_grad():
        if not train_all:
            # A new station has no learned ID. Use the mean of the source embeddings.
            weight = model.st_emb.weight
            weight[n_trained:].copy_(weight[:n_trained].mean(0))
        rows = np.flatnonzero(ev)
        for start in range(0, len(rows), 32):
            batch = {key: value[rows[start:start+32]] for key, value in data.items()}
            mu, log_sd = predict(model, batch)
            predictions.append(crps_gaussian(mu.numpy(), log_sd.exp().numpy(), batch["obs"].numpy()))
    crps = np.concatenate(predictions)
    obs, mu_e, sd_e = (data[key][rows].numpy() for key in ("obs", "mu_e", "sd_e"))
    baseline = crps_gaussian(mu_e, sd_e, obs)
    if not np.isfinite(crps[np.isfinite(obs)]).all():
        raise ValueError("Nonfinite Gaussian prediction")
    station = data["sid"][rows].numpy()
    results = {}
    for i, name in enumerate((*names, "NDBC_pooled")):
        mask = station < len(NDBC) if name == "NDBC_pooled" else station == i
        row = {}
        for low, high in BUCKETS:
            block = (leads >= low) & (leads < high)
            model_scores, emos_scores = crps[mask][:, block], baseline[mask][:, block]
            count = int(np.isfinite(model_scores).sum())
            values = {"count": count}
            if count:
                values.update(specda_crps_m=float(np.nanmean(model_scores)),
                              emos_crps_m=float(np.nanmean(emos_scores)))
            row[f"{low}-{high-1}h"] = values
        results[name] = row
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aligned", type=Path, default=Path("data/aligned"))
    parser.add_argument("--out", type=Path, default=Path("results/specda_gen_heads"))
    parser.add_argument("--split", choices=SPLITS, default="validation")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data, tr, ev, leads = load_data(args.aligned, NDBC + CDIP, args.split)
    for seed in args.seeds:
        for mode in ("ndbc_only", "all_seven"):
            scores = run_transfer(data, tr, ev, leads, seed, args.epochs, mode == "all_seven")
            path = args.out / f"{args.split}_transfer_{mode}_s{seed}.json"
            temp = path.with_suffix(".tmp")
            result = dict(seed=seed, training_stations=NDBC if mode == "ndbc_only" else NDBC + CDIP,
                          split=args.split, epochs=args.epochs, scores=scores)
            temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            temp.replace(path)
            print(path, flush=True)


if __name__ == "__main__":
    main()
