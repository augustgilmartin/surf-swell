"""Train and score the three generative heads on the team's fixed year splits."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.eval.metrics import crps_ensemble, crps_gaussian, spread_skill
from src.models.specda import BUCKETS, EPS_HS, prep_station, year_mask
from src.models.specda_gen_heads import GenerativeSpecDA

NDBC = ("51101", "46026", "46042")
CDIP = ("51201", "46214", "46219", "46225")
SPLITS = {"validation": ([2012, 2013, 2014, 2015, 2018, 2019], 2016),
          "test": ([2012, 2013, 2014, 2015, 2016, 2018, 2019], 2017)}


def load_data(directory, names, split):
    train_years, eval_year = SPLITS[split]
    parts = []
    for i, name in enumerate(names):
        path = directory / f"{name}.npz"
        with np.load(path) as z:
            axes = tuple(z[key] for key in ("freq", "lead_h", "bands_s", "members"))
            if i == 0:
                reference = axes
            elif any(not np.array_equal(a, b) for a, b in zip(reference, axes)):
                raise ValueError(f"Incompatible forecast axes at station {name}")
            issues = z["issue"]
            if np.any(issues[1:] <= issues[:-1]) or not np.array_equal(axes[1], np.arange(0,169,3)):
                raise ValueError(f"Unexpected issue or lead grid at {name}")
            for year in train_years + [eval_year]:
                if not year_mask(issues, [year]).any():
                    raise ValueError(f"No issue dates for {name} in {year}")
        p = prep_station(str(path), i, train_years)
        p.pop("fc")
        parts.append(p)
    d = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    issues = d.pop("issue")
    d["emos_feat"] = np.concatenate((np.log(np.maximum(d["mu_e"], 0) + EPS_HS),
                                      np.log(d["sd_e"])), axis=-1)
    if not all(np.isfinite(d[k]).all() for k in ("spec", "emos_feat", "mu_e", "sd_e")):
        raise ValueError("Nonfinite forecast predictors or fitted EMOS parameters")
    return ({k: torch.from_numpy(v) for k, v in d.items()},
            year_mask(issues, train_years), year_mask(issues, [eval_year]), reference[1])


def train(model, data, train_mask, loss_fn, epochs, seed):
    rng = np.random.default_rng(seed)
    indices = np.flatnonzero(train_mask & data["obs"].isfinite().any(dim=(1, 2)).numpy())
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    for epoch in range(epochs):
        order = rng.permutation(indices)
        for start in range(0, len(order), 32):
            batch = {k: v[order[start:start+32]] for k, v in data.items()}
            optimizer.zero_grad()
            loss = loss_fn(batch)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite training loss in epoch {epoch+1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
    model.eval()


def score_samples(samples, obs, emos_mu, emos_sd, leads, rng):
    """Input axes are issue, lead, band, member. Mask only missing observations."""
    scores = {}
    for lo, hi in BUCKETS:
        leads_in_bucket = (leads >= lo) & (leads < hi)
        y = obs[:, leads_in_bucket].reshape(-1)
        valid = np.isfinite(y)
        if not valid.any():
            scores[f"{lo}-{hi-1}h"] = {"count": 0}
            continue
        y = y[valid]
        s = samples[:, leads_in_bucket].reshape(-1, samples.shape[-1])[valid]
        if not np.isfinite(s).all():
            raise ValueError("Nonfinite ensemble member at a scored observation")
        # crps_ensemble forms the member-pair matrix. Bound peak allocation.
        total = 0.
        for pos in range(0, len(y), 1024):
            total += crps_ensemble(s[pos:pos+1024], y[pos:pos+1024], fair=True).sum()
        below = (s < y[:, None]).sum(-1)
        tied = (s == y[:, None]).sum(-1)
        ranks = below + rng.integers(0, tied + 1)
        baseline = crps_gaussian(emos_mu[:, leads_in_bucket].reshape(-1)[valid],
                                 emos_sd[:, leads_in_bucket].reshape(-1)[valid], y)
        scores[f"{lo}-{hi-1}h"] = {
            "count": len(y), "fair_crps_m": float(total / len(y)),
            "emos_crps_m": float(baseline.mean()), "spread_skill": spread_skill(s, y),
            "rank_counts": np.bincount(ranks, minlength=s.shape[-1]+1).tolist(),
        }
    return scores


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--aligned", type=Path, default=Path("data/aligned"))
    ap.add_argument("--out", type=Path, default=Path("results/specda_gen_heads"))
    ap.add_argument("--split", choices=SPLITS, default="validation")
    ap.add_argument("--heads", nargs="+", choices=("noise", "flow", "cvae"), default=["noise","flow","cvae"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=25)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data, tr, ev, leads = load_data(args.aligned, NDBC, args.split)
    inds = np.flatnonzero(ev)
    for head in args.heads:
        for seed in args.seeds:
            torch.manual_seed(seed)
            model = GenerativeSpecDA(data["spec"].shape[-1], len(leads), data["obs"].shape[-1],
                                     data["inn"].shape[1], len(NDBC), head)
            train(model, data, tr, model.loss, args.epochs, seed)
            torch.manual_seed(10000 + seed)
            with torch.no_grad():
                draws = []
                for start in range(0, len(inds), 16):
                    b = {k: v[inds[start:start+16]] for k, v in data.items()}
                    draws.append(model.draw(b, model.encode(b), 32).movedim(1,-1).numpy())
            samples = np.concatenate(draws)
            rng = np.random.default_rng(10000 + seed)
            row = {}
            for index, name in enumerate((*NDBC, "pooled")):
                selected = np.ones(len(inds),bool) if name == "pooled" else data["sid"][inds].numpy() == index
                keys = ("obs", "mu_e", "sd_e")
                row[name] = score_samples(samples[selected], *(data[k][inds[selected]].numpy() for k in keys), leads, rng)
            result = dict(head=head, seed=seed, split=args.split, epochs=args.epochs, members=32, scores=row)
            path = args.out / f"{args.split}_{head}_s{seed}.json"
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            temp.replace(path)
            print(path, flush=True)


if __name__ == "__main__":
    main()
