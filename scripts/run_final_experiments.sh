#!/usr/bin/env bash
# The follow-up experiments the reviewers asked for, end to end on the 2017 test split.
# Needs data/aligned/{51101,46026,46042}.npz (see docs/REPRODUCE.md, step 1). Writes results/final_extra/.
#
#   bash scripts/run_final_experiments.sh            # everything
#   PARTS="specda linear bootstrap" bash scripts/run_final_experiments.sh   # a subset
#
# Parts:
#   specda     SpecDA, 3 seeds, saves per-issue predictions (the reported model, rerun to get predictions)
#   linear     matched-input linear baseline (src/models/specda_linear.py), same 3 seeds and settings
#   baselines  raw NOAA, EMOS and the simple baselines on 2017, saved per buoy (raw NOAA's 2017 CRPS)
#   bootstrap  moving-block bootstrap CIs over issue days (needs specda and linear)
#   warp       SpecDA-Gen timing-vs-smoothing controls: linear, none, whole, smooth x 3 seeds
set -euo pipefail
cd "$(dirname "$0")/.."

# Everything below can be overridden by environment variables (the smoke test uses tiny settings).
A3=${A3:-"data/aligned/51101.npz data/aligned/46026.npz data/aligned/46042.npz"}
TR7=${TR7:-2012,2013,2014,2015,2016,2018,2019}
TEST=${TEST:-2017}
VALB=${VALB:-2016}            # year passed as --val to the baselines script (it scores --test)
SEEDS=${SEEDS:-"0 1 2"}
EPOCHS=${EPOCHS:-25}          # SpecDA and linear (reported setting)
GEN_EPOCHS=${GEN_EPOCHS:-15}  # SpecDA-Gen (reported setting)
REPS=${REPS:-2000}
OUT=${OUT:-results/final_extra}
PARTS=${PARTS:-"specda linear baselines bootstrap warp"}
export NT=${NT:-4}
mkdir -p "$OUT"
for f in $A3; do [ -f "$f" ] || { echo "missing $f (see docs/REPRODUCE.md step 1)"; exit 1; }; done
has() { [[ " $PARTS " == *" $1 "* ]]; }

if has specda; then
  for s in $SEEDS; do
    python -m src.models.specda --aligned $A3 --train $TR7 --val $TEST --seeds $s --variants full \
      --epochs $EPOCHS --dim 32 --layers 1 --lr 1e-3 --wd 0.1 --tag _s$s --out $OUT/specda | tee -a $OUT/specda.log
  done
fi

if has linear; then
  for s in $SEEDS; do
    python -m src.models.specda --arch linear --aligned $A3 --train $TR7 --val $TEST --seeds $s --variants full \
      --epochs $EPOCHS --dim 32 --layers 1 --lr 1e-3 --wd 0.1 --tag _s$s --out $OUT/linear | tee -a $OUT/linear.log
  done
fi

if has baselines; then
  for f in $A3; do
    python -m src.baselines.run --aligned $f --train $TR7 --val $VALB --test $TEST --use-test --out $OUT/baselines \
      | tee -a $OUT/baselines.log
  done
fi

if has bootstrap; then
  sp=$(ls $OUT/specda/pred_full_s*.npz | paste -sd, -)
  ln=$(ls $OUT/linear/pred_full_s*.npz | paste -sd, -)
  python -m src.experiments.bootstrap_ci --model specda=$sp --model linear=$ln \
    --block 7 --reps $REPS --seed 0 --out $OUT/bootstrap_ci.json | tee $OUT/bootstrap_ci.log
fi

if has warp; then
  for w in linear none whole smooth; do
    for s in $SEEDS; do
      python -m src.models.specda_gen --aligned $A3 --train $TR7 --val $TEST --warp $w --seed $s --epochs $GEN_EPOCHS \
        --tag warp_${w}_s$s --out $OUT/warp | tee -a $OUT/warp.log
    done
  done
  OUT=$OUT python - <<'EOF'
import glob, json, os
out = os.environ["OUT"]
rows = {}
for p in sorted(glob.glob(os.path.join(out, "warp", "warp_*.json"))):
    tag = os.path.basename(p)[5:-5]                      # e.g. linear_s0
    w, s = tag.rsplit("_s", 1)
    rows.setdefault(w, []).append(json.load(open(p))["crps"])
summary = {w: {k: sum(r[k] for r in rs) / len(rs) for k in rs[0]} | {"n_seeds": len(rs)} for w, rs in rows.items()}
json.dump(summary, open(os.path.join(out, "warp_summary.json"), "w"), indent=1)
for w, v in summary.items():
    print(w, {k: round(x, 4) for k, x in v.items() if k != "n_seeds"}, "seeds:", v["n_seeds"])
EOF
fi
echo "done: $OUT"
