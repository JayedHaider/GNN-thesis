#!/usr/bin/env bash
# Full GReTo benchmark on METR-LA. Run from the greto_bench folder on a GPU machine.
# Expected time on one modern GPU: roughly 1-3 days for everything below; start with STAGE=1.
set -euo pipefail

DATA_CSV=${DATA_CSV:-data/metr-la.csv}
DIST_CSV=${DIST_CSV:-data/distances_la_2012.csv}
PREP=${PREP:-data/metrla}
OUT=${OUT:-results}
SEEDS=${SEEDS:-"0 1 2 3 4"}
STAGE=${STAGE:-all}   # 1 = sanity, 2 = reproduction, 3 = standard protocol, 4 = ablations, 5 = stress + analysis

# 0. Prepare data once (honest and oracle edge labels)
if [ ! -f "$PREP/data.npz" ]; then
  python prepare_data.py --csv "$DATA_CSV" --distances "$DIST_CSV" --out "$PREP" --oracle
fi

run() { python train.py --data "$PREP" --out "$OUT" "$@"; }

# 1. Sanity: non-learned baselines and one quick GReTo run
if [[ $STAGE == 1 || $STAGE == all ]]; then
  for H in "--out_len 1" "--out_len 12"; do
    run --model persistence $H
    run --model ha $H
  done
  run --model greto --out_len 1 --epochs 5 --tag sanity
fi

# 2. Reproduction of the released setting: 1 step (5 min) ahead.
#    Target from the authors' own log in GReTo.py: MAE 2.063, RMSE 3.691, MAPE 5.07%.
#    Run the released loss first (unmasked), then the unified protocol (masked loss).
if [[ $STAGE == 2 || $STAGE == all ]]; then
  for s in $SEEDS; do
    run --model greto --out_len 1 --epochs 150 --patience 150 --unmasked_loss --seed "$s"
    for m in greto gcn sage none mlp lstm; do
      run --model "$m" --out_len 1 --epochs 150 --seed "$s"
    done
  done
fi

# 3. Standard METR-LA protocol: predict 12 steps, report 15/30/60 min (horizons 3/6/12)
if [[ $STAGE == 3 || $STAGE == all ]]; then
  for s in $SEEDS; do
    for m in greto gcn sage none mlp lstm; do
      run --model "$m" --out_len 12 --epochs 100 --seed "$s"
    done
  done
fi

# 4. Ablations and diagnostics for GReTo (standard protocol)
if [[ $STAGE == 4 || $STAGE == all ]]; then
  for s in $SEEDS; do
    run --model greto --out_len 12 --seed "$s" --no_neg
    run --model greto --out_len 12 --seed "$s" --no_psi
    run --model greto --out_len 12 --seed "$s" --k 1
    run --model greto --out_len 12 --seed "$s" --edge_weighting distance   # labels ignored
    run --model greto --out_len 12 --seed "$s" --residual                  # extension
    run --model greto --out_len 12 --seed "$s" --m_mode oracle             # leakage upper bound, NOT a result
    for f in 0.1 0.3; do
      run --model greto --out_len 12 --seed "$s" --train_frac "$f"
      run --model gcn --out_len 12 --seed "$s" --train_frac "$f"
    done
  done
fi

# 5. Stress tests, summary and stratified analysis
if [[ $STAGE == 5 || $STAGE == all ]]; then
  python evaluate.py --data "$PREP" --out "$OUT/stress" \
    --runs "$OUT"/greto_H12_window_s0.json "$OUT"/gcn_H12_window_s0.json \
           "$OUT"/sage_H12_window_s0.json "$OUT"/none_H12_window_s0.json "$OUT"/lstm_H12_window_s0.json
  python summarize.py --results "$OUT" --data "$PREP"
  python analyze.py --data "$PREP" --results "$OUT" --setting H12_window --step 12
  python analyze.py --data "$PREP" --results "$OUT" --setting H12_window --step 3
  python analyze.py --data "$PREP" --results "$OUT" --setting step1_window --step 1
fi
