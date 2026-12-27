# GReTo benchmark kit for METR-LA

A complete, reproducible pipeline to run GReTo (Zhou et al., ICLR 2023) on METR-LA, compare it fairly with baselines, stress-test it, and analyse where it wins or fails. Built around the released `GReTo.py`, which on its own cannot run: it loads five preprocessed files (`STdata.npy`, `adj01.npy`, `M_pos.pt`, `M_neg.pt`, `ND_t.pt`) that are not in the repository.

## Files

| File | What it does |
| --- | --- |
| `prepare_data.py` | Reads `metr-la.csv`, builds the road graph, chronological 70/10/20 split, scaler, and GReTo's homophily inputs (M and ND) |
| `homophily.py` | Temporal homophily measures: per-sample edge labels, neighbourhood distribution, global and per-node homophily |
| `models.py` | GReTo ported from `GReTo.py` (same layers and sizes), the same backbone with GCN / SAGE / no spatial layer, MLP and LSTM |
| `common.py` | On-the-fly batching, stress-test perturbations, masked metrics, persistence and historical-average baselines |
| `train.py` | Trains one model with one seed, picks the checkpoint on validation, tests once, saves metrics and predictions |
| `evaluate.py` | Stress tests on trained checkpoints: missing sensors, noise, edge removal, wrong edges, wrong homophily labels |
| `summarize.py` | Mean ± std over seeds, GReTo's gain over each model, Wilcoxon test on per-sensor MAE |
| `analyze.py` | Error by local homophily, sensor homophily, hour of day, abrupt changes, degree, missing inputs; homophily drift |
| `run_benchmark.sh` | The whole study in five stages |
| `tools/make_synthetic.py` | METR-LA-shaped data with controlled heterophily and drift, for smoke tests and stress tests |

## 1. Setup

```bash
conda create -n greto python=3.11 -y && conda activate greto
# install torch for your CUDA version from https://pytorch.org, then:
pip install -r requirements.txt
```

`torch_geometric` is not needed: the GCN and SAGE layers are written in plain PyTorch. They match `GCNConv` (self-loops, symmetric normalisation, edge weights).

Put two files in `data/`:

- `metr-la.csv`: the file you downloaded. It has a timestamp column plus 207 sensor columns, at 5-minute steps; 0 means missing.
- `distances_la_2012.csv`: road distances between sensors, from the DCRNN repository: https://github.com/liyaguang/DCRNN/tree/master/data/sensor_graph. With it, the graph is the standard thresholded Gaussian kernel used by DCRNN, Graph WaveNet and most METR-LA papers (1,515 directed edges, 1,722 entries with self-loops). Without it, the script falls back to a k-nearest-neighbour graph on training-period correlation.

## 2. Smoke test first (about 10 minutes on a laptop CPU)

```bash
python tools/make_synthetic.py --header data/metr-la.csv --distances data/distances_la_2012.csv --days 10 --out data/syn.csv
python prepare_data.py --csv data/syn.csv --distances data/distances_la_2012.csv --out data/syn --oracle
for m in persistence ha mlp none gcn greto; do
  python train.py --data data/syn --model $m --out_len 12 --epochs 2 --max_batches 10 --out results_syn
done
python summarize.py --results results_syn --data data/syn
python analyze.py --data data/syn --results results_syn --setting H12_window
```

If all of this runs, the pipeline works on your machine. The numbers mean nothing scientifically.

## 3. Full run on METR-LA (GPU)

```bash
python prepare_data.py --csv data/metr-la.csv --distances data/distances_la_2012.csv --out data/metrla --oracle
STAGE=1 bash run_benchmark.sh   # sanity: persistence, historical average, a 5-epoch GReTo
STAGE=2 bash run_benchmark.sh   # reproduce the released 1-step setting, 5 seeds, all models
STAGE=3 bash run_benchmark.sh   # standard 12-step protocol (15/30/60 min), 5 seeds, all models
STAGE=4 bash run_benchmark.sh   # GReTo ablations, oracle upper bound, data scarcity
STAGE=5 bash run_benchmark.sh   # stress tests, summary tables, stratified analysis
```

Preparing METR-LA takes a few minutes and about 1 GB of disk for M and ND. Stage 2 is the reproduction; do not move on until its numbers are close to the target below.

## 4. Reproduction target

The bottom of the released `GReTo.py` logs its own best run in the 1-step (5-minute) setting after 150 epochs: **MAE 2.0633, MAPE 5.07%, RMSE 3.6912**. Compare stage 2 with this, and with the METR-LA table in the paper only after checking which horizon the paper reports. The paper's headline is a 3.60% improvement on METR-LA.

Record both "as released" (`--unmasked_loss`) and "unified protocol" numbers in the reproduction log in your reading guide.

## 5. What differs from the released GReTo.py, and why

| # | Released code | This kit | Why it matters |
| --- | --- | --- | --- |
| 1 | Loads `M_pos`, `M_neg`, `ND_t`, `adj01` with no script to make them | Rebuilt in `homophily.py`: an edge is positive (negative) if the two sensors' speed changes in the input window correlate above +0.3 (below −0.3); ND = share of positive, negative, neutral neighbours | A reconstruction from the paper's idea. Ask the authors for their script; if theirs differs, swap it in |
| 2 | Predicts only 1 step ahead (5 min) | `--out_len 1` (released) or `--out_len 12` (standard: 15/30/60 min) | METR-LA papers report 15/30/60 min; a 5-minute result is not comparable with them |
| 3 | `L1Loss` on all targets, including missing zeros | Masked MAE; `--unmasked_loss` reproduces the original | Unmasked, the model learns to predict 0 mph during sensor outages |
| 4 | Scaler mean/std computed over speeds and the ND_t columns together, zeros included | Mean/std of non-missing training speeds only | The released scaling mixes two different quantities |
| 5 | Missing inputs enter as 0 mph, about 7 standard deviations below the mean | Missing inputs set to the mean (0 after scaling) | Outages otherwise look like extreme congestion |
| 6 | Edge weights 1 + M in both branches; no negative weights | Same by default; `--edge_weighting mask` or `distance` as variants | The paper calls this "signed" message passing; the code keeps every edge and gives labelled edges weight 2 |
| 7 | One fixed seed, `cuda:1` hard-coded, `psi` hard-coded to 64 channels, GAT branch crashes (float head size), `timeconv1` run twice | 5 seeds, automatic device, sizes taken from the model, GAT omitted | Bugs that do not change the GReTo result but block other settings |
| 8 | Checkpoint chosen on validation loss, test run once | Same | Good practice, kept (unlike HeterGCL's released code) |
| 9 | If the authors' M used the future target, it leaks | `--m_mode oracle` builds labels that include one future step | The gap between oracle and window runs measures how much GReTo depends on knowing future homophily. A comment in `GReTo.py` shows M mattered: "wrong M" MAE 2.64 vs "correct M" 2.40 |

## 6. Outputs

- `results/<run>.json`: arguments, test metrics at each reported horizon, training curve, time per epoch, parameter count, peak GPU memory.
- `results/preds/<run>.npz`: test predictions (float16), used by the summary and analysis scripts.
- `results/summary.md` and `summary.csv`: one table per setting, mean ± std over seeds, GReTo's gain and Wilcoxon p-value.
- `results/analysis_<setting>_step<k>/report.md`, CSVs and PNGs: the stratified analysis.
- `results/stress/<run>.json`: MAE at each perturbation level.

## 7. Analyses that point to research gaps

| Question | Where | What a gap looks like |
| --- | --- | --- |
| Does GReTo help where neighbourhoods are heterophilic? | `analyze.py`, MAE by local homophily | GReTo's advantage over GCN should grow in the 0–0.4 buckets; if not, its homophily handling is not doing its job |
| Does homophily drift between training and test? | `analyze.py`, homophily drift and KS test | A large KS statistic means a model trained on one homophily regime is tested on another |
| How much does GReTo rely on correct homophily labels? | Oracle vs window runs; `m_flip` stress test | A big oracle gap or a steep `m_flip` curve means estimating homophily without the future is the open problem |
| Does it handle sudden congestion? | `analyze.py`, abrupt changes | All models usually fail most here; a method that helps on abrupt changes is publishable |
| Is the graph even helping? | `none` and `mlp` vs `gcn` and `greto`; `edge_drop` stress test | If removing edges barely hurts, the spatial part adds little |
| Does it need many labels? | `--train_frac 0.1 / 0.3` | A large drop with less data motivates the self-supervised direction in your plan |
| Which part of GReTo matters? | `--no_neg`, `--no_psi`, `--k 1`, `--edge_weighting distance` | Parts whose removal changes nothing are candidates to replace |

Turn each into a falsifiable hypothesis before you run it, as in the reading guide's "Finding the gap" section.

## 8. What the smoke test already showed (synthetic data, to verify on METR-LA)

On synthetic data, the graph models (GCN, GReTo) trained much more slowly than the same backbone without a spatial layer. With all edges removed, GCN and GReTo learned as fast as the temporal-only model. So the slowdown comes from neighbour averaging, not from a bug. The released block has no skip connection, so a sensor keeps only about 1/(degree + 1) of its own signal after each graph layer, while road neighbours often have very different speeds.

`--residual` adds a skip connection as an extension to test (it is not part of GReTo). Validation MAE after a short training run (1-step task, synthetic data with 15% opposite-moving sensors):

| Model | Training steps (batch) | Validation MAE |
| --- | --- | --- |
| GCN backbone, as released | 150 (8) | 4.10 |
| GCN backbone + skip connection | 150 (8) | 2.01 |
| GReTo, as released | 400 (16) | 5.74 |
| GReTo + skip connection | 150 (8) | 2.00 |

This shows slower convergence early in training, not a final result. The authors' own log reaches MAE 2.06 on METR-LA after 150 full epochs. Test it properly in stage 4: if the skip connection reaches the same or better MAE in fewer epochs on METR-LA, that is a concrete, explainable weakness of the released design (it ignores the ego/neighbour separation that heterophily papers such as H2GCN recommend).

## 9. Limitations of this kit

- The M/ND preprocessing is a reconstruction (see item 1). Report it as such.
- GAT is not included; add it with `torch_geometric.nn.GATConv` if needed.
- GReTo is slow on CPU (about 2 minutes per epoch on 2,000 synthetic samples); use a GPU for METR-LA.
- Published METR-LA results often add time-of-day as an input; use `--tod` for all models when you compare with them, and never mix settings in one table.
