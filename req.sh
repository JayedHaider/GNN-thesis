#!/bin/bash
# conda create -n greto python=3.11 -y && conda activate greto
# # install torch for your CUDA version from https://pytorch.org, then:
# pip install -r requirements.txt

python3 tools/make_synthetic.py --header data/metr-la.csv --distances data/distances_la_2012.csv --days 10 --out data/syn.csv
python3 prepare_data.py --csv data/syn.csv --distances data/distances_la_2012.csv --out data/syn --oracle
for m in persistence ha mlp none gcn greto; do
  python3 train.py --data data/syn --model $m --out_len 12 --epochs 2 --max_batches 10 --out results_syn
done
python3 summarize.py --results results_syn --data data/syn
python3 analyze.py --data data/syn --results results_syn --setting H12_window