#!/usr/bin/env bash
set -e

python3 src/data_prep/clean_and_format.py
python3 src/data_prep/split_dataset.py
python3 src/training/train_qlora.py
python3 src/training/merge_weights.py
python3 src/quantization/quantize_awq.py