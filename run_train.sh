#!/bin/bash
# Run from project root: ./run_train.sh
cd "$(dirname "$0")"
export PYTHONPATH="$PWD:$PYTHONPATH"
python3 train_model.py
