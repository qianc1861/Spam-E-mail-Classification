#!/bin/bash
# Run from project root: ./run_app.sh
cd "$(dirname "$0")"
export PYTHONPATH="$PWD:$PYTHONPATH"
streamlit run app.py
