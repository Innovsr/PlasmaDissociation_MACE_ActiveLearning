#!/bin/bash

set -euo pipefail


# ============================================================
# PATHS
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"


# ============================================================
# CONFIG
# ============================================================

if [[ $# -lt 1 ]]; then

    CONFIG="$ROOT/configs/existing_data_validation.json"

else

    CONFIG="$1"

fi


# Convert config path to absolute path

CONFIG="$(
    cd "$(dirname "$CONFIG")" &&
    pwd
)/$(basename "$CONFIG")"


# ============================================================
# READ MACHINE FROM CONFIG
# ============================================================

MACHINE="$(
    python - "$CONFIG" <<'PY'
import json
import sys

config_path = sys.argv[1]

with open(config_path, "r") as f:
    cfg = json.load(f)

print(
    cfg.get("HPC", {}).get(
        "machine",
        ""
    )
)
PY
)"


if [[ -z "$MACHINE" ]]; then

    echo "ERROR: HPC.machine is not defined in:"
    echo "$CONFIG"

    exit 1

fi


# ============================================================
# HEADER
# ============================================================

echo "============================================================"
echo "EXISTING DATA VALIDATION DATASET"
echo "============================================================"

echo "Machine : $MACHINE"
echo "Config  : $CONFIG"

echo "============================================================"


# ============================================================
# LOAD PYTHON ENVIRONMENT
# ============================================================

if [[ "$MACHINE" == "calder" ]]; then

    module load calder/cpu
    module load miniforge3/26.1.1-3

elif [[ "$MACHINE" == "aire" ]]; then

    module load miniforge

else

    echo "ERROR: Unknown machine: $MACHINE"

    exit 1

fi


# ============================================================
# CHECK CONDA
# ============================================================

if ! command -v conda >/dev/null 2>&1; then

    echo "ERROR: conda command is unavailable."

    echo "Machine: $MACHINE"

    exit 1

fi


# ============================================================
# INITIALISE CONDA
# ============================================================

CONDA_BASE="$(
    conda info --base
)"


source \
    "$CONDA_BASE/etc/profile.d/conda.sh"


# ============================================================
# ACTIVATE ENVIRONMENT
# ============================================================

conda activate plasma


# ============================================================
# PYTHON ENVIRONMENT CHECK
# ============================================================

echo ""
echo "============================================================"
echo "PYTHON ENVIRONMENT"
echo "============================================================"

echo "Machine:"
echo "$MACHINE"

echo ""

echo "Conda environment:"
echo "$CONDA_DEFAULT_ENV"

echo ""

echo "Python:"
which python

python --version

echo ""

python - <<'PY'
import numpy
import ase

print("NumPy:")
print(numpy.__version__)

print("ASE:")
print(ase.__version__)
PY

echo "============================================================"


# ============================================================
# RUN VALIDATION DATASET CREATION
# ============================================================

echo ""
echo "============================================================"
echo "CREATING VALIDATION DATASET"
echo "============================================================"

python "$SCRIPT_DIR/create_validation_set.py" \
    --config "$CONFIG"


# ============================================================
# FINISHED
# ============================================================

echo ""
echo "============================================================"
echo "VALIDATION DATASET CREATION FINISHED"
echo "============================================================"

echo "Config:"
echo "$CONFIG"

echo "============================================================"
