#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

#CONFIG="${1:-$SCRIPT_DIR/configs/existing_data_analysis.json}"
CONFIG="${1:-$ROOT/configs/existing_data_analysis.json}"

CONFIG="$(realpath "$CONFIG")"

# ============================================================
# DETECT MACHINE
# ============================================================

if [[ -d "/scratch-calder/users/$USER" ]]; then
    MACHINE="calder"
else
    MACHINE="aire"
fi

echo "============================================================"
echo "EXISTING DATA TRAJECTORY ANALYSIS"
echo "============================================================"
echo "Machine : $MACHINE"
echo "Config  : $CONFIG"
echo "============================================================"

# ============================================================
# LOAD ENVIRONMENT
# ============================================================

if [[ "$MACHINE" == "calder" ]]; then

    module load calder/cpu
    module load miniforge3/26.1.1-3

elif [[ "$MACHINE" == "aire" ]]; then

    module load miniforge

else

    echo "ERROR: Unknown machine."
    exit 1

fi

if ! command -v conda >/dev/null 2>&1; then

    echo "ERROR: conda is not available after loading modules."

    echo "Machine: $MACHINE"

    exit 1

fi

CONDA_BASE="$(conda info --base)"

source "$CONDA_BASE/etc/profile.d/conda.sh"

conda activate plasma

echo ""
echo "============================================================"
echo "PYTHON ENVIRONMENT"
echo "============================================================"

echo "Machine:"
echo "$MACHINE"

echo "Conda environment:"
echo "$CONDA_DEFAULT_ENV"

echo "Python:"
which python

python --version

echo "NumPy:"
python -c "import numpy; print(numpy.__version__)"

echo "ASE:"
python -c "import ase; print(ase.__version__)"

echo "============================================================"

# ============================================================
# RUN ANALYSIS
# ============================================================

cd "$ROOT"

exec python \
    "$SCRIPT_DIR/analyse_trajectories.py" \
    --config "$CONFIG"
