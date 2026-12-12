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
    python3 - "$CONFIG" <<'PY'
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
# SELECT PYTHON ENVIRONMENT
# ============================================================

if [[ "$MACHINE" == "calder" ]]; then

    # --------------------------------------------------------
    # CALDER
    #
    # Do NOT load:
    #
    #     calder/cpu
    #     miniforge3/26.1.1-3
    #
    # The Calder modulefile used by the old version of this
    # script is not available.
    #
    # Use the existing mace_env directly.
    # --------------------------------------------------------

    PYTHON="$HOME/.conda/envs/mace_env/bin/python"

elif [[ "$MACHINE" == "aire" ]]; then

    # --------------------------------------------------------
    # AIRE
    # --------------------------------------------------------

    module load miniforge

    # Initialise conda

    if ! command -v conda >/dev/null 2>&1; then

        echo "ERROR: conda command is unavailable on Aire."

        exit 1

    fi

    CONDA_BASE="$(
        conda info --base
    )"

    source \
        "$CONDA_BASE/etc/profile.d/conda.sh"

    conda activate plasma

    PYTHON="$(which python)"

else

    echo "ERROR: Unknown machine: $MACHINE"

    echo "Machine must be either:"
    echo "  calder"
    echo "  aire"

    exit 1

fi


# ============================================================
# CHECK PYTHON
# ============================================================

if [[ ! -x "$PYTHON" ]]; then

    echo ""
    echo "ERROR: Python executable was not found:"
    echo "$PYTHON"
    echo ""

    if [[ "$MACHINE" == "calder" ]]; then

        echo "Check that the mace_env environment exists:"
        echo ""
        echo "  ls -l \$HOME/.conda/envs/mace_env/bin/python"
        echo ""

    fi

    exit 1

fi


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

echo "Python:"
echo "$PYTHON"

echo ""

"$PYTHON" --version

echo ""

"$PYTHON" - <<'PY'
import sys

print("Python executable:")
print(sys.executable)

try:
    import numpy

    print("")
    print("NumPy:")
    print(numpy.__version__)

except Exception as e:

    print("")
    print("ERROR: NumPy could not be imported.")
    print(e)
    raise SystemExit(1)


try:
    import ase

    print("")
    print("ASE:")
    print(ase.__version__)

except Exception as e:

    print("")
    print("ERROR: ASE could not be imported.")
    print(e)
    raise SystemExit(1)

PY

echo "============================================================"


# ============================================================
# RUN VALIDATION DATASET CREATION
# ============================================================

echo ""
echo "============================================================"
echo "CREATING VALIDATION DATASET"
echo "============================================================"

"$PYTHON" "$SCRIPT_DIR/create_validation_set.py" \
    --config "$CONFIG"


# ============================================================
# FINISHED
# ============================================================

echo ""
echo "============================================================"
echo "VALIDATION DATASET CREATION FINISHED"
echo "============================================================"

echo "Machine:"
echo "$MACHINE"

echo ""

echo "Python:"
echo "$PYTHON"

echo ""

echo "Config:"
echo "$CONFIG"

echo "============================================================"
