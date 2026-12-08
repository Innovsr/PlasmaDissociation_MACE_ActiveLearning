#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -n "${PROJECT_ROOT:-}" ]]; then
    ROOT="$PROJECT_ROOT"
    SCRIPT_DIR="$ROOT/05_existing_data"
else
    ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
fi

if [[ "${1:-}" == "--worker" ]]; then
    CONFIG="${CONFIG_PATH:?CONFIG_PATH is required for worker}"
else
    CONFIG="${1:-$ROOT/configs/existing_data_training.json}"
fi

# Convert config path to an absolute path.
CONFIG="$(cd "$(dirname "$CONFIG")" && pwd)/$(basename "$CONFIG")"

# ============================================================
# READ HPC CONFIGURATION
# ============================================================

eval "$(python - "$CONFIG" <<'PY'
import json
import sys

config = json.load(
    open(sys.argv[1])
)

hpc = config["HPC"]

for key in (
    "machine",
    "account",
    "partition",
    "qos",
    "gres",
    "cpus",
    "memory",
    "time",
    "runfolder"
):

    value = hpc.get(
        key,
        ""
    )

    print(
        f'{key.upper()}={value!r}'
    )
PY
)"


JOB_NAME="ExistingDataMACE"


LOG_DIR="${RUNFOLDER:-existing_data_training}/logs"

LOG_DIR="${LOG_DIR//\$USER/$USER}"

mkdir -p "$LOG_DIR"


# ============================================================
# SUBMIT WORKER IF CALLED FROM LOGIN NODE
# ============================================================

if [[ -z "${SLURM_JOB_ID:-}" ]]; then

    EXTRA=()

    [[ -n "${QOS:-}" ]] && \
        EXTRA+=(--qos="$QOS")

    [[ -n "${GRES:-}" ]] && \
        EXTRA+=(--gres="$GRES")

    exec sbatch \
        --parsable \
        --account="$ACCOUNT" \
        --partition="$PARTITION" \
        --cpus-per-task="$CPUS" \
        --mem="${MEMORY}G" \
        --time="$TIME" \
        "${EXTRA[@]}" \
        --job-name="$JOB_NAME" \
        --output="$LOG_DIR/existing_data_%j.out" \
        --error="$LOG_DIR/existing_data_%j.err" \
        --export=ALL,PROJECT_ROOT="$ROOT",CONFIG_PATH="$CONFIG" \
        "$SCRIPT_DIR/run_existing_data_train.sh" \
        --worker

fi


CONFIG="${CONFIG_PATH:-$CONFIG}"

PARENT_JOB_ID="${PARENT_JOB_ID:-}"

TRAIN_ARGS=()


# ============================================================
# TIMEOUT CONTINUATION
#
# Only TIMEOUT is allowed to create a restart.
# ============================================================

if [[ -n "$PARENT_JOB_ID" ]]; then

    PARENT_STATE="$(
        sacct \
            -X \
            -j "$PARENT_JOB_ID" \
            --format=State \
            --noheader \
            --parsable2 \
            2>/dev/null |
        head -n 1 |
        tr -d '[:space:]'
    )"

    case "$PARENT_STATE" in

        TIMEOUT|TIMEOUT*)

            echo ""
            echo "================================================"
            echo "MACE TIMEOUT CONTINUATION"
            echo "================================================"

            echo "Parent job : $PARENT_JOB_ID"
            echo "State      : $PARENT_STATE"

            echo "Continuing from checkpoint."

            TRAIN_ARGS=(
                --restart
            )

            ;;

        *)

            echo ""
            echo "Parent job $PARENT_JOB_ID"
            echo "state=$PARENT_STATE"

            echo "No continuation required."

            exit 0

            ;;

    esac

fi


# ============================================================
# LOAD PYTHON / MACE ENVIRONMENT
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


if ! command -v conda >/dev/null 2>&1; then

    echo "ERROR: conda command is unavailable."

    exit 1

fi


CONDA_BASE="$(
    conda info --base
)"

source \
    "$CONDA_BASE/etc/profile.d/conda.sh"


conda activate mace_env


echo ""
echo "================================================"
echo "MACE ENVIRONMENT"
echo "================================================"

echo "Machine: $MACHINE"

echo "Conda environment: $CONDA_DEFAULT_ENV"

echo "Python:"

which python

python --version

python -c \
    "import numpy, ase; print('NumPy:', numpy.__version__); print('ASE:', ase.__version__)"


# ============================================================
# MOVE TO REPOSITORY
# ============================================================

cd "$ROOT"


# ============================================================
# CREATE ONE CONTINUATION WORKER
#
# The child is submitted with afterany.
#
# It will inspect the actual parent state when it starts.
#
# Therefore:
#
# TIMEOUT    -> restart
# COMPLETED  -> exit
# FAILED     -> exit
# CANCELLED  -> exit
# ============================================================

NEXT_JOB_ID=""

if [[ "${MACE_EXISTING_RESTART_CHAIN:-1}" == "1" ]]; then

    NEXT_JOB_ID="$(
        sbatch \
            --parsable \
            --dependency="afterany:${SLURM_JOB_ID}" \
            --account="$ACCOUNT" \
            --partition="$PARTITION" \
            --cpus-per-task="$CPUS" \
            --mem="${MEMORY}G" \
            --time="$TIME" \
            ${QOS:+--qos="$QOS"} \
            ${GRES:+--gres="$GRES"} \
            --job-name="$JOB_NAME" \
            --export=ALL,\
PROJECT_ROOT="$ROOT",\
CONFIG_PATH="$CONFIG",\
PARENT_JOB_ID="$SLURM_JOB_ID" \
            --output="$LOG_DIR/existing_data_%j.out" \
            --error="$LOG_DIR/existing_data_%j.err" \
	    "$ROOT/05_existing_data/run_existing_data_train.sh" \
            --worker
    )"

    echo "$NEXT_JOB_ID" \
        > "$SCRIPT_DIR/next_job_id.txt"

    echo ""
    echo "Continuation worker submitted:"
    echo "$NEXT_JOB_ID"

fi


# ============================================================
# RUN MACE
# ============================================================

python \
    "$SCRIPT_DIR/existing_data_train.py" \
    --config "$CONFIG" \
    "${TRAIN_ARGS[@]}"


# ============================================================
# NORMAL COMPLETION
#
# Cancel the continuation worker because it is no longer needed.
# ============================================================

if [[ -n "$NEXT_JOB_ID" ]]; then

    scancel "$NEXT_JOB_ID" || true

    echo ""
    echo "Normal MACE completion."

    echo "Continuation job cancelled:"
    echo "$NEXT_JOB_ID"

fi
