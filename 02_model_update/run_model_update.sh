#!/bin/bash

# ============================================================
# MODEL UPDATE WORKFLOW
#
# Supports:
#     Aire
#     Calder
#
# The ONLY machine setting required in update_model.json is:
#
#     "HPC": {
#         "machine": "aire",
#         "Runfolder": "HFC236ea_model_2000"
#     }
#
# or:
#
#     "HPC": {
#         "machine": "calder",
#         "Runfolder": "HFC236ea_model_2000"
#     }
#
# All machine-specific HPC settings are defined in this
# script.
#
# ============================================================
#
# NORMAL:
#
#     ./run_model_update.sh
#
# WORKER:
#
#     ./run_model_update.sh --worker /absolute/path/update_model.json
#
# ============================================================
#
# AUTOMATIC TIMEOUT RESTART
#
# A continuation job is submitted before model_update.py starts.
#
# The continuation has an afterany dependency.
#
# When the continuation starts, it checks the parent job state.
#
# ONLY TIMEOUT allows the continuation to continue.
#
# COMPLETED / CANCELLED / FAILED / OOM / NODE_FAIL etc.
# causes the continuation to exit.
#
# ============================================================

set -euo pipefail


# ============================================================
# DETERMINE INITIAL REPOSITORY LOCATION
# ============================================================

SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "$SCRIPT_PATH")"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"


# ============================================================
# CONFIGURATION PATH
#
# IMPORTANT:
#
# The worker receives the ABSOLUTE config path as an argument.
#
# We do NOT reconstruct the config path from BASH_SOURCE
# inside the worker.
#
# This prevents Slurm /var/spool/slurm paths from being used.
# ============================================================

CONFIG="$PROJECT_ROOT/configs/update_model.json"


# ============================================================
# CHECK CONFIGURATION FILE
# ============================================================

if [[ ! -f "$CONFIG" ]]; then

    echo "ERROR: Configuration file not found:"
    echo "$CONFIG"

    exit 1

fi


# ============================================================
# READ BASIC SETTINGS FROM JSON
#
# Only:
#     machine
#     Runfolder
#     attempt_id
#     conda_env
#
# are read here.
#
# Slurm settings are defined below in this script.
# ============================================================

readarray -t CFG < <(
    python3 - "$CONFIG" <<'PY'
import json
import sys

config_file = sys.argv[1]

with open(config_file) as f:
    config = json.load(f)

hpc = config["HPC"]

print(hpc["machine"])
print(hpc["Runfolder"])
print(config.get("attempt_id", "attempt_001"))
print(
    config.get(
        "environment",
        {}
    ).get(
        "conda_env",
        "mace_env"
    )
)
PY
)


MACHINE="${CFG[0]}"
RUNFOLDER="${CFG[1]}"
ATTEMPT="${CFG[2]}"
ENV_NAME="${CFG[3]}"


# ============================================================
# MACHINE-SPECIFIC SETTINGS
# ============================================================

case "$MACHINE" in

    aire)

        ACCOUNT="chmdsh_project"

        PARTITION="gpu"

        QOS="funded_qos"

        GRES="gpu:1"

        CORES="16"

        HOURS="2-00:00:00"

        MEM="200"

        SCRATCH_ROOT="/mnt/scratch"

        MINIFORGE_MODULE="miniforge"

        ;;


    calder)

        ACCOUNT="chmdsh_project"

        PARTITION="calder-gpu-hopper"

        QOS="funded_qos"

        GRES="gpu:1"

        CORES="16"

        HOURS="2-00:00:00"

        MEM="200"

        SCRATCH_ROOT="/scratch-calder/users"

        CALDER_MODULE="calder/hopper"

        MINIFORGE_MODULE="miniforge3/26.1.1-3"

        ;;


    *)

        echo "ERROR: Unknown machine:"
        echo "$MACHINE"

        echo ""
        echo "Allowed machines:"
        echo "    aire"
        echo "    calder"

        exit 1

        ;;

esac


# ============================================================
# LOAD MACHINE MODULES
# ============================================================

if [[ "$MACHINE" == "aire" ]]; then

    module load "$MINIFORGE_MODULE"

elif [[ "$MACHINE" == "calder" ]]; then

    module load "$CALDER_MODULE"

    module load "$MINIFORGE_MODULE"

fi


# ============================================================
# CONDA
# ============================================================

if ! command -v conda >/dev/null 2>&1; then

    echo "ERROR: conda command is not available."

    exit 1

fi


CONDA_BASE="$(conda info --base)"

source "$CONDA_BASE/etc/profile.d/conda.sh"


# ============================================================
# CHECK ENVIRONMENT
# ============================================================

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then

    echo "ERROR: Conda environment does not exist:"
    echo "$ENV_NAME"

    echo ""
    echo "Available environments:"
    conda env list

    exit 1

fi


# ============================================================
# ACTIVATE ENVIRONMENT
# ============================================================

conda activate "$ENV_NAME"

PYTHON="$(command -v python)"


# ============================================================
# SCRATCH PATH
# ============================================================

SCRATCH="$SCRATCH_ROOT/$USER/$RUNFOLDER/02_model_update/$ATTEMPT"

SLURM_LOG_DIR="$SCRATCH/slurm_logs"

STATUS="$SCRATCH/STATUS"

NEXT_JOB_FILE="$SCRATCH/next_job_id.txt"


# ============================================================
# NORMAL LAUNCHER
# ============================================================

if [[ "${1:-}" != "--worker" ]]; then

    echo ""
    echo "============================================================"
    echo "MODEL UPDATE LAUNCHER"
    echo "============================================================"

    echo "PROJECT ROOT = $PROJECT_ROOT"

    echo "CONFIG       = $CONFIG"

    echo ""

    echo "Machine      = $MACHINE"

    echo "Environment  = $ENV_NAME"

    echo "Account      = $ACCOUNT"

    echo "Partition    = $PARTITION"

    echo "QOS          = $QOS"

    echo "GRES         = $GRES"

    echo "CPUs         = $CORES"

    echo "Time         = $HOURS"

    echo "Memory       = ${MEM}G"

    echo "Scratch      = $SCRATCH_ROOT"

    echo "Runfolder    = $RUNFOLDER"

    echo "Attempt      = $ATTEMPT"

    echo ""

    echo "Python       = $PYTHON"

    echo ""

    echo "============================================================"

    echo ""


    # ========================================================
    # CREATE LOG DIRECTORY
    # ========================================================

    mkdir -p "$SLURM_LOG_DIR"


    # ========================================================
    # VERIFY CONFIG AGAIN
    # ========================================================

    if [[ ! -f "$CONFIG" ]]; then

        echo "ERROR: Configuration file not found:"
        echo "$CONFIG"

        exit 1

    fi


    # ========================================================
    # SUBMIT WORKER
    #
    # IMPORTANT:
    #
    # The absolute CONFIG path is passed as a positional
    # argument.
    #
    # Therefore the worker does not depend on:
    #
    #     /var/spool/slurm
    #
    # ========================================================

    JOB_ID="$(
        sbatch \
            --parsable \
            --export=ALL,PROJECT_ROOT="$PROJECT_ROOT",MODEL_UPDATE_SCRATCH="$SCRATCH_ROOT" \
            --account="$ACCOUNT" \
            --partition="$PARTITION" \
            --qos="$QOS" \
            --gres="$GRES" \
            --cpus-per-task="$CORES" \
            --mem="${MEM}G" \
            --time="$HOURS" \
            --job-name=MACE_AL_update \
            --output="$SLURM_LOG_DIR/model_update_%j.out" \
            --error="$SLURM_LOG_DIR/model_update_%j.err" \
            "$SCRIPT_DIR/run_model_update.sh" \
            --worker \
            "$CONFIG"
    )"


    echo ""
    echo "============================================================"
    echo "MODEL UPDATE SUBMITTED"
    echo "============================================================"

    echo "Job ID      : $JOB_ID"

    echo "Config      : $CONFIG"

    echo "Machine     : $MACHINE"

    echo "Partition   : $PARTITION"

    echo "Scratch     : $SCRATCH"

    echo ""

    echo "Monitor with:"
    echo "    squeue -j $JOB_ID"

    echo ""

    echo "Output:"
    echo "    $SLURM_LOG_DIR/model_update_${JOB_ID}.out"

    echo ""

    echo "Error:"
    echo "    $SLURM_LOG_DIR/model_update_${JOB_ID}.err"

    echo ""

    echo "============================================================"

    exit 0

fi


# ============================================================
# WORKER MODE
# ============================================================

# IMPORTANT:
#
# Worker arguments:
#
#     $1 = --worker
#     $2 = ABSOLUTE CONFIG PATH
#
# Do NOT derive CONFIG from BASH_SOURCE here.
# ============================================================

if [[ -z "${2:-}" ]]; then

    echo "ERROR: Worker did not receive the configuration path."

    echo ""

    echo "Expected:"
    echo "    $SCRIPT_DIR/run_model_update.sh --worker /absolute/path/update_model.json"

    exit 1

fi


CONFIG="$2"


# ============================================================
# VERIFY ABSOLUTE CONFIG PATH
# ============================================================

if [[ "$CONFIG" != /* ]]; then

    echo "ERROR: Configuration path is not absolute:"
    echo "$CONFIG"

    exit 1

fi


if [[ ! -f "$CONFIG" ]]; then

    echo "ERROR: Configuration file not found:"
    echo "$CONFIG"

    echo ""

    echo "Worker arguments were:"
    printf '  %q\n' "$@"

    exit 1

fi


# ============================================================
# DETERMINE PROJECT ROOT FROM CONFIG PATH
#
# This is now completely independent of the Slurm spool
# directory.
#
# CONFIG:
#
# /users/lgjs798/PlasmaDissociation_MACE_ActiveLearning/
# configs/update_model.json
#
# becomes:
#
# /users/lgjs798/PlasmaDissociation_MACE_ActiveLearning
# ============================================================

PROJECT_ROOT="$(cd "$(dirname "$CONFIG")/.." && pwd)"

SCRIPT_DIR="$PROJECT_ROOT/02_model_update"


# ============================================================
# RECHECK CONFIG
# ============================================================

if [[ ! -f "$PROJECT_ROOT/configs/update_model.json" ]]; then

    echo "ERROR: Repository configuration file not found:"
    echo "$PROJECT_ROOT/configs/update_model.json"

    exit 1

fi


# ============================================================
# IMPORTANT:
#
# The CONFIG passed to the worker is the authoritative path.
# ============================================================

echo ""
echo "============================================================"
echo "MODEL UPDATE GPU WORKER"
echo "============================================================"

echo "Job ID       : ${SLURM_JOB_ID:-UNKNOWN}"

echo "Node         : $(hostname)"

echo "Machine      : $MACHINE"

echo "Project root : $PROJECT_ROOT"

echo "Config       : $CONFIG"

echo "Environment  : $ENV_NAME"

echo "Partition    : $PARTITION"

echo "QOS          : $QOS"

echo "GPU          : $GRES"

echo "Scratch root : $SCRATCH_ROOT"

echo "Scratch      : $SCRATCH"

echo ""

echo "============================================================"

echo ""


# ============================================================
# CHECK model_update.py
# ============================================================

if [[ ! -f "$PROJECT_ROOT/model_update.py" ]]; then

    echo "ERROR: model_update.py not found:"
    echo "$PROJECT_ROOT/model_update.py"

    exit 1

fi


# ============================================================
# CHECK SOURCE MODEL
#
# This uses the SAME source_model value as model_update.py.
# ============================================================

SOURCE_MODEL="$(
    "$PYTHON" - "$CONFIG" <<'PY'
import json
import sys

with open(sys.argv[1]) as f:
    config = json.load(f)

print(config["source_model"])
PY
)"


SOURCE_MODEL_DIR="$PROJECT_ROOT/models/$SOURCE_MODEL"

SOURCE_MODEL_FILE="$SOURCE_MODEL_DIR/model.model"

SOURCE_CHECKPOINT_DIR="$SOURCE_MODEL_DIR/checkpoints"


echo "Source model : $SOURCE_MODEL"

echo "Model dir    : $SOURCE_MODEL_DIR"

echo ""


if [[ ! -d "$SOURCE_MODEL_DIR" ]]; then

    echo "ERROR: Source model directory not found:"
    echo "$SOURCE_MODEL_DIR"

    exit 1

fi


if [[ ! -f "$SOURCE_MODEL_FILE" ]]; then

    echo "ERROR: Source model file not found:"
    echo "$SOURCE_MODEL_FILE"

    exit 1

fi


if [[ ! -d "$SOURCE_CHECKPOINT_DIR" ]]; then

    echo "ERROR: Source checkpoint directory not found:"
    echo "$SOURCE_CHECKPOINT_DIR"

    exit 1

fi


echo "Source model files:"
ls -lh "$SOURCE_MODEL_DIR"

echo ""

echo "============================================================"
echo ""


# ============================================================
# ENVIRONMENT CHECK
# ============================================================

echo "============================================================"
echo "ENVIRONMENT CHECK"
echo "============================================================"

"$PYTHON" - <<'PY'
import sys

import torch
import ase
import mace

print("Python       :", sys.executable)
print("ASE          :", ase.__version__)
print("MACE         :", getattr(mace, "__version__", "unknown"))
print("PyTorch      :", torch.__version__)
print("CUDA         :", torch.cuda.is_available())

if torch.cuda.is_available():

    print("CUDA runtime :", torch.version.cuda)

    print(
        "GPU          :",
        torch.cuda.get_device_name(0)
    )

else:

    print("GPU          : NONE")
PY

echo ""

echo "============================================================"
echo ""


# ============================================================
# CUDA REQUIREMENT
# ============================================================

REQUIRE_CUDA="$(
    "$PYTHON" - "$CONFIG" <<'PY'
import json
import sys

with open(sys.argv[1]) as f:
    config = json.load(f)

print(
    str(
        config.get(
            "environment",
            {}
        ).get(
            "require_cuda",
            True
        )
    ).lower()
)
PY
)"


if [[ "$REQUIRE_CUDA" == "true" ]]; then

    CUDA_AVAILABLE="$(
        "$PYTHON" -c \
        "import torch; print(torch.cuda.is_available())"
    )"

    if [[ "$CUDA_AVAILABLE" != "True" ]]; then

        echo "ERROR: CUDA is required but unavailable."

        exit 1

    fi

fi


# ============================================================
# CREATE SCRATCH DIRECTORIES
# ============================================================

mkdir -p "$SCRATCH"

mkdir -p "$SLURM_LOG_DIR"


# ============================================================
# SHOW VALIDATION PATH
# ============================================================

VALIDATION_PATH="$(
    "$PYTHON" - "$CONFIG" <<'PY'
import json
import sys

with open(sys.argv[1]) as f:
    config = json.load(f)

path = (
    config
    .get("data_selection", {})
    .get("validation_path", "")
)

print(path)
PY
)"


echo "Validation path:"
echo "$VALIDATION_PATH"

echo ""


if [[ -n "$VALIDATION_PATH" ]]; then

    if [[ ! -f "$VALIDATION_PATH" ]]; then

        echo "ERROR: Validation dataset not found:"
        echo "$VALIDATION_PATH"

        exit 1

    fi

    echo "Validation dataset exists."

else

    echo "No explicit validation path in JSON."

    echo "model_update.py will use its fallback."

fi


echo ""

echo "============================================================"
echo ""


# ============================================================
# PARENT JOB
# ============================================================

PARENT_JOB_ID="${PARENT_JOB_ID:-}"


# ============================================================
# CONTINUATION WORKER
# ============================================================

if [[ -n "$PARENT_JOB_ID" ]]; then

    echo "============================================================"
    echo "CONTINUATION WORKER"
    echo "============================================================"

    echo "Current job : $SLURM_JOB_ID"

    echo "Parent job  : $PARENT_JOB_ID"

    echo ""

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


    echo "Parent state: ${PARENT_STATE:-UNKNOWN}"

    echo ""


    case "$PARENT_STATE" in

        TIMEOUT|TIMEOUT*)

            echo "Parent job TIMED OUT."

            echo "Continuation is allowed."

            ;;


        COMPLETED|COMPLETED*)

            echo "Parent job completed normally."

            echo "No restart required."

            exit 0

            ;;


        CANCELLED|CANCELLED*)

            echo "Parent job was cancelled."

            echo "No restart will be performed."

            exit 0

            ;;


        FAILED|FAILED*)

            echo "Parent job FAILED."

            echo "No restart will be performed."

            exit 0

            ;;


        OUT_OF_MEMORY|OUT_OF_MEMORY*)

            echo "Parent job ran out of memory."

            echo "No restart will be performed."

            exit 0

            ;;


        NODE_FAIL|NODE_FAIL*)

            echo "Parent job failed because of NODE_FAIL."

            echo "No restart will be performed."

            exit 0

            ;;


        PREEMPTED|PREEMPTED*)

            echo "Parent job was PREEMPTED."

            echo "No restart will be performed."

            exit 0

            ;;


        DEADLINE|DEADLINE*)

            echo "Parent job reached DEADLINE."

            echo "No restart will be performed."

            exit 0

            ;;


        *)

            echo "WARNING: Parent state is unknown."

            echo "No automatic restart will be performed."

            exit 0

            ;;

    esac


    echo ""

    echo "============================================================"

    echo ""

fi


# ============================================================
# CHECK TERMINAL STATUS
# ============================================================

if [[ -f "$STATUS" ]]; then

    STATUS_VALUE="$(tr -d '[:space:]' < "$STATUS")"

    echo "Existing STATUS:"
    echo "$STATUS_VALUE"

    echo ""

    case "$STATUS_VALUE" in

        CANDIDATE_READY_FOR_USER_APPROVAL|READY_FOR_MANUAL_REVIEW)

            echo "Model update already completed."

            cat "$STATUS"

            exit 0

            ;;


        NO_HIGH_ERROR_CONFIGURATIONS)

            echo "No high-error configurations."

            cat "$STATUS"

            exit 0

            ;;


        MODEL_OK_USE_EXISTING)

            echo "Existing model already satisfies criteria."

            cat "$STATUS"

            exit 0

            ;;

    esac

fi


# ============================================================
# PRE-SUBMIT TIMEOUT CONTINUATION
# ============================================================

NEXT_JOB_ID=""


if [[ "${MACE_AL_RESTART_CHAIN:-1}" == "1" ]]; then

    echo "============================================================"
    echo "PREPARING TIMEOUT CONTINUATION"
    echo "============================================================"

    echo "Current job : $SLURM_JOB_ID"

    echo "Config      : $CONFIG"

    echo ""


    NEXT_JOB_ID="$(
        sbatch \
            --parsable \
            --export=ALL,PROJECT_ROOT="$PROJECT_ROOT",MODEL_UPDATE_SCRATCH="$SCRATCH_ROOT" \
            --dependency="afterany:${SLURM_JOB_ID}" \
            --account="$ACCOUNT" \
            --partition="$PARTITION" \
            --qos="$QOS" \
            --gres="$GRES" \
            --cpus-per-task="$CORES" \
            --mem="${MEM}G" \
            --time="$HOURS" \
            --job-name=MACE_AL_update \
            --output="$SLURM_LOG_DIR/model_update_%j.out" \
            --error="$SLURM_LOG_DIR/model_update_%j.err" \
            "$SCRIPT_DIR/run_model_update.sh" \
            --worker \
            "$CONFIG"
    )"


    echo "$NEXT_JOB_ID" > "$NEXT_JOB_FILE"


    echo "Current job : $SLURM_JOB_ID"

    echo "Next job    : $NEXT_JOB_ID"

    echo "Dependency  : afterany:$SLURM_JOB_ID"

    echo ""

    echo "The continuation receives the same absolute config:"
    echo "$CONFIG"

    echo ""

    echo "============================================================"

    echo ""

fi


# ============================================================
# GPU CHECK
# ============================================================

echo "============================================================"
echo "GPU CHECK"
echo "============================================================"

nvidia-smi

echo ""

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-not_set}"

echo ""

echo "============================================================"

echo ""


# ============================================================
# MOVE TO REPOSITORY
# ============================================================

cd "$PROJECT_ROOT"


# ============================================================
# RUN MODEL UPDATE
# ============================================================

echo "============================================================"
echo "STARTING model_update.py"
echo "============================================================"

echo ""

echo "Python:"
echo "$PYTHON"

echo ""

echo "Config:"
echo "$CONFIG"

echo ""

echo "Command:"
echo "$PYTHON $PROJECT_ROOT/model_update.py --config $CONFIG"

echo ""

echo "============================================================"

echo ""


MODEL_UPDATE_EXIT=0

set +e

"$PYTHON" \
    "$PROJECT_ROOT/model_update.py" \
    --config "$CONFIG"

MODEL_UPDATE_EXIT=$?

set -e


# ============================================================
# SUCCESS
# ============================================================

if [[ "$MODEL_UPDATE_EXIT" -eq 0 ]]; then

    echo ""

    echo "============================================================"
    echo "MODEL UPDATE FINISHED"
    echo "============================================================"


    FINAL_STATUS=""

    if [[ -f "$STATUS" ]]; then

        FINAL_STATUS="$(
            tr -d '[:space:]' < "$STATUS"
        )"

        echo ""

        echo "STATUS:"
        cat "$STATUS"

    fi


    # ========================================================
    # CANCEL CONTINUATION IF NO MORE WORK IS REQUIRED
    # ========================================================

    if [[ -n "$NEXT_JOB_ID" ]]; then

        case "$FINAL_STATUS" in

            CANDIDATE_READY_FOR_USER_APPROVAL|READY_FOR_MANUAL_REVIEW|NO_HIGH_ERROR_CONFIGURATIONS|MODEL_OK_USE_EXISTING)

                echo ""

                echo "Cancelling continuation:"
                echo "$NEXT_JOB_ID"

                scancel "$NEXT_JOB_ID" || true

                ;;


            *)

                echo ""

                echo "No recognised terminal status."

                echo "Continuation remains available for TIMEOUT."

                ;;

        esac

    fi


    echo ""

    echo "============================================================"
    echo "MODEL UPDATE WORKER COMPLETED"
    echo "============================================================"

    exit 0

fi


# ============================================================
# FAILURE
# ============================================================

echo ""

echo "============================================================"
echo "MODEL UPDATE FAILED"
echo "============================================================"

echo "Exit code: $MODEL_UPDATE_EXIT"


if [[ -n "$NEXT_JOB_ID" ]]; then

    echo ""

    echo "Cancelling continuation because model_update.py failed."

    scancel "$NEXT_JOB_ID" || true

fi


echo ""

echo "============================================================"

exit "$MODEL_UPDATE_EXIT"
