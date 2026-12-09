#!/bin/bash

# ============================================================
# MODEL UPDATE WORKFLOW
#
# Supports:
#     Aire
#     Calder
#
# The machine is selected ONLY in:
#
#     configs/update_model.json
#
# Example:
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
# Machine-specific Slurm/module settings are kept HERE,
# not in update_model.json.
#
# ============================================================
#
# NORMAL USE:
#
#     ./run_model_update.sh
#
# WORKER MODE:
#
#     ./run_model_update.sh --worker
#
# ============================================================
#
# AUTOMATIC TIMEOUT RESTART
#
# A continuation job is submitted before model_update.py starts.
#
# The continuation has an afterany dependency.
#
# When it starts it checks the parent job state.
#
# ONLY TIMEOUT allows continuation.
#
# COMPLETED / CANCELLED / FAILED / OOM / NODE_FAIL / etc.
# causes the continuation to exit.
#
# ============================================================

set -euo pipefail


# ============================================================
# BASIC PATHS
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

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
# READ MACHINE AND BASIC SETTINGS
#
# We use the system Python only for reading JSON.
# The actual conda environment is loaded afterwards.
# ============================================================

readarray -t CFG < <(
    python3 - "$CONFIG" <<'PY'
import json
import sys

config_file = sys.argv[1]

with open(config_file) as f:
    c = json.load(f)

hpc = c["HPC"]
env = c.get("environment", {})

print(hpc["machine"])
print(hpc["Runfolder"])
print(c.get("attempt_id", "attempt_001"))
print(env.get("conda_env", "mace_env"))
PY
)


MACHINE="${CFG[0]}"
RUNFOLDER="${CFG[1]}"
ATTEMPT="${CFG[2]}"
ENV_NAME="${CFG[3]}"


# ============================================================
# MACHINE-SPECIFIC HPC SETTINGS
#
# KEEP THESE SETTINGS HERE.
#
# DO NOT put them in update_model.json.
# ============================================================
case "$MACHINE" in

    aire)

        PARTITION="gpu"
        QOS="funded_qos"
        GRES="gpu:1"

        CORES="16"
        HOURS="2-00:00:00"
        MEM="200"

        SCRATCH_ROOT="/mnt/scratch"

        MODULE_MINIFORGE="miniforge"

        ;;


    calder)

        PARTITION="calder-gpu-hopper"
        QOS="funded_qos"
        GRES="gpu:1"

        CORES="16"
        HOURS="2-00:00:00"
        MEM="200"

        SCRATCH_ROOT="/scratch-calder/users"

        MODULE_CALDER="calder/hopper"
        MODULE_MINIFORGE="miniforge3/26.1.1-3"

        ;;


    *)

        echo "ERROR: Unknown machine:"
        echo "$MACHINE"

        exit 1

        ;;

esac

#case "$MACHINE" in
#
#    aire)
#
#        PARTITION="gpu"
#        QOS="funded_qos"
#        GRES="gpu:1"
#
#        CORES="16"
#        HOURS="2-00:00:00"
#        MEM="200"
#
#        MODULE_MINIFORGE="miniforge"
#
#        ;;
#
#
#    calder)
#
#        PARTITION="calder-gpu-hopper"
#        QOS="funded_qos"
#        GRES="gpu:1"
#
#        CORES="16"
#        HOURS="2-00:00:00"
#        MEM="200"
#
#        MODULE_CALDER="calder/hopper"
#        MODULE_MINIFORGE="miniforge3/26.1.1-3"
#
#        ;;
#
#
#    *)
#
#        echo "ERROR: Unknown machine:"
#        echo "$MACHINE"
#
#        echo ""
#        echo "Valid values are:"
#        echo "    aire"
#        echo "    calder"
#
#        exit 1
#
#        ;;
#
#esac


# ============================================================
# LOAD MACHINE-SPECIFIC MODULES
# ============================================================

if [[ "$MACHINE" == "aire" ]]; then

    module load "$MODULE_MINIFORGE"

elif [[ "$MACHINE" == "calder" ]]; then

    module load "$MODULE_CALDER"
    module load "$MODULE_MINIFORGE"

fi


# ============================================================
# CHECK CONDA
# ============================================================

if ! command -v conda >/dev/null 2>&1; then

    echo "ERROR: Conda is not available."

    echo "Machine:"
    echo "$MACHINE"

    exit 1

fi


# ============================================================
# INITIALISE CONDA
# ============================================================

CONDA_BASE="$(conda info --base)"

source "$CONDA_BASE/etc/profile.d/conda.sh"


# ============================================================
# CHECK ENVIRONMENT
# ============================================================

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then

    echo "ERROR: Conda environment '$ENV_NAME' does not exist."

    echo ""
    echo "Machine:"
    echo "$MACHINE"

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


if [[ -z "$PYTHON" ]]; then

    echo "ERROR: Python was not found."

    exit 1

fi


# ============================================================
# LAUNCHER MODE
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
    echo "Account      = chmdsh_project"
    echo "Partition    = $PARTITION"
    echo "QOS          = $QOS"
    echo "GRES         = $GRES"
    echo "CPUs         = $CORES"
    echo "Time         = $HOURS"
    echo "Memory       = ${MEM}G"
    echo "Runfolder    = $RUNFOLDER"
    echo "Attempt      = $ATTEMPT"

    echo ""
    echo "Python       = $PYTHON"

    echo "============================================================"
    echo ""


    # ========================================================
    # SLURM LOG DIRECTORY
    # ========================================================

    #SLURM_LOG_DIR="/mnt/scratch/$USER/$RUNFOLDER/02_model_update/$ATTEMPT/slurm_logs"
    SLURM_LOG_DIR="$SCRATCH_ROOT/$USER/$RUNFOLDER/02_model_update/$ATTEMPT/slurm_logs"

    mkdir -p "$SLURM_LOG_DIR"


    echo "SLURM logs   = $SLURM_LOG_DIR"

    echo ""
    echo "============================================================"
    echo ""


    # ========================================================
    # SUBMIT FIRST GPU WORKER
    # ========================================================

    JOB_ID="$(
        sbatch \
            --parsable \
            --export=ALL,PROJECT_ROOT="$PROJECT_ROOT",MODEL_UPDATE_SCRATCH="$SCRATCH_ROOT"\
            --account="chmdsh_project" \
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
            --worker
    )"


    echo "============================================================"
    echo "MODEL UPDATE SUBMITTED"
    echo "============================================================"

    echo "Job ID : $JOB_ID"
    echo ""

    echo "Monitor with:"
    echo "    squeue -j $JOB_ID"
    echo ""

    echo "SLURM output:"
    echo "    $SLURM_LOG_DIR/model_update_${JOB_ID}.out"
    echo ""

    echo "SLURM error:"
    echo "    $SLURM_LOG_DIR/model_update_${JOB_ID}.err"
    echo ""

    echo "============================================================"

    exit 0

fi


# ============================================================
# WORKER MODE
# ============================================================

ROOT="${PROJECT_ROOT:?PROJECT_ROOT was not supplied by launcher}"

SCRIPT_DIR="$ROOT/02_model_update"

CONFIG="$ROOT/configs/update_model.json"


echo ""
echo "============================================================"
echo "MODEL UPDATE GPU WORKER"
echo "============================================================"

echo "Job ID       : ${SLURM_JOB_ID:-UNKNOWN}"
echo "Node         : $(hostname)"
echo "Machine      : $MACHINE"
echo "ROOT         : $ROOT"
echo "CONFIG       : $CONFIG"
echo "Environment  : $ENV_NAME"
echo "Partition    : $PARTITION"
echo "QOS          : $QOS"
echo "GPU          : $GRES"

echo "============================================================"
echo ""


# ============================================================
# CHECK REQUIRED FILES
# ============================================================

if [[ ! -f "$CONFIG" ]]; then

    echo "ERROR: Configuration file not found:"
    echo "$CONFIG"

    exit 1

fi


if [[ ! -f "$ROOT/model_update.py" ]]; then

    echo "ERROR: model_update.py not found:"
    echo "$ROOT/model_update.py"

    exit 1

fi


# ============================================================
# CHECK PYTHON / MACE ENVIRONMENT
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
    print("GPU          :", torch.cuda.get_device_name(0))
else:
    print("GPU          : None")
PY

echo "============================================================"
echo ""


# ============================================================
# CHECK CUDA REQUIREMENT
# ============================================================

REQUIRE_CUDA="$(
    "$PYTHON" - "$CONFIG" <<'PY'
import json
import sys

with open(sys.argv[1]) as f:
    c = json.load(f)

print(
    str(
        c.get("environment", {})
         .get("require_cuda", True)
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

        echo "ERROR: CUDA is required but is not available."

        exit 1

    fi

fi


# ============================================================
# SCRATCH DIRECTORIES
# ============================================================

#SCRATCH="/mnt/scratch/$USER/$RUNFOLDER/02_model_update/$ATTEMPT"
SCRATCH="$SCRATCH_ROOT/$USER/$RUNFOLDER/02_model_update/$ATTEMPT"

STATUS="$SCRATCH/STATUS"

NEXT_JOB_FILE="$SCRATCH/next_job_id.txt"

SLURM_LOG_DIR="$SCRATCH/slurm_logs"

mkdir -p "$SCRATCH"
mkdir -p "$SLURM_LOG_DIR"


echo "Scratch      : $SCRATCH"
echo "SLURM logs   : $SLURM_LOG_DIR"
echo ""


# ============================================================
# PARENT JOB INFORMATION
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


    # ========================================================
    # FIND PARENT STATE
    # ========================================================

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


    # ========================================================
    # ONLY TIMEOUT ALLOWS CONTINUATION
    # ========================================================

    case "$PARENT_STATE" in

        TIMEOUT|TIMEOUT*)

            echo "Parent job timed out."
            echo "Automatic MACE restart is allowed."

            ;;


        COMPLETED|COMPLETED*)

            echo "Parent job completed normally."
            echo "No restart is required."

            exit 0

            ;;


        CANCELLED|CANCELLED*)

            echo "Parent job was cancelled."
            echo "No restart will be submitted."

            exit 0

            ;;


        FAILED|FAILED*)

            echo "Parent job failed."
            echo "No restart will be submitted."

            exit 0

            ;;


        OUT_OF_MEMORY|OUT_OF_MEMORY*)

            echo "Parent job ran out of memory."
            echo "No restart will be submitted."

            exit 0

            ;;


        NODE_FAIL|NODE_FAIL*)

            echo "Parent job failed because of NODE_FAIL."
            echo "No restart will be submitted."

            exit 0

            ;;


        PREEMPTED|PREEMPTED*)

            echo "Parent job was PREEMPTED."
            echo "No restart will be submitted."

            exit 0

            ;;


        DEADLINE|DEADLINE*)

            echo "Parent job reached a deadline."
            echo "No restart will be submitted."

            exit 0

            ;;


        *)

            echo "WARNING: Parent state could not be safely identified."
            echo "Parent state = ${PARENT_STATE:-UNKNOWN}"
            echo "No automatic restart will be submitted."

            exit 0

            ;;

    esac


    echo "============================================================"
    echo ""

fi


# ============================================================
# CHECK FOR TERMINAL STATUS
# ============================================================

if [[ -f "$STATUS" ]]; then

    STATUS_VALUE="$(tr -d '[:space:]' < "$STATUS")"

    echo "Current model-update STATUS:"
    echo "$STATUS_VALUE"
    echo ""

    case "$STATUS_VALUE" in

        CANDIDATE_READY_FOR_USER_APPROVAL|READY_FOR_MANUAL_REVIEW)

            echo "Model update already completed."
            echo "No further continuation is required."

            cat "$STATUS"

            exit 0

            ;;


        NO_HIGH_ERROR_CONFIGURATIONS)

            echo "No high-error configurations were found."
            echo "No further continuation is required."

            cat "$STATUS"

            exit 0

            ;;


        MODEL_OK_USE_EXISTING)

            echo "Existing model already satisfies the criteria."
            echo "No further continuation is required."

            cat "$STATUS"

            exit 0

            ;;

    esac

fi


# ============================================================
# PREPARE AUTOMATIC TIMEOUT CONTINUATION
# ============================================================

NEXT_JOB_ID=""


if [[ "${MACE_AL_RESTART_CHAIN:-1}" == "1" ]]; then

    echo "============================================================"
    echo "PREPARING AUTOMATIC TIMEOUT CONTINUATION"
    echo "============================================================"

    echo "Current job : $SLURM_JOB_ID"

    if [[ -n "$PARENT_JOB_ID" ]]; then

        echo "Parent job  : $PARENT_JOB_ID"
        echo "Parent state: TIMEOUT"

    else

        echo "This is the first model-update worker."

    fi

    echo ""
    echo "Preparing continuation job."
    echo ""


    # ========================================================
    # SUBMIT ONE CHILD
    # ========================================================

    NEXT_JOB_ID="$(
        sbatch \
            --parsable \
            --export=ALL,PROJECT_ROOT="$ROOT",PARENT_JOB_ID="$SLURM_JOB_ID",MODEL_UPDATE_SCRATCH="$SCRATCH_ROOT"\
            --dependency="afterany:${SLURM_JOB_ID}" \
            --account="chmdsh_project" \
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
            --worker
    )"


    echo "$NEXT_JOB_ID" > "$NEXT_JOB_FILE"


    echo "Current job : $SLURM_JOB_ID"
    echo "Next job    : $NEXT_JOB_ID"
    echo "Dependency  : afterany:$SLURM_JOB_ID"
    echo ""

    echo "The next job will ONLY continue if this job"
    echo "actually reaches SLURM TIMEOUT."

    echo ""
    echo "If this job completes normally, the next job"
    echo "will start briefly and then exit."

    echo ""
    echo "If this job is cancelled or fails, the next job"
    echo "will start briefly, detect the parent state,"
    echo "and exit without creating another job."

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

echo "============================================================"
echo ""


# ============================================================
# MOVE TO PROJECT ROOT
# ============================================================

cd "$ROOT"


# ============================================================
# RUN MODEL UPDATE
# ============================================================

MODEL_UPDATE_EXIT=0

set +e

"$PYTHON" "$ROOT/model_update.py" --config "$CONFIG"

MODEL_UPDATE_EXIT=$?

set -e


# ============================================================
# NORMAL COMPLETION
# ============================================================

if [[ "$MODEL_UPDATE_EXIT" -eq 0 ]]; then

    echo ""
    echo "============================================================"
    echo "MODEL UPDATE SCRIPT FINISHED"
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
    # CANCEL UNNECESSARY CONTINUATION
    # ========================================================

    if [[ -n "$NEXT_JOB_ID" ]]; then

        case "$FINAL_STATUS" in

            CANDIDATE_READY_FOR_USER_APPROVAL|READY_FOR_MANUAL_REVIEW|NO_HIGH_ERROR_CONFIGURATIONS|MODEL_OK_USE_EXISTING)

                echo ""
                echo "============================================================"
                echo "CANCELLING UNNECESSARY CONTINUATION"
                echo "============================================================"

                echo "Continuation job: $NEXT_JOB_ID"

                scancel "$NEXT_JOB_ID" || true

                echo "Continuation cancelled."

                echo "============================================================"

                ;;


            *)

                echo ""
                echo "WARNING:"
                echo "model_update.py returned successfully but"
                echo "no recognised terminal STATUS was found."

                echo ""
                echo "The continuation remains available"
                echo "for a genuine SLURM TIMEOUT."

                ;;

        esac

    fi


    echo ""
    echo "============================================================"
    echo "MODEL UPDATE WORKER FINISHED SUCCESSFULLY"
    echo "============================================================"

    exit 0

fi


# ============================================================
# MODEL UPDATE FAILED
# ============================================================

echo ""
echo "============================================================"
echo "MODEL UPDATE FAILED"
echo "============================================================"

echo "Exit code: $MODEL_UPDATE_EXIT"


# ============================================================
# CANCEL CONTINUATION ON FAILURE
# ============================================================

if [[ -n "$NEXT_JOB_ID" ]]; then

    echo ""
    echo "Cancelling continuation job because"
    echo "model_update.py failed."

    echo "Continuation job: $NEXT_JOB_ID"

    scancel "$NEXT_JOB_ID" || true

fi


echo ""
echo "============================================================"

exit "$MODEL_UPDATE_EXIT"
