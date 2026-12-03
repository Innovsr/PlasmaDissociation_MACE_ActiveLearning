#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

from scripts.machine import (
    get_machine,
    get_scratch_root,
    get_bomd_environment,
    get_miniforge_module,
    get_machine_module,
    get_bomd_partition,
    get_bomd_qos,
)


ROOT = Path(__file__).resolve().parent


# ============================================================
# JSON
# ============================================================

def load_json(path):
    return json.loads(
        Path(path).read_text()
    )


# ============================================================
# MACHINE
# ============================================================

def get_machine_config(cfg):
    return get_machine(cfg)


def scratch_root(cfg):

    return (
        get_scratch_root(cfg)
        / cfg["HPC"]["Runfolder"]
        / "00_bootstrap"
    )


# ============================================================
# CONDA / PYTHON ENVIRONMENT
# ============================================================

def conda_environment(cfg):

    machine, _ = get_machine_config(cfg)

    miniforge = get_miniforge_module(cfg)

    bomd_env = get_bomd_environment(cfg)

    base_module = get_machine_module(cfg)

    module_lines = []

    # Calder requires calder/cpu before Miniforge.
    if base_module:
        module_lines.append(
            f"module load {base_module}"
        )

    # Aire:
    #   module load miniforge
    #
    # Calder:
    #   module load miniforge3/26.1.1-3
    module_lines.append(
        f"module load {miniforge}"
    )

    modules = "\n".join(
        module_lines
    )

    return f"""
# ============================================================
# PYTHON / CONDA ENVIRONMENT
# ============================================================

{modules}

echo "=============================================="
echo "LOADED MODULES"
echo "=============================================="

module list 2>&1 || true

echo "=============================================="

if ! command -v conda >/dev/null 2>&1; then

    echo "ERROR: conda command is not available."

    echo "Machine:"
    echo "{machine}"

    echo "Miniforge module:"
    echo "{miniforge}"

    exit 1

fi


# ------------------------------------------------------------
# Initialise Conda
# ------------------------------------------------------------

CONDA_BASE="$(conda info --base)"

echo "Conda base:"
echo "$CONDA_BASE"

source "$CONDA_BASE/etc/profile.d/conda.sh"


# ------------------------------------------------------------
# Activate BOMD environment
# ------------------------------------------------------------

conda activate {bomd_env}


echo "=============================================="
echo "PYTHON ENVIRONMENT"
echo "=============================================="

echo "Machine:"
echo "{machine}"

echo "Conda environment:"
echo "$CONDA_DEFAULT_ENV"

echo "Python:"
which python

python --version

echo "NumPy:"
python -c "import numpy; print(numpy.__version__)"

echo "=============================================="


# ------------------------------------------------------------
# Verify environment
# ------------------------------------------------------------

if [ "$CONDA_DEFAULT_ENV" != "{bomd_env}" ]; then

    echo "ERROR: Wrong conda environment."

    echo "Expected:"
    echo "{bomd_env}"

    echo "Actual:"
    echo "$CONDA_DEFAULT_ENV"

    exit 1

fi


python -c "import numpy" || {{
    echo "ERROR: NumPy is not available in environment:"
    echo "{bomd_env}"
    exit 1
}}

"""


# ============================================================
# SLURM
# ============================================================

def slurm_directives(cfg):

    partition = get_bomd_partition(cfg)

    qos = get_bomd_qos(cfg)

    lines = [
        f"#SBATCH --partition={partition}"
    ]

    if qos:
        lines.append(
            f"#SBATCH --qos={qos}"
        )

    return "\n".join(lines)


# ============================================================
# Q-CHEM
# ============================================================

def get_qchem_config(cfg):

    machine, machine_cfg = get_machine_config(cfg)

    bomd_cfg = machine_cfg.get(
        "bomd",
        {}
    )

    # --------------------------------------------------------
    # Aire
    # --------------------------------------------------------

    if machine == "aire":

        module_name = bomd_cfg.get(
            "qchem_module"
        )

        if not module_name:
            raise RuntimeError(
                "No qchem_module configured for Aire."
            )

        return {
            "machine": machine,
            "mode": "module",
            "module": module_name
        }

    # --------------------------------------------------------
    # Calder
    # --------------------------------------------------------

    if machine == "calder":

        qchem_root = bomd_cfg.get(
            "qchem"
        )

        if not qchem_root:
            raise RuntimeError(
                "No Q-Chem installation configured "
                "for Calder."
            )

        qchem_root = qchem_root.replace(
            "$USER",
            os.environ.get(
                "USER",
                os.environ.get(
                    "LOGNAME",
                    "unknown"
                )
            )
        )

        qchem_root = os.path.expandvars(
            os.path.expanduser(qchem_root)
        )

        path = Path(qchem_root)

        if not path.exists():
            raise RuntimeError(
                "Configured Calder Q-Chem installation "
                "does not exist:\n"
                f"  {path}"
            )

        return {
            "machine": machine,
            "mode": "direct",
            "root": path
        }

    raise RuntimeError(
        f"Unsupported machine '{machine}'."
    )


def qchem_environment(
    cfg,
    qchem_scratch
):

    qchem = get_qchem_config(cfg)

    # --------------------------------------------------------
    # Aire
    # --------------------------------------------------------

    if qchem["mode"] == "module":

        return f"""
# ============================================================
# Q-CHEM
# ============================================================

module unload qchem 2>/dev/null || true

module load {qchem["module"]}

export LM_LICENSE_FILE=27000@uol-lnx-lic01.leeds.ac.uk

export QC="$QCHEM_HOME"

export QCAUX="$QC/qcaux"

export QCPROG="$QC/exe/qcprog.exe"

export QCPROG_S="$QC/exe/qcprog.exe_s"

export PATH="$QC/bin:$QC/exe:$PATH"

export QCSCRATCH="{qchem_scratch}"

mkdir -p "$QCSCRATCH"

echo "=============================================="
echo "Q-CHEM"
echo "=============================================="

echo "Q-Chem module:"
echo "{qchem["module"]}"

echo "Q-Chem root:"
echo "$QC"

echo "Q-Chem executable:"
echo "$QCPROG"

echo "Q-Chem scratch:"
echo "$QCSCRATCH"

echo "=============================================="


if [ ! -x "$QCPROG" ]; then

    echo "ERROR: Q-Chem executable not found:"
    echo "$QCPROG"

    exit 1

fi


if [ ! -d "$QCAUX" ]; then

    echo "ERROR: Q-Chem qcaux directory not found:"
    echo "$QCAUX"

    exit 1

fi

"""

    # --------------------------------------------------------
    # Calder
    # --------------------------------------------------------

    if qchem["mode"] == "direct":

        root = qchem["root"]

        return f"""
# ============================================================
# Q-CHEM
# ============================================================

export QCHEM_HOME="{root}"

export QC="$QCHEM_HOME"

export QCAUX="$QC/qcaux"

export QCPROG="$QC/exe/qcprog.exe"

export QCPROG_S="$QC/exe/qcprog.exe_s"

export PATH="$QC/bin:$QC/exe:$PATH"

export LM_LICENSE_FILE=27000@uol-lnx-lic01.leeds.ac.uk

export QCSCRATCH="{qchem_scratch}"

mkdir -p "$QCSCRATCH"

echo "=============================================="
echo "Q-CHEM"
echo "=============================================="

echo "Q-Chem root:"
echo "$QC"

echo "Q-Chem executable:"
echo "$QCPROG"

echo "Q-Chem scratch:"
echo "$QCSCRATCH"

echo "=============================================="


if [ ! -x "$QCPROG" ]; then

    echo "ERROR: Q-Chem executable not found:"
    echo "$QCPROG"

    exit 1

fi


if [ ! -d "$QCAUX" ]; then

    echo "ERROR: Q-Chem qcaux directory not found:"
    echo "$QCAUX"

    exit 1

fi

"""

    raise RuntimeError(
        "Unknown Q-Chem configuration."
    )


# ============================================================
# RUNTIME FILES
# ============================================================

def create_runtime_files(cfg, stage):

    stage.mkdir(
        parents=True,
        exist_ok=True
    )

    for directory in [
        "setup",
        "repetitions",
        "logs",
        "datasets",
        "model_work"
    ]:

        (
            stage / directory
        ).mkdir(
            exist_ok=True
        )

    runtime = {

        "model": None,

        "HPC": {

            "account":
                cfg["HPC"]["account"],

            "Runfolder":
                cfg["HPC"]["Runfolder"],

            "cores":
                cfg["HPC"]["cores"],

            "memory":
                cfg["HPC"]["memory"]

        },

        "Molecule_data":
            cfg["Molecule_data"],

        "Elec_structure":
            cfg["Elec_structure"],

        "Propagation":
            cfg["Propagation"]

    }

    setup_cfg = dict(runtime)

    setup_cfg["HPC"]["repeats"] = (
        cfg["HPC"]["repeats"]
    )

    setup_cfg["Trajectory_selection"] = {
        "enabled": 0
    }

    (
        stage / "validation.json"
    ).write_text(
        json.dumps(
            setup_cfg,
            indent=4
        )
    )

    (
        stage / "inputs.json"
    ).write_text(
        json.dumps(
            runtime,
            indent=4
        )
    )


# ============================================================
# INITIAL GEOMETRY
# ============================================================

def copy_geometry(cfg, stage):

    molecule = cfg[
        "Molecule_data"
    ]["Molecule"]

    source = (
        ROOT
        / "bomd"
        / "Initial_Geometry"
        / f"{molecule}.txt"
    )

    if not source.exists():

        raise SystemExit(
            "Initial geometry not found:\n"
            f"{source}"
        )

    shutil.copy2(
        source,
        stage
        / "setup"
        / "initial_guess.txt"
    )


# ============================================================
# SETUP JOB
# ============================================================

def submit_setup(cfg, stage):

    h = cfg["HPC"]

    setup_script = (
        stage
        / "setup_bootstrap.sh"
    )

    partition = (
        slurm_directives(cfg)
    )

    environment = (
        conda_environment(cfg)
    )

    qchem = qchem_environment(
        cfg,
        stage / "setup" / "tmp"
    )

    setup_script.write_text(
        f"""#!/bin/bash

#SBATCH --account={h["account"]}

{partition}

#SBATCH --job-name=BootstrapSetup

#SBATCH --time=02:00:00

#SBATCH --cpus-per-task={h["cores"]}

#SBATCH --mem={h["memory"]}G

#SBATCH --output={stage}/logs/setup_%j.out

#SBATCH --error={stage}/logs/setup_%j.err

set -euo pipefail


{environment}


{qchem}


echo "=============================================="
echo "BOOTSTRAP SETUP"
echo "=============================================="

echo "Hostname:"
hostname

echo "Working directory:"
pwd

echo "Python:"
which python

python --version

echo "NumPy:"
python -c "import numpy; print(numpy.__version__)"

echo "=============================================="


cd "{stage}/setup"


exec python "{ROOT}/bomd/code/setup.py"

"""
    )

    setup_script.chmod(
        0o755
    )

    job = subprocess.check_output(
        [
            "sbatch",
            "--parsable",
            str(setup_script)
        ],
        text=True
    ).strip().split(";")[0]

    return job


# ============================================================
# BOMD ARRAY
# ============================================================

def submit_bomd_array(
    cfg,
    stage,
    setup_job
):

    h = cfg["HPC"]

    repeats = h["repeats"]

    array_script = (
        stage
        / "bootstrap_array.sh"
    )

    partition = (
        slurm_directives(cfg)
    )

    environment = (
        conda_environment(cfg)
    )

    qchem = qchem_environment(
        cfg,
        f"{stage}/repetitions/"
        "rep-$SLURM_ARRAY_TASK_ID/tmp"
    )

    array_script.write_text(
        f"""#!/bin/bash

#SBATCH --account={h["account"]}

{partition}

#SBATCH --job-name=BootstrapBOMD

#SBATCH --time={h["bomd_time"]}

#SBATCH --cpus-per-task={h["cores"]}

#SBATCH --mem={h["memory"]}G

#SBATCH --array=1-{repeats}

#SBATCH --output={stage}/logs/bomd_%A_%a.out

#SBATCH --error={stage}/logs/bomd_%A_%a.err

set -euo pipefail


{environment}


{qchem}


echo "=============================================="
echo "BOOTSTRAP BOMD"
echo "=============================================="

echo "Array task:"
echo "$SLURM_ARRAY_TASK_ID"

echo "Hostname:"
hostname

echo "Working directory:"
pwd

echo "Python:"
which python

python --version

echo "NumPy:"
python -c "import numpy; print(numpy.__version__)"

echo "=============================================="


cd "{stage}/repetitions/rep-$SLURM_ARRAY_TASK_ID"


exec python "{ROOT}/bomd/code/main.py"

"""
    )

    array_script.chmod(
        0o755
    )

    job = subprocess.check_output(
        [
            "sbatch",
            "--parsable",

            f"--dependency=afterok:{setup_job}",

            str(array_script)

        ],
        text=True
    ).strip().split(";")[0]

    return job


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True
    )

    args = parser.parse_args()

    cfg = load_json(
        args.config
    )

    machine, machine_cfg = (
        get_machine_config(cfg)
    )

    stage = scratch_root(cfg)

    print(
        "=============================================="
    )

    print(
        "BOOTSTRAP WORKFLOW"
    )

    print(
        "=============================================="
    )

    print(
        f"Machine       : {machine}"
    )

    print(
        f"Run directory : {stage}"
    )

    print(
        f"Molecule      : "
        f"{cfg['Molecule_data']['Molecule']}"
    )

    print(
        f"Temperature   : "
        f"{cfg['Molecule_data']['Temp']} K"
    )

    print(
        f"Trajectories  : "
        f"{cfg['HPC']['repeats']}"
    )

    print(
        f"BOMD partition: "
        f"{machine_cfg['bomd']['partition']}"
    )

    if machine_cfg["bomd"].get(
        "qos"
    ):

        print(
            f"BOMD QOS      : "
            f"{machine_cfg['bomd']['qos']}"
        )

    qchem_cfg = (
        get_qchem_config(cfg)
    )

    if qchem_cfg["mode"] == "direct":

        print(
            f"Q-Chem       : "
            f"{qchem_cfg['root']}"
        )

    else:

        print(
            f"Q-Chem module: "
            f"{qchem_cfg['module']}"
        )

    print(
        f"BOMD env      : "
        f"{get_bomd_environment(cfg)}"
    )

    print(
        f"Miniforge     : "
        f"{get_miniforge_module(cfg)}"
    )

    base_module = (
        get_machine_module(cfg)
    )

    if base_module:

        print(
            f"Base module   : "
            f"{base_module}"
        )

    print(
        "=============================================="
    )

    create_runtime_files(
        cfg,
        stage
    )

    copy_geometry(
        cfg,
        stage
    )

    setup_job = submit_setup(
        cfg,
        stage
    )

    print(
        f"Bootstrap setup job: "
        f"{setup_job}"
    )

    bomd_job = submit_bomd_array(
        cfg,
        stage,
        setup_job
    )

    print(
        "BOMD trajectories submitted."
    )

    # --------------------------------------------------------
    # Controller
    # --------------------------------------------------------

    controller_script = (
        ROOT
        / "00_bootstrap"
        / "bootstrap_controller.py"
    )

    controller_job = subprocess.check_output(
        [
            "sbatch",
            "--parsable",

            "--account",
            cfg["HPC"]["account"],

            "--dependency",
            f"afterany:{bomd_job}",

            "--cpus-per-task=1",

            "--mem=1G",

            "--time=00:15:00",

            "--job-name=BootstrapCheck",

            f"--output={stage}/logs/controller_%j.out",

            f"--error={stage}/logs/controller_%j.err",

            str(controller_script),

            "--stage",
            "0",

            "--run-root",
            str(stage),

            "--config",
            str(
                Path(
                    args.config
                ).resolve()
            ),

            "--job-id",
            str(bomd_job),

            "--repo-root",
            str(ROOT)

        ],

        text=True
    ).strip()

    print(
        f"Automatic bootstrap controller: "
        f"{controller_job}"
    )

    print("")

    print(
        "The controller will:"
    )

    print(
        "  1. Check all trajectories."
    )

    print(
        "  2. Restart ONLY incomplete trajectories "
        "whose Slurm state is TIMEOUT."
    )

    print(
        "  3. Check again after every restart."
    )

    print(
        "  4. Launch MACE training on GPU only "
        "when ALL trajectories are complete."
    )


if __name__ == "__main__":

    main()
