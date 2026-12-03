#!/usr/bin/env python3

import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

MACHINES_FILE = ROOT / "configs" / "machines.json"


def load_machines():
    with open(MACHINES_FILE) as f:
        return json.load(f)


def get_machine(cfg):
    machine = cfg["HPC"].get(
        "machine",
        "aire"
    ).lower()

    machines = load_machines()

    if machine not in machines:
        raise ValueError(
            f"Unknown machine '{machine}'. "
            f"Available machines: {', '.join(machines)}"
        )

    return machine, machines[machine]


def get_scratch_root(cfg):
    machine, settings = get_machine(cfg)

    root = settings["scratch_root"]

    root = root.replace(
        "$USER",
        os.environ.get(
            "USER",
            os.environ.get(
                "LOGNAME",
                "unknown"
            )
        )
    )

    return Path(root)


def get_run_stage(cfg, stage):
    return (
        get_scratch_root(cfg)
        / cfg["HPC"]["Runfolder"]
        / stage
    )


def get_bomd_environment(cfg):
    """
    Return the machine-specific BOMD conda environment.
    """

    machine, settings = get_machine(cfg)

    env = settings.get(
        "environments",
        {}
    ).get("bomd")

    if not env:
        raise ValueError(
            f"No BOMD environment configured "
            f"for machine '{machine}'."
        )

    return env


def get_mace_environment(cfg):
    """
    Return the machine-specific MACE conda environment.
    """

    machine, settings = get_machine(cfg)

    env = settings.get(
        "environments",
        {}
    ).get("mace")

    if not env:
        raise ValueError(
            f"No MACE environment configured "
            f"for machine '{machine}'."
        )

    return env


def get_miniforge_module(cfg):
    """
    Return the machine-specific Miniforge module.
    """

    machine, settings = get_machine(cfg)

    module = settings.get(
        "modules",
        {}
    ).get("miniforge")

    if not module:
        raise ValueError(
            f"No Miniforge module configured "
            f"for machine '{machine}'."
        )

    return module


def get_machine_module(cfg):
    """
    Return an optional machine-specific base module.

    Calder requires calder/cpu before Miniforge.
    Aire does not require a base module.
    """

    machine, settings = get_machine(cfg)

    return settings.get(
        "modules",
        {}
    ).get("calder")


def get_bomd_partition(cfg):
    """
    Return the machine-specific BOMD CPU partition.
    """

    machine, settings = get_machine(cfg)

    partition = settings.get(
        "bomd",
        {}
    ).get("partition")

    if not partition:
        raise ValueError(
            f"No BOMD partition configured "
            f"for machine '{machine}'."
        )

    return partition


def get_bomd_qos(cfg):
    """
    Return the machine-specific BOMD QOS.

    Returns None when no QOS is configured.
    """

    machine, settings = get_machine(cfg)

    return settings.get(
        "bomd",
        {}
    ).get("qos")


def get_gpu_settings(cfg):
    """
    Return machine-specific GPU settings.
    """

    machine, settings = get_machine(cfg)

    return settings.get(
        "gpu",
        {}
    )


def get_module(cfg, name):
    """
    Generic machine-specific module lookup.
    """

    machine, settings = get_machine(cfg)

    module = settings.get(
        "modules",
        {}
    ).get(name)

    if not module:
        raise ValueError(
            f"No module '{name}' configured "
            f"for machine '{machine}'."
        )

    return module
