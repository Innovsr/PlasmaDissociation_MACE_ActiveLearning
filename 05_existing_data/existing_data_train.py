#!/usr/bin/env python3

"""Build datasets from manually selected existing BOMD trajectories
and train MACE.

The source trajectories are never modified.

Selected trajectories are converted using the same BOMD output
conventions as the repository's bomd_to_extxyz.py.

Train/validation/test splitting is performed at trajectory level.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import write


BOHR_TO_ANG = 0.529177210903

HARTREE_TO_EV = 27.211386245988

HARTREE_PER_BOHR_TO_EV_PER_ANG = (
    51.4220674763
)

ROOT = Path(
    __file__
).resolve().parents[1]


def parse_xyz(path):

    blocks = {}

    lines = path.read_text(
        errors="replace"
    ).splitlines()

    i = 0

    while i < len(lines):

        if lines[i].startswith("Timestep:"):

            timestep = int(
                float(
                    lines[i].split()[1]
                )
            )

            i += 1

            atoms = []

            while (
                i < len(lines)
                and not lines[i].startswith("-" * 10)
            ):

                parts = lines[i].split()

                if (
                    len(parts) >= 5
                    and parts[0].isdigit()
                ):

                    atoms.append(
                        (
                            parts[1],
                            [
                                float(parts[2]),
                                float(parts[3]),
                                float(parts[4])
                            ]
                        )
                    )

                i += 1

            blocks[timestep] = atoms

        i += 1

    return blocks


def parse_forces(path):

    blocks = {}

    lines = path.read_text(
        errors="replace"
    ).splitlines()

    i = 0

    while i < len(lines):

        if lines[i].startswith("Timestep:"):

            timestep = int(
                float(
                    lines[i].split()[1]
                )
            )

            i += 1

            energy = None
            forces = {}

            while (
                i < len(lines)
                and not lines[i].startswith("-" * 10)
            ):

                line = lines[i].strip()

                if line.startswith(
                    "SCF Energy:"
                ):

                    value = (
                        line
                        .split(":", 1)[1]
                        .strip()
                        .strip("[]")
                    )

                    energy = float(
                        value.split(",")[0]
                    )

                elif line.startswith(
                    "Atom "
                ):

                    match = re.search(
                        r"Atom\s+(\d+)",
                        line
                    )

                    if match:

                        atom = int(
                            match.group(1)
                        )

                        i += 1

                        while (
                            i < len(lines)
                            and not lines[i].startswith(
                                "-" * 10
                            )
                            and not lines[i].startswith(
                                "Atom "
                            )
                        ):

                            state = (
                                lines[i].strip()
                            )

                            if state.startswith(
                                "State 1:"
                            ):

                                values = (
                                    state
                                    .split(
                                        ":",
                                        1
                                    )[1]
                                    .split()
                                )

                                forces[atom] = [
                                    float(values[0]),
                                    float(values[1]),
                                    float(values[2])
                                ]

                            i += 1

                        continue

                i += 1

            blocks[timestep] = (
                energy,
                forces
            )

        i += 1

    return blocks


def convert_rep(
    repdir,
    stride
):

    xyz_path = (
        repdir
        / "output"
        / "xyz.all"
    )

    force_path = (
        repdir
        / "output"
        / "forces.all"
    )

    if (
        not xyz_path.exists()
        or not force_path.exists()
    ):

        return []

    xyz = parse_xyz(
        xyz_path
    )

    forces = parse_forces(
        force_path
    )

    common = sorted(
        set(xyz)
        & set(forces)
    )

    frames = []

    for index, timestep in enumerate(
        common
    ):

        if index % stride != 0:
            continue

        energy, force_dict = (
            forces[timestep]
        )

        atom_data = xyz[timestep]

        if energy is None:
            continue

        if len(force_dict) != len(
            atom_data
        ):
            continue

        symbols = [
            item[0]
            for item in atom_data
        ]

        positions = (
            np.asarray(
                [
                    item[1]
                    for item in atom_data
                ],
                dtype=float
            )
            * BOHR_TO_ANG
        )

        forces_array = (
            np.asarray(
                [
                    force_dict.get(
                        atom_index + 1,
                        [
                            np.nan,
                            np.nan,
                            np.nan
                        ]
                    )
                    for atom_index in range(
                        len(symbols)
                    )
                ],
                dtype=float
            )
            * HARTREE_PER_BOHR_TO_EV_PER_ANG
        )

        if not np.isfinite(
            forces_array
        ).all():

            continue

        atoms = Atoms(
            symbols=symbols,
            positions=positions
        )

        atoms.info[
            "REF_energy"
        ] = (
            energy
            * HARTREE_TO_EV
        )

        atoms.arrays[
            "REF_forces"
        ] = forces_array

        atoms.info[
            "rep"
        ] = repdir.name

        atoms.info[
            "timestep"
        ] = timestep

        frames.append(
            atoms
        )

    return frames


def split_trajectories(
    repetitions,
    cfg
):

    import random

    repetitions = list(
        repetitions
    )

    random.Random(
        cfg["dataset_split"]["seed"]
    ).shuffle(
        repetitions
    )

    n = len(repetitions)

    percentages = (
        cfg["dataset_split"]
    )

    n_train = round(
        n
        * percentages[
            "training_percent"
        ]
        / 100
    )

    n_valid = round(
        n
        * percentages[
            "validation_percent"
        ]
        / 100
    )

    train = repetitions[
        :n_train
    ]

    validation = repetitions[
        n_train:
        n_train + n_valid
    ]

    test = repetitions[
        n_train + n_valid:
    ]

    return (
        train,
        validation,
        test
    )


def archive(
    source,
    destination
):

    with zipfile.ZipFile(
        destination,
        "w",
        zipfile.ZIP_DEFLATED
    ) as archive_file:

        archive_file.write(
            source,
            Path(source).name
        )


def next_model_dir(
    models_dir,
    prefix
):

    models_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    numbers = []

    for directory in models_dir.glob(
        prefix + "_*"
    ):

        try:

            number = int(
                directory.name.rsplit(
                    "_",
                    1
                )[1]
            )

            numbers.append(
                number
            )

        except ValueError:

            pass

    next_number = (
        max(numbers) + 1
        if numbers
        else 1
    )

    return (
        models_dir
        / f"{prefix}_{next_number:03d}"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True
    )

    parser.add_argument(
        "--prepare-only",
        action="store_true"
    )

    parser.add_argument(
        "--restart",
        action="store_true"
    )

    args = parser.parse_args()

    cfg = json.loads(
        Path(
            args.config
        ).read_text()
    )

    source = Path(
        os.path.expandvars(
            os.path.expanduser(
                cfg["source"]["run_root"]
            )
        )
    )

    output = Path(
        os.path.expandvars(
            os.path.expanduser(
                cfg["source"]["output_root"]
            )
        )
    )

    selected = [
        int(x)
        for x in
        cfg["selected_trajectories"]
    ]

    if not selected:

        raise SystemExit(
            "selected_trajectories is empty"
        )

    stride = int(
        cfg["frame_selection"][
            "stride"
        ]
    )

    if stride < 1:

        raise SystemExit(
            "frame_selection.stride must be >= 1"
        )

    repetitions_dir = (
        source / "repetitions"
    )

    repetitions = {
        int(directory.name.split("-")[1]):
            directory
        for directory in
        repetitions_dir.glob("rep-*")
    }

    missing = [
        number
        for number in selected
        if number not in repetitions
    ]

    if missing:

        raise SystemExit(
            "Selected trajectories not found: "
            f"{missing}"
        )

    selected = sorted(
        set(selected)
    )

    (
        train_reps,
        valid_reps,
        test_reps
    ) = split_trajectories(
        selected,
        cfg
    )

    datasets = (
        output / "datasets"
    )

    datasets.mkdir(
        parents=True,
        exist_ok=True
    )

    frames_by_rep = {}

    for number in selected:

        frames = convert_rep(
            repetitions[number],
            stride
        )

        frames_by_rep[
            number
        ] = frames

        print(
            f"rep-{number}: "
            f"{len(frames)} selected frames"
        )

        if not frames:

            raise SystemExit(
                f"No usable frames for rep-{number}"
            )

    def collect(
        rep_numbers
    ):

        result = []

        for number in rep_numbers:

            result.extend(
                frames_by_rep[number]
            )

        return result

    train = collect(
        train_reps
    )

    validation = collect(
        valid_reps
    )

    test = collect(
        test_reps
    )

    write(
        datasets / "train.extxyz",
        train,
        format="extxyz"
    )

    write(
        datasets / "valid.extxyz",
        validation,
        format="extxyz"
    )

    write(
        datasets / "test.extxyz",
        test,
        format="extxyz"
    )

    (
        datasets
        / "selected_trajectories.txt"
    ).write_text(
        "\n".join(
            f"rep-{number}"
            for number in selected
        )
        + "\n"
    )

    (
        datasets
        / "dataset_split.txt"
    ).write_text(
        json.dumps(
            {
                "train": train_reps,
                "validation": valid_reps,
                "test": test_reps
            },
            indent=2
        )
        + "\n"
    )

    work = (
        output / "model_work"
    )

    work.mkdir(
        parents=True,
        exist_ok=True
    )

    print("")
    print(
        "Training trajectories:",
        train_reps
    )

    print(
        "Validation trajectories:",
        valid_reps
    )

    print(
        "Test trajectories:",
        test_reps
    )

    print(
        f"Frames: "
        f"train={len(train)}, "
        f"valid={len(validation)}, "
        f"test={len(test)}"
    )

    if args.prepare_only:

        print("")
        print(
            "PREPARE-ONLY MODE"
        )

        print(
            "MACE training was not started."
        )

        return

    mace = cfg["mace"]

    command = [

        mace["command"],

        f"--name={cfg['model']['name']}",

        f"--work_dir={work}",

        f"--train_file="
        f"{datasets / 'train.extxyz'}",

        f"--valid_file="
        f"{datasets / 'valid.extxyz'}",

        f"--test_file="
        f"{datasets / 'test.extxyz'}",

        f"--energy_key="
        f"{mace['energy_key']}",

        f"--forces_key="
        f"{mace['forces_key']}",

        "--model=MACE",

        "--loss=weighted",

        "--E0s=average",

        f"--r_max={mace['r_max']}",

        f"--radial_type={mace['radial_type']}",

        f"--num_radial_basis="
        f"{mace['num_radial_basis']}",

        f"--num_cutoff_basis="
        f"{mace['num_cutoff_basis']}",

        f"--max_ell={mace['max_ell']}",

        f"--correlation={mace['correlation']}",

        f"--num_interactions="
        f"{mace['num_interactions']}",

        f"--hidden_irreps="
        f"{mace['hidden_irreps']}",

        f"--batch_size="
        f"{mace['batch_size']}",

        f"--valid_batch_size="
        f"{mace['valid_batch_size']}",

        f"--energy_weight="
        f"{mace['energy_weight']}",

        f"--forces_weight="
        f"{mace['forces_weight']}",

        f"--lr={mace['lr']}",

        f"--max_num_epochs="
        f"{mace['max_num_epochs']}",

        f"--patience={mace['patience']}",

        f"--eval_interval="
        f"{mace['eval_interval']}",

        f"--device={mace['device']}",

        f"--default_dtype="
        f"{mace['default_dtype']}",

        f"--seed={mace['seed']}"
    ]

    checkpoints = (
        work / "checkpoints"
    )

    checkpoint_files = (
        list(
            checkpoints.glob("*.pt")
        )
        if checkpoints.exists()
        else []
    )

    if checkpoint_files:

        print(
            "Existing checkpoint found."
        )

        print(
            "Restarting from latest checkpoint."
        )

        command.append(
            "--restart_latest"
        )

    else:

        print(
            "No existing checkpoint found."
        )

        print(
            "Starting MACE from scratch."
        )

    subprocess.run(
        command,
        check=True
    )

    candidates = list(
        work.rglob("*.model")
    )

    if not candidates:

        raise SystemExit(
            "MACE finished but no .model "
            "file was found."
        )

    model = max(
        candidates,
        key=lambda x:
            x.stat().st_mtime
    )

    prefix = cfg[
        "model"
    ]["name"]

    destination = next_model_dir(
        ROOT / "models",
        prefix
    )

    destination.mkdir(
        parents=False
    )

    shutil.copy2(
        model,
        destination / "model.model"
    )

    for filename in (
        "train.extxyz",
        "valid.extxyz",
        "test.extxyz"
    ):

        archive(
            datasets / filename,
            destination
            / filename.replace(
                ".extxyz",
                "_data.zip"
            )
        )

    if checkpoints.exists():

        shutil.copytree(
            checkpoints,
            destination / "checkpoints"
        )

    shutil.copy2(
        args.config,
        destination
        / "existing_data_training_config.json"
    )

    metadata = {

        "model_id":
            destination.name,

        "training_mode":
            (
                "restart"
                if args.restart
                else "from_scratch"
            ),

        "selected_trajectories":
            selected,

        "dataset_split": {

            "train":
                train_reps,

            "validation":
                valid_reps,

            "test":
                test_reps
        },

        "frame_stride":
            stride,

        "mace":
            mace,

        "status":
            "existing_data_candidate"
    }

    (
        destination
        / "metadata.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=4
        )
    )

    print("")
    print(
        "MODEL CREATED:"
    )

    print(
        destination
    )


if __name__ == "__main__":

    main()
