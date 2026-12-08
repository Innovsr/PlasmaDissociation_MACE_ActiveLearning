#!/usr/bin/env python3

"""
Create a standalone MACE validation dataset from selected existing
BOMD trajectories.

The source trajectories are never modified.

Frame-selection modes:

    every
        Use every usable frame.

    stride
        Use every Nth usable frame.

    random_count
        Randomly select a fixed number of frames from each trajectory.

    random_fraction
        Randomly select a fraction of frames from each trajectory.

Random seed is used ONLY for random selection modes.

Raw BOMD units:

    coordinates : Bohr
    energy      : Hartree
    forces      : Hartree/Bohr

MACE units:

    coordinates : Angstrom
    energy      : eV
    forces      : eV/Angstrom
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import write


# ============================================================
# UNIT CONVERSIONS
# ============================================================

BOHR_TO_ANG = 0.529177210903

HARTREE_TO_EV = 27.211386245988

HARTREE_PER_BOHR_TO_EV_PER_ANG = 51.4220674763


# ============================================================
# PARSE xyz.all
# ============================================================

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


# ============================================================
# PARSE forces.all
# ============================================================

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

                # ------------------------------------------------
                # SCF ENERGY
                # ------------------------------------------------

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

                # ------------------------------------------------
                # ATOM
                # ------------------------------------------------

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


# ============================================================
# READ ONE TRAJECTORY
# ============================================================

def read_trajectory(repdir):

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

    if not xyz_path.exists():

        raise FileNotFoundError(
            f"xyz.all not found:\n{xyz_path}"
        )

    if not force_path.exists():

        raise FileNotFoundError(
            f"forces.all not found:\n{force_path}"
        )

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

    for timestep in common:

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

        # ----------------------------------------------------
        # Bohr -> Angstrom
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # Hartree/Bohr -> eV/Angstrom
        # ----------------------------------------------------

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
            positions
        ).all():

            continue

        if not np.isfinite(
            forces_array
        ).all():

            continue

        atoms = Atoms(
            symbols=symbols,
            positions=positions
        )

        # ----------------------------------------------------
        # Hartree -> eV
        # ----------------------------------------------------

        atoms.info[
            "REF_energy"
        ] = (
            energy
            * HARTREE_TO_EV
        )

        atoms.arrays[
            "REF_forces"
        ] = forces_array

        # ----------------------------------------------------
        # Metadata
        # ----------------------------------------------------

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


# ============================================================
# FRAME SELECTION
# ============================================================

def select_frames(
    frames,
    selection_cfg,
    rng=None
):

    mode = selection_cfg.get(
        "mode"
    )

    if mode is None:

        raise ValueError(
            "frame_selection.mode must be "
            "specified"
        )

    # ========================================================
    # EVERY FRAME
    # ========================================================

    if mode == "every":

        return list(frames)

    # ========================================================
    # EVERY NTH FRAME
    # ========================================================

    if mode == "stride":

        stride = int(
            selection_cfg.get(
                "stride",
                1
            )
        )

        if stride < 1:

            raise ValueError(
                "frame_selection.stride "
                "must be >= 1"
            )

        # Completely deterministic.
        # No random generator and no seed.

        return frames[::stride]

    # ========================================================
    # RANDOM NUMBER OF FRAMES
    # ========================================================

    if mode == "random_count":

        if rng is None:

            raise RuntimeError(
                "Random generator was not "
                "provided for random selection."
            )

        count = int(
            selection_cfg.get(
                "count",
                0
            )
        )

        if count < 1:

            raise ValueError(
                "random_count requires "
                "count >= 1"
            )

        if count >= len(frames):

            return list(frames)

        indices = rng.sample(
            range(len(frames)),
            count
        )

        indices.sort()

        return [
            frames[i]
            for i in indices
        ]

    # ========================================================
    # RANDOM FRACTION
    # ========================================================

    if mode == "random_fraction":

        if rng is None:

            raise RuntimeError(
                "Random generator was not "
                "provided for random selection."
            )

        fraction = float(
            selection_cfg.get(
                "fraction",
                0
            )
        )

        if not (
            0.0 < fraction <= 1.0
        ):

            raise ValueError(
                "random_fraction requires "
                "0 < fraction <= 1"
            )

        count = max(
            1,
            round(
                len(frames)
                * fraction
            )
        )

        if count >= len(frames):

            return list(frames)

        indices = rng.sample(
            range(len(frames)),
            count
        )

        indices.sort()

        return [
            frames[i]
            for i in indices
        ]

    raise ValueError(
        "Unknown frame selection mode: "
        f"{mode}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Create a standalone MACE "
            "validation dataset from "
            "selected existing BOMD "
            "trajectories."
        )
    )

    parser.add_argument(
        "--config",
        required=True
    )

    args = parser.parse_args()

    # ========================================================
    # CONFIG
    # ========================================================

    config_path = Path(
        args.config
    ).resolve()

    cfg = json.loads(
        config_path.read_text(
            encoding="utf-8"
        )
    )

    # ========================================================
    # SOURCE
    # ========================================================

    source = Path(
        os.path.expandvars(
            os.path.expanduser(
                cfg["source"]["run_root"]
            )
        )
    )

    repetitions_dir = (
        source / "repetitions"
    )

    if not repetitions_dir.exists():

        raise FileNotFoundError(
            "Repetitions directory does not exist:\n"
            f"{repetitions_dir}"
        )

    if not repetitions_dir.is_dir():

        raise NotADirectoryError(
            "Configured repetitions path "
            "is not a directory:\n"
            f"{repetitions_dir}"
        )

    # ========================================================
    # OUTPUT
    # ========================================================

    output = Path(
        os.path.expandvars(
            os.path.expanduser(
                cfg["output"]["output_root"]
            )
        )
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    # ========================================================
    # SELECTED TRAJECTORIES
    # ========================================================

    selected = [
        int(x)
        for x in cfg[
            "selected_trajectories"
        ]
    ]

    if not selected:

        raise ValueError(
            "selected_trajectories is empty"
        )

    selected = sorted(
        set(selected)
    )

    # ========================================================
    # FRAME SELECTION
    # ========================================================

    selection_cfg = cfg[
        "frame_selection"
    ]

    mode = selection_cfg.get(
        "mode"
    )

    if mode not in (
        "every",
        "stride",
        "random_count",
        "random_fraction"
    ):

        raise ValueError(
            "Invalid frame selection mode: "
            f"{mode}\n\n"
            "Allowed modes:\n"
            "  every\n"
            "  stride\n"
            "  random_count\n"
            "  random_fraction"
        )

    # --------------------------------------------------------
    # Random generator is created ONLY for random modes.
    # --------------------------------------------------------

    rng = None
    seed = None

    if mode in (
        "random_count",
        "random_fraction"
    ):

        if "seed" not in selection_cfg:

            raise ValueError(
                "A 'seed' must be provided "
                "for random frame selection."
            )

        seed = int(
            selection_cfg["seed"]
        )

        rng = random.Random(
            seed
        )

    # ========================================================
    # FIND REP DIRECTORIES
    # ========================================================

    repetitions = {}

    for repdir in repetitions_dir.glob(
        "rep-*"
    ):

        try:

            number = int(
                repdir.name.split("-")[1]
            )

        except (
            ValueError,
            IndexError
        ):

            continue

        repetitions[number] = repdir

    # ========================================================
    # CHECK MISSING TRAJECTORIES
    # ========================================================

    missing = [
        number
        for number in selected
        if number not in repetitions
    ]

    if missing:

        raise FileNotFoundError(
            "Selected trajectories were not found:\n"
            + ", ".join(
                f"rep-{x}"
                for x in missing
            )
        )

    # ========================================================
    # COLLECT SELECTED FRAMES
    # ========================================================

    validation_frames = []

    summary = []

    for number in selected:

        repdir = repetitions[
            number
        ]

        print("")
        print(
            "=" * 60
        )

        print(
            f"Reading rep-{number}"
        )

        print(
            "=" * 60
        )

        frames = read_trajectory(
            repdir
        )

        print(
            "Usable frames:",
            len(frames)
        )

        selected_frames = select_frames(
            frames,
            selection_cfg,
            rng
        )

        print(
            "Selected frames:",
            len(selected_frames)
        )

        validation_frames.extend(
            selected_frames
        )

        summary.append(
            {
                "trajectory":
                    f"rep-{number}",

                "usable_frames":
                    len(frames),

                "selected_frames":
                    len(selected_frames),

                "timesteps":
                    [
                        int(
                            frame.info[
                                "timestep"
                            ]
                        )
                        for frame
                        in selected_frames
                    ]
            }
        )

    # ========================================================
    # WRITE VALIDATION DATASET
    # ========================================================

    validation_file = (
        output
        / "validation.extxyz"
    )

    write(
        validation_file,
        validation_frames,
        format="extxyz"
    )

    # ========================================================
    # JSON SUMMARY
    # ========================================================

    summary_data = {

        "source":
            str(repetitions_dir),

        "selected_trajectories":
            [
                f"rep-{x}"
                for x in selected
            ],

        "frame_selection":
            selection_cfg,

        "random_seed":
            seed,

        "total_validation_frames":
            len(validation_frames),

        "trajectories":
            summary
    }

    summary_file = (
        output
        / "validation_selection.json"
    )

    summary_file.write_text(
        json.dumps(
            summary_data,
            indent=4
        ),
        encoding="utf-8"
    )

    # ========================================================
    # HUMAN-READABLE REPORT
    # ========================================================

    report_file = (
        output
        / "validation_selection.txt"
    )

    with report_file.open(
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "EXISTING BOMD VALIDATION DATASET\n"
        )

        f.write(
            "=" * 72
            + "\n\n"
        )

        f.write(
            f"Source: {repetitions_dir}\n"
        )

        f.write(
            f"Output: {validation_file}\n\n"
        )

        f.write(
            "Selected trajectories:\n"
        )

        for number in selected:

            f.write(
                f"  rep-{number}\n"
            )

        f.write("\n")

        f.write(
            "Frame selection:\n"
        )

        f.write(
            json.dumps(
                selection_cfg,
                indent=4
            )
        )

        f.write("\n\n")

        if seed is not None:

            f.write(
                f"Random seed: {seed}\n\n"
            )

        else:

            f.write(
                "Random seed: not applicable "
                "(deterministic selection)\n\n"
            )

        f.write(
            f"Total validation frames: "
            f"{len(validation_frames)}\n\n"
        )

        for item in summary:

            f.write(
                f"{item['trajectory']}: "
                f"{item['selected_frames']} "
                f"frames selected from "
                f"{item['usable_frames']} usable frames\n"
            )

            f.write(
                "  Timesteps: "
                + ", ".join(
                    map(
                        str,
                        item["timesteps"]
                    )
                )
                + "\n\n"
            )

    # ========================================================
    # CONSOLE SUMMARY
    # ========================================================

    print("")
    print(
        "=" * 72
    )

    print(
        "VALIDATION DATASET CREATED"
    )

    print(
        "=" * 72
    )

    print(
        "Source:",
        repetitions_dir
    )

    print(
        "Validation file:",
        validation_file
    )

    print(
        "Total frames:",
        len(validation_frames)
    )

    print(
        "Selection mode:",
        mode
    )

    if seed is not None:

        print(
            "Random seed:",
            seed
        )

    print(
        "Summary:",
        summary_file
    )

    print(
        "Report:",
        report_file
    )


if __name__ == "__main__":

    main()
