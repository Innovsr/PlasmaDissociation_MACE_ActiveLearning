#!/usr/bin/env python3

"""
Analyse existing BOMD trajectories and report bond-breaking events.

This program is read-only with respect to the source trajectory directory.

It analyses every rep-* directory, including incomplete trajectories,
and writes both a human-readable report and JSON summary.

The analysis records:

1. Complete/incomplete trajectory status.
2. Bond-breaking events for the configured bond types.
3. Every bond-breaking event, including repeated break/reform/break events.
4. Bond-breaking summary by bond type.
5. Bond-breaking summary by specific atom pair.
6. Bond-breaking presence matrix:
       rows    = bonds
       columns = trajectories
       values  = ✓ / -
7. Bond-breaking timestep matrix:
       rows    = bonds
       columns = trajectories
       values  = all detected breaking timesteps.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.data import covalent_radii


BOHR_TO_ANG = 0.529177210903


# ============================================================
# XYZ PARSER
# ============================================================

def parse_xyz(path: Path):

    blocks = {}

    lines = path.read_text(
        errors="replace"
    ).splitlines()

    i = 0

    while i < len(lines):

        if lines[i].startswith("Timestep:"):

            ts = int(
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

                p = lines[i].split()

                if (
                    len(p) >= 5
                    and p[0].isdigit()
                ):

                    atoms.append(
                        (
                            p[1],
                            [
                                float(p[2]),
                                float(p[3]),
                                float(p[4])
                            ]
                        )
                    )

                i += 1

            blocks[ts] = atoms

        i += 1

    return blocks


# ============================================================
# FORCE PARSER
# ============================================================

def parse_forces(path: Path):

    blocks = {}

    lines = path.read_text(
        errors="replace"
    ).splitlines()

    i = 0

    while i < len(lines):

        if lines[i].startswith("Timestep:"):

            ts = int(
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

                if line.startswith("SCF Energy:"):

                    val = (
                        line
                        .split(":", 1)[1]
                        .strip()
                        .strip("[]")
                    )

                    energy = float(
                        val.split(",")[0]
                    )

                elif line.startswith("Atom "):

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
                            and not lines[i].startswith("-" * 10)
                            and not lines[i].startswith("Atom ")
                        ):

                            st = lines[i].strip()

                            if st.startswith("State 1:"):

                                v = (
                                    st
                                    .split(":", 1)[1]
                                    .split()
                                )

                                forces[atom] = [
                                    float(v[0]),
                                    float(v[1]),
                                    float(v[2])
                                ]

                            i += 1

                        continue

                i += 1

            blocks[ts] = (
                energy,
                forces
            )

        i += 1

    return blocks


# ============================================================
# ASE ATOMS
# ============================================================

def atoms_from_xyz(atom_data):

    symbols = [
        x[0]
        for x in atom_data
    ]

    positions = (
        np.asarray(
            [
                x[1]
                for x in atom_data
            ],
            dtype=float
        )
        * BOHR_TO_ANG
    )

    return Atoms(
        symbols=symbols,
        positions=positions
    )


# ============================================================
# BOND TYPE
# ============================================================

def bond_type(a: str, b: str) -> str:

    return "-".join(
        sorted(
            (a, b)
        )
    )


# ============================================================
# INITIAL BONDS
# ============================================================

def initial_bonds(
    atoms: Atoms,
    multiplier: float,
    allowed_types: set[str]
):

    bonds = []

    for i in range(len(atoms)):

        for j in range(
            i + 1,
            len(atoms)
        ):

            bt = bond_type(
                atoms[i].symbol,
                atoms[j].symbol
            )

            if bt not in allowed_types:
                continue

            cutoff = (
                multiplier
                * (
                    covalent_radii[
                        atoms[i].number
                    ]
                    +
                    covalent_radii[
                        atoms[j].number
                    ]
                )
            )

            distance = atoms.get_distance(
                i,
                j,
                mic=False
            )

            if distance <= cutoff:

                bonds.append(
                    {
                        "i": i + 1,
                        "j": j + 1,
                        "type": bt,
                        "symbol_i": atoms[i].symbol,
                        "symbol_j": atoms[j].symbol,
                        "initial_distance_angstrom":
                            float(distance)
                    }
                )

    return bonds


# ============================================================
# BOND LABEL
# ============================================================

def make_bond_label(
    bond: dict
) -> str:

    return (
        f"{bond['i']}{bond['symbol_i']}-"
        f"{bond['j']}{bond['symbol_j']}"
    )


# ============================================================
# TRAJECTORY ANALYSIS
# ============================================================

def analyse_rep(
    repdir: Path,
    target_timestep: float,
    cfg: dict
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

    result = {

        "trajectory": repdir.name,

        "rep": int(
            repdir.name.split("-")[1]
        ),

        "files_present":
            xyz_path.exists()
            and force_path.exists(),

        "usable_frames": 0,

        "first_timestep": None,

        "last_timestep": None,

        "complete_to_target": False,

        "bond_breaks": [],

        "errors": []
    }

    # --------------------------------------------------------
    # Check files
    # --------------------------------------------------------

    if (
        not xyz_path.exists()
        or not force_path.exists()
    ):

        result["errors"].append(
            "Missing xyz.all or forces.all"
        )

        return result

    # --------------------------------------------------------
    # Read files
    # --------------------------------------------------------

    xyz = parse_xyz(
        xyz_path
    )

    forces = parse_forces(
        force_path
    )

    # --------------------------------------------------------
    # Find common usable timesteps
    # --------------------------------------------------------

    common = sorted(
        set(xyz)
        & set(forces)
    )

    usable = []

    for timestep in common:

        energy, force_dict = (
            forces[timestep]
        )

        if energy is None:
            continue

        if len(force_dict) != len(
            xyz[timestep]
        ):
            continue

        usable.append(
            timestep
        )

    result["usable_frames"] = len(
        usable
    )

    # --------------------------------------------------------
    # Trajectory completeness
    # --------------------------------------------------------

    if usable:

        result["first_timestep"] = (
            usable[0]
        )

        result["last_timestep"] = (
            usable[-1]
        )

        result["complete_to_target"] = (
            usable[-1] >= target_timestep
        )

    if not usable:

        result["errors"].append(
            "No complete configuration blocks "
            "with energy and forces"
        )

        return result

    # --------------------------------------------------------
    # Bond analysis configuration
    # --------------------------------------------------------

    allowed = set(
        cfg["bond_analysis"][
            "bond_types"
        ]
    )

    multiplier = float(
        cfg["bond_analysis"][
            "initial_bond_radius_multiplier"
        ]
    )

    thresholds = {
        key: float(value)
        for key, value in
        cfg["bond_analysis"][
            "break_distance_angstrom"
        ].items()
    }

    # --------------------------------------------------------
    # Determine initial bonds
    # --------------------------------------------------------

    initial = atoms_from_xyz(
        xyz[usable[0]]
    )

    bonds = initial_bonds(
        initial,
        multiplier,
        allowed
    )

    # --------------------------------------------------------
    # Track bond state
    #
    # False = currently bonded
    # True  = currently broken
    #
    # This allows:
    #
    # bonded -> broken
    # broken -> bonded
    # bonded -> broken
    #
    # and therefore records repeated breaking events.
    # --------------------------------------------------------

    bond_is_broken = {
        (
            bond["i"],
            bond["j"]
        ): False
        for bond in bonds
    }

    # --------------------------------------------------------
    # Scan every usable timestep
    # --------------------------------------------------------

    for timestep in usable:

        atoms = atoms_from_xyz(
            xyz[timestep]
        )

        for bond in bonds:

            key = (
                bond["i"],
                bond["j"]
            )

            threshold = thresholds.get(
                bond["type"]
            )

            if threshold is None:
                continue

            distance = atoms.get_distance(
                bond["i"] - 1,
                bond["j"] - 1,
                mic=False
            )

            currently_broken = (
                distance >= threshold
            )

            previously_broken = (
                bond_is_broken[key]
            )

            # ------------------------------------------------
            # New breaking event:
            #
            # previously bonded
            # AND
            # currently beyond threshold
            # ------------------------------------------------

            if (
                currently_broken
                and not previously_broken
            ):

                event_number = (
                    sum(
                        1
                        for x
                        in result["bond_breaks"]
                        if tuple(
                            x["atoms"]
                        ) == key
                    )
                    + 1
                )

                result["bond_breaks"].append(
                    {
                        "type": bond["type"],

                        "atoms": [
                            bond["i"],
                            bond["j"]
                        ],

                        "symbols": [
                            bond["symbol_i"],
                            bond["symbol_j"]
                        ],

                        "bond_label":
                            make_bond_label(
                                bond
                            ),

                        "event_number":
                            event_number,

                        "first_timestep":
                            timestep,

                        "initial_distance_angstrom":
                            bond[
                                "initial_distance_angstrom"
                            ],

                        "distance_at_detection_angstrom":
                            float(distance),

                        "threshold_angstrom":
                            threshold
                    }
                )

            # ------------------------------------------------
            # Update state
            # ------------------------------------------------

            bond_is_broken[key] = (
                currently_broken
            )

        # --------------------------------------------------------
    # Calculate final distance for every detected bond break
    #
    # The final geometry means the last usable timestep in
    # this trajectory, not the timestep at which the break
    # was first detected.
    # --------------------------------------------------------

    final_timestep = usable[-1]

    final_atoms = atoms_from_xyz(
        xyz[final_timestep]
    )

    for bond_event in result["bond_breaks"]:

        i = bond_event["atoms"][0] - 1
        j = bond_event["atoms"][1] - 1

        final_distance = final_atoms.get_distance(
            i,
            j,
            mic=False
        )

        bond_event["final_timestep"] = (
            final_timestep
        )

        bond_event["final_distance_angstrom"] = (
            float(final_distance)
        )

    # --------------------------------------------------------
    # Bond-break types
    # --------------------------------------------------------

    result["bond_break_types"] = sorted(
        {
            x["type"]
            for x in result["bond_breaks"]
        }
    )

    # --------------------------------------------------------
    # Specific bond-pair labels
    # --------------------------------------------------------

    result["bond_break_pairs"] = sorted(
        {
            x["bond_label"]
            for x in result["bond_breaks"]
        }
    )

    return result


# ============================================================
# BOND SORTING
# ============================================================

def bond_sort_key(
    label: str
):

    try:

        left, right = label.split("-")

        left_number = int(
            "".join(
                c
                for c in left
                if c.isdigit()
            )
        )

        right_number = int(
            "".join(
                c
                for c in right
                if c.isdigit()
            )
        )

        return (
            left_number,
            right_number,
            label
        )

    except Exception:

        return (
            999999,
            999999,
            label
        )


# ============================================================
# BUILD BOND MATRICES
# ============================================================

def build_bond_matrices(
    results
):

    # --------------------------------------------------------
    # Sort trajectories numerically
    # --------------------------------------------------------

    sorted_results = sorted(
        results,
        key=lambda x: x["rep"]
    )

    rep_names = [
        result["trajectory"]
        for result in sorted_results
    ]

    # --------------------------------------------------------
    # Presence:
    #
    # bond -> set(rep names)
    # --------------------------------------------------------

    bond_presence = {}

    # --------------------------------------------------------
    # Timesteps:
    #
    # bond -> rep -> list(timesteps)
    # --------------------------------------------------------

    bond_timesteps = {}

    # --------------------------------------------------------
    # Bond type:
    #
    # bond -> C-C / C-H / C-F
    # --------------------------------------------------------

    bond_types = {}

    for result in sorted_results:

        rep_name = result["trajectory"]

        for bond in result.get(
            "bond_breaks",
            []
        ):

            label = bond["bond_label"]

            # ------------------------------------------------
            # Presence
            # ------------------------------------------------

            if label not in bond_presence:
                bond_presence[label] = set()

            bond_presence[label].add(
                rep_name
            )

            # ------------------------------------------------
            # Timesteps
            #
            # Explicitly create the nested dictionaries/lists.
            # This avoids the dict/list type problem.
            # ------------------------------------------------

            if label not in bond_timesteps:
                bond_timesteps[label] = {}

            if rep_name not in bond_timesteps[label]:
                bond_timesteps[label][rep_name] = []

            bond_timesteps[label][rep_name].append(
                bond["first_timestep"]
            )

            # ------------------------------------------------
            # Bond type
            # ------------------------------------------------

            bond_types[label] = bond["type"]

    # --------------------------------------------------------
    # Sort bonds by atom number
    # --------------------------------------------------------

    bond_labels = sorted(
        bond_presence.keys(),
        key=bond_sort_key
    )

    return (
        rep_names,
        bond_labels,
        bond_presence,
        bond_timesteps,
        bond_types
    )

# ============================================================
# WRITE REPORT
# ============================================================

def write_report(
    results,
    path: Path
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    total = len(results)

    complete = sum(
        x["complete_to_target"]
        for x in results
    )

    incomplete = (
        total - complete
    )

    # --------------------------------------------------------
    # Count bond-breaking events by bond type
    # --------------------------------------------------------

    counts = {}

    for result in results:

        for bond in result[
            "bond_breaks"
        ]:

            bond_type_name = bond["type"]

            counts[bond_type_name] = (
                counts.get(
                    bond_type_name,
                    0
                )
                + 1
            )

    # --------------------------------------------------------
    # Build matrices
    # --------------------------------------------------------

    (
        rep_names,
        bond_labels,
        bond_presence,
        bond_timesteps,
        bond_types
    ) = build_bond_matrices(
        results
    )

    # --------------------------------------------------------
    # Open report
    # --------------------------------------------------------

    with path.open(
        "w",
        encoding="utf-8"
    ) as f:

        # ====================================================
        # GENERAL SUMMARY
        # ====================================================

        f.write(
            "EXISTING BOMD TRAJECTORY ANALYSIS\n"
        )

        f.write(
            "=" * 72
            + "\n\n"
        )

        f.write(
            f"Total trajectories: {total}\n"
        )

        f.write(
            f"Complete to target: {complete}\n"
        )

        f.write(
            f"Incomplete:         {incomplete}\n\n"
        )

        f.write(
            "Bond-breaking event counts:\n"
        )

        for key in sorted(counts):

            f.write(
                f"  {key}: {counts[key]}\n"
            )

        f.write("\n")

        # ====================================================
        # INDIVIDUAL TRAJECTORIES
        # ====================================================

        for result in sorted(
            results,
            key=lambda x: x["rep"]
        ):

            f.write(
                "-" * 72
                + "\n"
            )

            f.write(
                f"{result['trajectory']}\n"
            )

            f.write(
                f"  Usable frames: "
                f"{result['usable_frames']}\n"
            )

            f.write(
                f"  First timestep: "
                f"{result['first_timestep']}\n"
            )

            f.write(
                f"  Last timestep: "
                f"{result['last_timestep']}\n"
            )

            f.write(
                f"  Complete:      "
                f"{result['complete_to_target']}\n"
            )

            if result["errors"]:

                f.write(
                    "  Errors:\n"
                )

                for error in result["errors"]:

                    f.write(
                        f"    - {error}\n"
                    )

            if result["bond_breaks"]:

                f.write(
                    "  Bond breaks:\n"
                )

                for bond in result[
                    "bond_breaks"
                ]:

                    f.write(
                        f"    Event {bond['event_number']}: "
                        f"{bond['bond_label']} "
                        f"({bond['type']}) "
                        f"at timestep "
                        f"{bond['first_timestep']} "
                        f"("
                        f"{bond['distance_at_detection_angstrom']:.3f} "
                        f"Å at final timestep "
                        f"{bond['final_timestep']}; "
                        f"Å; threshold "
                        f"{bond['threshold_angstrom']:.3f} "
                        f"Å)\n"
                    )

            else:

                f.write(
                    "  Bond breaks: "
                    "none detected\n"
                )

        # ====================================================
        # TRAJECTORIES BY BOND TYPE
        # ====================================================

        f.write(
            "\n"
            + "=" * 72
            + "\n"
        )

        f.write(
            "TRAJECTORIES BY BOND-BREAK TYPE\n"
        )

        f.write(
            "=" * 72
            + "\n"
        )

        for bond_type_name in sorted(
            counts
        ):

            reps = [

                result["rep"]

                for result in results

                if bond_type_name
                in result.get(
                    "bond_break_types",
                    []
                )
            ]

            f.write(
                f"{bond_type_name}: "
                + ", ".join(
                    map(str, reps)
                )
                + "\n"
            )

        # ====================================================
        # SPECIFIC BOND -> TRAJECTORIES
        # ====================================================

        f.write(
            "\n"
            + "=" * 72
            + "\n"
        )

        f.write(
            "TRAJECTORIES BY SPECIFIC BOND\n"
        )

        f.write(
            "=" * 72
            + "\n"
        )

        if not bond_labels:

            f.write(
                "No bond-breaking events detected.\n"
            )

        else:

            for label in bond_labels:

                reps = sorted(
                    [
                        result["rep"]
                        for result in results
                        if label
                        in {
                            x["bond_label"]
                            for x in result.get(
                                "bond_breaks",
                                []
                            )
                        }
                    ]
                )

                f.write(
                    f"{label} "
                    f"({bond_types[label]}): "
                    + ", ".join(
                        f"rep-{rep}"
                        for rep in reps
                    )
                    + "\n"
                )

        ## ====================================================
        ## PRESENCE MATRIX
        ##
        ## ROWS    = BONDS
        ## COLUMNS = TRAJECTORIES
        ## ====================================================

        #f.write(
        #    "\n"
        #    + "=" * 72
        #    + "\n"
        #)

        #f.write(
        #    "BOND-BREAKING PRESENCE MATRIX\n"
        #)

        #f.write(
        #    "=" * 72
        #    + "\n\n"
        #)

        #if not bond_labels:

        #    f.write(
        #        "No bond-breaking events detected.\n"
        #    )

        #else:

        #    # Determine column width.
        #    rep_width = max(
        #        9,
        #        max(
        #            len(name)
        #            for name in rep_names
        #        ) + 2
        #    )

        #    bond_width = max(
        #        12,
        #        max(
        #            len(label)
        #            for label in bond_labels
        #        ) + 2
        #    )

        #    # Header
        #    f.write(
        #        f"{'Bond':<{bond_width}}"
        #    )

        #    for rep_name in rep_names:

        #        f.write(
        #            f"{rep_name:<{rep_width}}"
        #        )

        #    f.write("\n")

        #    f.write(
        #        "-" * (
        #            bond_width
        #            + rep_width
        #            * len(rep_names)
        #        )
        #        + "\n"
        #    )

        #    # Rows = bonds
        #    # Columns = trajectories

        #    for bond_label in bond_labels:

        #        f.write(
        #            f"{bond_label:<{bond_width}}"
        #        )

        #        trajectories_with_break = (
        #            bond_presence[
        #                bond_label
        #            ]
        #        )

        #        for rep_name in rep_names:

        #            value = (
        #                "✓"
        #                if rep_name
        #                in trajectories_with_break
        #                else "-"
        #            )

        #            f.write(
        #                f"{value:<{rep_width}}"
        #            )

        #        f.write("\n")

        # ====================================================
        # TIMESTEP MATRIX
        #
        # ROWS    = BONDS
        # COLUMNS = TRAJECTORIES
        #
        # Every detected breaking event is retained.
        ## ====================================================

        #f.write(
        #    "\n"
        #    + "=" * 72
        #    + "\n"
        #)

        #f.write(
        #    "BOND-BREAKING TIMESTEP MATRIX\n"
        #)

        #f.write(
        #    "=" * 72
        #    + "\n\n"
        #)

        #if not bond_labels:

        #    f.write(
        #        "No bond-breaking events detected.\n"
        #    )

        #else:

        #    # Calculate dynamic widths.
        #    timestep_values = []

        #    for bond_label in bond_labels:

        #        for rep_name in rep_names:

        #            values = bond_timesteps[
        #                bond_label
        #            ].get(
        #                rep_name,
        #                []
        #            )

        #            if values:

        #                timestep_values.append(
        #                    len(
        #                        ",".join(
        #                            str(int(t))
        #                            for t in sorted(values)
        #                        )
        #                    )
        #                )

        #    max_timestep_width = (
        #        max(
        #            timestep_values,
        #            default=1
        #        )
        #    )

        #    timestep_width = max(
        #        12,
        #        max_timestep_width + 2
        #    )

        #    bond_width = max(
        #        12,
        #        max(
        #            len(label)
        #            for label in bond_labels
        #        ) + 2
        #    )

        #    # Header
        #    f.write(
        #        f"{'Bond':<{bond_width}}"
        #    )

        #    for rep_name in rep_names:

        #        f.write(
        #            f"{rep_name:<{timestep_width}}"
        #        )

        #    f.write("\n")

        #    f.write(
        #        "-" * (
        #            bond_width
        #            + timestep_width
        #            * len(rep_names)
        #        )
        #        + "\n"
        #    )

        #    # Rows = bonds
        #    # Columns = trajectories

        #    for bond_label in bond_labels:

        #        f.write(
        #            f"{bond_label:<{bond_width}}"
        #        )

        #        timestep_data = (
        #            bond_timesteps[
        #                bond_label
        #            ]
        #        )

        #        for rep_name in rep_names:

        #            timesteps = (
        #                timestep_data.get(
        #                    rep_name,
        #                    []
        #                )
        #            )

        #            if timesteps:

        #                value = ",".join(
        #                    str(int(t))
        #                    for t in sorted(
        #                        timesteps
        #                    )
        #                )

        #            else:

        #                value = "-"

        #            f.write(
        #                f"{value:<{timestep_width}}"
        #            )

        #        f.write("\n")

        ## ====================================================
        # END OF REPORT
        # ====================================================

        f.write(
            "\n"
            + "=" * 72
            + "\n"
        )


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

    # --------------------------------------------------------
    # Read configuration
    # --------------------------------------------------------

    cfg = json.loads(
        Path(args.config).read_text(
            encoding="utf-8"
        )
    )

    # --------------------------------------------------------
    # Source repetitions directory
    # --------------------------------------------------------

    repetitions = Path(
        os.path.expandvars(
            os.path.expanduser(
                cfg["source"]["repetitions_dir"]
            )
        )
    )

    # --------------------------------------------------------
    # Output directory
    # --------------------------------------------------------

    output = Path(
        os.path.expandvars(
            os.path.expanduser(
                cfg["analysis"]["output_dir"]
            )
        )
    )

    # --------------------------------------------------------
    # Target timestep
    # --------------------------------------------------------

    target = float(
        cfg["analysis"]["target_timestep"]
    )

    # --------------------------------------------------------
    # Check source directory
    # --------------------------------------------------------

    if not repetitions.exists():

        raise FileNotFoundError(
            "Repetitions directory does not exist:\n"
            f"{repetitions}"
        )

    if not repetitions.is_dir():

        raise NotADirectoryError(
            "Configured repetitions path is not a directory:\n"
            f"{repetitions}"
        )

    # --------------------------------------------------------
    # Find rep-* directories
    # --------------------------------------------------------

    repdirs = sorted(
        repetitions.glob("rep-*"),
        key=lambda p: int(
            p.name.split("-")[1]
        )
    )

    # --------------------------------------------------------
    # Analyse trajectories
    # --------------------------------------------------------

    results = [

        analyse_rep(
            repdir,
            target,
            cfg
        )

        for repdir in repdirs
    ]

    # --------------------------------------------------------
    # Create output directory
    # --------------------------------------------------------

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # JSON output
    # --------------------------------------------------------

    json_path = (
        output
        / "trajectory_analysis.json"
    )

    json_path.write_text(
        json.dumps(
            results,
            indent=2
        ),
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # Human-readable report
    # --------------------------------------------------------

    report_path = (
        output
        / "trajectory_analysis.txt"
    )

    write_report(
        results,
        report_path
    )

    # --------------------------------------------------------
    # Console summary
    # --------------------------------------------------------

    print(
        "=" * 72
    )

    print(
        "EXISTING BOMD TRAJECTORY ANALYSIS"
    )

    print(
        "=" * 72
    )

    print(
        f"Source: {repetitions}"
    )

    print(
        f"Trajectories analysed: "
        f"{len(results)}"
    )

    print(
        f"Report: "
        f"{report_path}"
    )

    print(
        f"JSON:   "
        f"{json_path}"
    )

    print(
        "No training job was submitted."
    )


if __name__ == "__main__":
    main()
