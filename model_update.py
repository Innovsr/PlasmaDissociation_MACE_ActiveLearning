#!/usr/bin/env python3

"""
Active-learning model update workflow.

Selection logic:

1. Read validation.extxyz from the path in update_model.json.
2. Select complete trajectories for independent validation and test.
3. Remaining trajectories form the active-learning pool.
4. Evaluate the source model on the active-learning pool.
5. Identify all configurations above the force-error threshold.
6. Select new data either:
       trajectory_serial
       random
7. new_data_percent controls the fraction of high-error configurations added.
8. Combine old training data and selected new data.
9. Restart MACE training from the source checkpoint.
10. Evaluate source and candidate on the same validation/test trajectories.
11. Save trajectory-wise results and Excel workbook.
12. Candidate is NOT automatically promoted to models/.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import shutil
import subprocess
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from ase.io import read, write


ROOT = Path(__file__).resolve().parent


def load_config(path: Path) -> dict:
    return json.loads(path.read_text())


def run_command(command):
    print()
    print("Running:")
    print(" ".join(str(x) for x in command))
    print()
    subprocess.run(command, check=True)


def expand_path(value) -> Path:
    return Path(
        os.path.expandvars(
            os.path.expanduser(str(value))
        )
    )


def get_rep(atoms) -> str:
    return str(
        atoms.info.get(
            "rep",
            atoms.info.get(
                "trajectory",
                "unknown",
            ),
        )
    )


def get_rep_number(rep) -> int:
    try:
        return int(str(rep).split("-")[-1])
    except Exception:
        return 999999999


def get_timestep(atoms, fallback_index=0) -> float:

    for key in (
        "timestep",
        "Timestep",
        "step",
        "Step",
    ):

        if key in atoms.info:

            try:
                return float(
                    atoms.info[key]
                )

            except Exception:
                pass

    return float(fallback_index)


def trajectory_sort_key(rep):

    return (
        get_rep_number(rep),
        str(rep),
    )


def load_frames(path: Path):

    frames = read(
        str(path),
        index=":",
    )

    if not frames:

        raise SystemExit(
            f"No configurations found in:\n{path}"
        )

    return frames


# ============================================================
# SOURCE MODEL
# ============================================================

def latest_model(
    root: Path,
    requested: str,
) -> Path:

    model_dir = (
        root
        / "models"
        / requested
    )

    if not model_dir.exists():

        raise SystemExit(
            f"Approved model not found:\n{model_dir}"
        )

    model_file = (
        model_dir
        / "model.model"
    )

    if not model_file.exists():

        raise SystemExit(
            f"Missing model file:\n{model_file}"
        )

    return model_dir

#def find_source_checkpoint(
#    model_dir: Path,
#):
#    """
#    Find the checkpoint that MACE identifies as the best checkpoint.
#
#    IMPORTANT
#    ---------
#    All checkpoints are retained because they are required for
#    restart/recovery.
#
#    This function must NOT simply select the highest epoch.
#
#    The preferred mechanism is to use MACE's checkpoint metadata/
#    naming to identify the best checkpoint.
#
#    If a single unambiguous best checkpoint cannot be identified,
#    stop rather than silently selecting the wrong checkpoint.
#    """
#
#    checkpoint_dir = (
#        model_dir
#        / "checkpoints"
#    )
#
#    if not checkpoint_dir.exists():
#
#        raise SystemExit(
#            "Source model has no checkpoint directory:\n"
#            f"{checkpoint_dir}"
#        )
#
#    checkpoint_files = sorted(
#        checkpoint_dir.glob("*.pt")
#    )
#
#    if not checkpoint_files:
#
#        raise SystemExit(
#            "No MACE checkpoint (*.pt) found in:\n"
#            f"{checkpoint_dir}"
#        )
#
#    # ------------------------------------------------------------
#    # First look for an explicitly named "best" checkpoint.
#    #
#    # We do NOT assume that the largest epoch is the best epoch.
#    # ------------------------------------------------------------
#
#    best_candidates = [
#        path
#        for path in checkpoint_files
#        if "best" in path.name.lower()
#    ]
#
#    if len(best_candidates) == 1:
#
#        checkpoint = best_candidates[0]
#
#    elif len(best_candidates) > 1:
#
#        # If MACE has produced more than one file containing
#        # "best", do not guess which one is correct.
#        names = "\n".join(
#            f"  {path.name}"
#            for path in best_candidates
#        )
#
#        raise SystemExit(
#            "More than one possible BEST MACE checkpoint "
#            "was found:\n"
#            f"{names}\n\n"
#            "The workflow will not guess which checkpoint "
#            "should be used."
#        )
#
#    else:
#
#        # --------------------------------------------------------
#        # IMPORTANT:
#        #
#        # No explicitly named best checkpoint was found.
#        #
#        # We deliberately DO NOT use:
#        #
#        #     numbered[-1]
#        #
#        # because that would select the highest epoch rather
#        # than MACE's best model.
#        # --------------------------------------------------------
#
#        raise SystemExit(
#            "Could not identify MACE's best checkpoint in:\n"
#            f"{checkpoint_dir}\n\n"
#            "Available checkpoints are:\n"
#            +
#            "\n".join(
#                f"  {path.name}"
#                for path in checkpoint_files
#            )
#            +
#            "\n\n"
#            "The workflow will not automatically select the "
#            "highest epoch because the highest epoch is not "
#            "necessarily MACE's best checkpoint."
#        )
#
#    # ------------------------------------------------------------
#    # Extract epoch number only for reporting.
#    # ------------------------------------------------------------
#
#    match = re.search(
#        r"epoch[-_]?(\d+)",
#        checkpoint.name,
#        flags=re.IGNORECASE,
#    )
#
#    if match:
#
#        epoch = int(
#            match.group(1)
#        )
#
#    else:
#
#        epoch = None
#
#    print()
#    print("=" * 70)
#    print(
#        "MACE BEST SOURCE CHECKPOINT"
#    )
#    print("=" * 70)
#
#    print(
#        f"Checkpoint : {checkpoint}"
#    )
#
#    if epoch is not None:
#
#        print(
#            f"Epoch      : {epoch}"
#        )
#
#    print(
#        "Selection  : MACE best checkpoint"
#    )
#
#    print(
#        "All other checkpoints are retained "
#        "for restart/recovery."
#    )
#
#    print("=" * 70)
#    print()
#
#    return checkpoint, epoch

def find_source_checkpoint(
    model_dir: Path,
):
    """
    Find the single MACE checkpoint stored with the source model.

    The source model package is expected to contain the checkpoint
    corresponding to model.model. We do not calculate the best epoch
    and we do not select the highest epoch.

    If more than one .pt checkpoint is present, the workflow stops
    rather than guessing which one should be used.
    """

    checkpoint_dir = (
        model_dir
        / "checkpoints"
    )

    if not checkpoint_dir.exists():

        raise SystemExit(
            "Source model has no checkpoint directory:\n"
            f"{checkpoint_dir}"
        )

    checkpoint_files = sorted(
        checkpoint_dir.glob("*.pt")
    )

    if not checkpoint_files:

        raise SystemExit(
            "No MACE checkpoint (*.pt) found in:\n"
            f"{checkpoint_dir}"
        )

    if len(checkpoint_files) > 1:

        names = "\n".join(
            f"  {path.name}"
            for path in checkpoint_files
        )

        raise SystemExit(
            "More than one MACE checkpoint was found in the "
            "source model checkpoint directory.\n\n"
            f"{names}\n\n"
            "The workflow will NOT select the highest epoch. "
            "Keep the checkpoint corresponding to model.model "
            "in this source model package."
        )

    checkpoint = checkpoint_files[0]

    match = re.search(
        r"epoch[-_]?(\d+)",
        checkpoint.name,
        flags=re.IGNORECASE,
    )

    epoch = (
        int(match.group(1))
        if match
        else None
    )

    print()
    print("=" * 70)
    print("MACE SOURCE CHECKPOINT")
    print("=" * 70)
    print(f"Checkpoint : {checkpoint}")

    if epoch is not None:
        print(f"Epoch      : {epoch}")

    print("Selection  : only available .pt checkpoint")
    print("=" * 70)
    print()

    return checkpoint, epoch

def extract_training(
    zip_path: Path,
    output_dir: Path,
) -> Path:
    """
    Extract the largest XYZ/EXTXYZ member from a training archive.
    """

    zip_path = Path(zip_path)
    output_dir = Path(output_dir)

    if not zip_path.exists():
        raise SystemExit(
            "Training archive does not exist:\n"
            f"{zip_path}"
        )

    if not zipfile.is_zipfile(zip_path):
        raise SystemExit(
            "Training archive is not a valid ZIP file:\n"
            f"{zip_path}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    try:
        with zipfile.ZipFile(zip_path) as archive:
            members = [
                info
                for info in archive.infolist()
                if (
                    not info.is_dir()
                    and (
                        info.filename.lower().endswith(".xyz")
                        or
                        info.filename.lower().endswith(".extxyz")
                    )
                )
            ]

            if not members:
                raise SystemExit(
                    "Training archive contains no XYZ/EXTXYZ dataset:\n"
                    f"{zip_path}"
                )

            member = max(
                members,
                key=lambda info: info.file_size,
            )

            archive.extract(
                member,
                output_dir,
            )

            extracted = output_dir / member.filename

    except zipfile.BadZipFile as exc:
        raise SystemExit(
            "Training archive could not be read as a ZIP file:\n"
            f"{zip_path}\n"
            f"ZIP error: {exc}"
        )

    if not extracted.exists():
        raise SystemExit(
            "Training dataset was not extracted successfully.\n"
            f"Archive: {zip_path}\n"
            f"Expected extracted file: {extracted}"
        )

    return extracted


# ============================================================
# TRAJECTORY SELECTION
# ============================================================
def split_complete_trajectories(
    frames,
    validation_count: int,
    test_count: int,
    mode: str,
    seed=None,
    fixed_validation=None,
    fixed_test=None,
):
    """
    Select complete trajectories for validation and test.

    Fixed trajectory IDs are OPTIONAL.

    Examples
    --------
    If:

        validation_count = 3

        fixed_validation = [
            "rep-10",
            "rep-16",
        ]

    then the result will contain:

        rep-10     <- fixed
        rep-16     <- fixed
        rep-XX     <- selected automatically

    If:

        validation_count = 3

        fixed_validation = []

    then all 3 validation trajectories are selected automatically.

    The same logic is used for test trajectories.

    IMPORTANT
    ---------
    Fixed validation and test trajectories are NEVER allowed to
    overlap.

    If random selection is required, random_seed must be supplied.
    This makes the automatically selected trajectories reproducible.
    """

    # --------------------------------------------------------------
    # Find all available trajectory IDs
    # --------------------------------------------------------------

    rep_names = sorted(
        {
            get_rep(frame)
            for frame in frames
        },
        key=trajectory_sort_key,
    )

    if not rep_names:
        raise SystemExit(
            "No trajectory/rep information was found."
        )

    # --------------------------------------------------------------
    # Validate requested counts
    # --------------------------------------------------------------

    if validation_count < 0:
        raise SystemExit(
            "validation_trajectories must be non-negative."
        )

    if test_count < 0:
        raise SystemExit(
            "test_trajectories must be non-negative."
        )

    total_holdout = (
        validation_count
        + test_count
    )

    if total_holdout > len(rep_names):
        raise SystemExit(
            f"Requested {total_holdout} held-out trajectories, "
            f"but only {len(rep_names)} trajectories are available."
        )

    # --------------------------------------------------------------
    # Read optional fixed trajectory lists
    # --------------------------------------------------------------

    fixed_validation = list(
        dict.fromkeys(
            fixed_validation or []
        )
    )

    fixed_test = list(
        dict.fromkeys(
            fixed_test or []
        )
    )

    # --------------------------------------------------------------
    # Check fixed validation count
    # --------------------------------------------------------------

    if len(fixed_validation) > validation_count:

        raise SystemExit(
            "\nERROR: Too many fixed validation trajectories.\n\n"
            f"validation_trajectories = "
            f"{validation_count}\n"
            f"validation_trajectory_ids = "
            f"{fixed_validation}\n\n"
            "The number of fixed validation IDs cannot be "
            "greater than validation_trajectories."
        )

    # --------------------------------------------------------------
    # Check fixed test count
    # --------------------------------------------------------------

    if len(fixed_test) > test_count:

        raise SystemExit(
            "\nERROR: Too many fixed test trajectories.\n\n"
            f"test_trajectories = "
            f"{test_count}\n"
            f"test_trajectory_ids = "
            f"{fixed_test}\n\n"
            "The number of fixed test IDs cannot be "
            "greater than test_trajectories."
        )

    # --------------------------------------------------------------
    # Check that fixed validation trajectories exist
    # --------------------------------------------------------------

    available = set(rep_names)

    missing_validation = [
        rep
        for rep in fixed_validation
        if rep not in available
    ]

    if missing_validation:

        raise SystemExit(
            "\nERROR: Fixed validation trajectory/trajectories "
            "were not found.\n\n"
            "Missing:\n"
            +
            "\n".join(
                f"  {rep}"
                for rep in missing_validation
            )
            +
            "\n\nAvailable trajectories are:\n"
            +
            "\n".join(
                f"  {rep}"
                for rep in rep_names
            )
        )

    # --------------------------------------------------------------
    # Check that fixed test trajectories exist
    # --------------------------------------------------------------

    missing_test = [
        rep
        for rep in fixed_test
        if rep not in available
    ]

    if missing_test:

        raise SystemExit(
            "\nERROR: Fixed test trajectory/trajectories "
            "were not found.\n\n"
            "Missing:\n"
            +
            "\n".join(
                f"  {rep}"
                for rep in missing_test
            )
            +
            "\n\nAvailable trajectories are:\n"
            +
            "\n".join(
                f"  {rep}"
                for rep in rep_names
            )
        )

    # --------------------------------------------------------------
    # Check validation/test overlap
    # --------------------------------------------------------------

    overlap = (
        set(fixed_validation)
        &
        set(fixed_test)
    )

    if overlap:

        raise SystemExit(
            "\nERROR: The same trajectory cannot be "
            "both validation and test.\n\n"
            "Overlapping trajectory IDs:\n"
            +
            "\n".join(
                f"  {rep}"
                for rep in sorted(
                    overlap,
                    key=trajectory_sort_key,
                )
            )
        )

    # --------------------------------------------------------------
    # If nothing is held out
    # --------------------------------------------------------------

    if total_holdout == 0:

        return (
            [],
            [],
            rep_names,
        )

    # --------------------------------------------------------------
    # Determine whether random selection is required
    # --------------------------------------------------------------

    random_selection_required = (
        len(fixed_validation)
        < validation_count
        or
        len(fixed_test)
        < test_count
    )

    if mode == "random":

        if (
            random_selection_required
            and
            seed is None
        ):

            raise SystemExit(
                "\nERROR: random_seed is required because "
                "some validation/test trajectories will be "
                "selected randomly.\n\n"
                "Add for example:\n\n"
                '    "random_seed": 42\n'
            )

        rng = random.Random(seed)

    elif mode == "systematic":

        rng = None

    else:

        raise SystemExit(
            "\nERROR: holdout_selection_mode must be "
            "'systematic' or 'random'."
        )

    # --------------------------------------------------------------
    # Start with the user-specified fixed trajectories
    # --------------------------------------------------------------

    validation_reps = list(
        fixed_validation
    )

    test_reps = list(
        fixed_test
    )

    # --------------------------------------------------------------
    # Remaining trajectories
    #
    # Fixed validation and fixed test trajectories are removed.
    # They can therefore never accidentally be selected again.
    # --------------------------------------------------------------

    remaining = [
        rep
        for rep in rep_names
        if rep not in validation_reps
        and rep not in test_reps
    ]

    # --------------------------------------------------------------
    # Number of validation trajectories still required
    # --------------------------------------------------------------

    validation_needed = (
        validation_count
        -
        len(validation_reps)
    )

    # --------------------------------------------------------------
    # Fill remaining validation slots
    # --------------------------------------------------------------

    if validation_needed > 0:

        if validation_needed > len(remaining):

            raise SystemExit(
                "\nERROR: Not enough trajectories remain "
                "to fill the validation slots.\n\n"
                f"Validation required: "
                f"{validation_needed}\n"
                f"Available: "
                f"{len(remaining)}"
            )

        if mode == "random":

            selected_validation = rng.sample(
                remaining,
                validation_needed,
            )

        else:

            # Deterministic systematic selection.
            n = len(remaining)

            positions = []

            for i in range(
                1,
                validation_needed + 1,
            ):

                position = round(
                    i
                    * n
                    /
                    (
                        validation_needed
                        + 1
                    )
                ) - 1

                position = max(
                    0,
                    min(
                        position,
                        n - 1,
                    ),
                )

                if position not in positions:

                    positions.append(
                        position
                    )

            # Fill any missing positions.
            for position in range(n):

                if (
                    len(positions)
                    >= validation_needed
                ):
                    break

                if position not in positions:

                    positions.append(
                        position
                    )

            positions = sorted(
                positions[
                    :validation_needed
                ]
            )

            selected_validation = [
                remaining[position]
                for position in positions
            ]

        validation_reps.extend(
            selected_validation
        )

        selected_set = set(
            selected_validation
        )

        remaining = [
            rep
            for rep in remaining
            if rep not in selected_set
        ]

    # --------------------------------------------------------------
    # Number of test trajectories still required
    # --------------------------------------------------------------

    test_needed = (
        test_count
        -
        len(test_reps)
    )

    # --------------------------------------------------------------
    # Fill remaining test slots
    # --------------------------------------------------------------

    if test_needed > 0:

        if test_needed > len(remaining):

            raise SystemExit(
                "\nERROR: Not enough trajectories remain "
                "to fill the test slots.\n\n"
                f"Test required: "
                f"{test_needed}\n"
                f"Available: "
                f"{len(remaining)}"
            )

        if mode == "random":

            selected_test = rng.sample(
                remaining,
                test_needed,
            )

        else:

            selected_test = remaining[
                :test_needed
            ]

        test_reps.extend(
            selected_test
        )

    # --------------------------------------------------------------
    # Final validation checks
    # --------------------------------------------------------------

    if len(validation_reps) != validation_count:

        raise SystemExit(
            "\nERROR: Internal trajectory-selection error.\n\n"
            f"Expected {validation_count} validation trajectories.\n"
            f"Selected {len(validation_reps)}:\n"
            +
            "\n".join(
                f"  {rep}"
                for rep in validation_reps
            )
        )

    if len(test_reps) != test_count:

        raise SystemExit(
            "\nERROR: Internal trajectory-selection error.\n\n"
            f"Expected {test_count} test trajectories.\n"
            f"Selected {len(test_reps)}:\n"
            +
            "\n".join(
                f"  {rep}"
                for rep in test_reps
            )
        )

    # --------------------------------------------------------------
    # Final overlap check
    # --------------------------------------------------------------

    overlap = (
        set(validation_reps)
        &
        set(test_reps)
    )

    if overlap:

        raise SystemExit(
            "\nERROR: Validation/test trajectory overlap "
            "was detected.\n\n"
            +
            "\n".join(
                f"  {rep}"
                for rep in sorted(
                    overlap,
                    key=trajectory_sort_key,
                )
            )
        )

    # --------------------------------------------------------------
    # Return
    # --------------------------------------------------------------

    return (
        validation_reps,
        test_reps,
        rep_names,
    )

#def split_complete_trajectories(
#    frames,
#    validation_count: int,
#    test_count: int,
#    mode: str,
#    seed=None,
#):
#
#    rep_names = sorted(
#        {
#            get_rep(frame)
#            for frame in frames
#        },
#        key=trajectory_sort_key,
#    )
#
#    if not rep_names:
#
#        raise SystemExit(
#            "No trajectory/rep information was found."
#        )
#
#    total_holdout = (
#        validation_count
#        +
#        test_count
#    )
#
#    if (
#        validation_count < 0
#        or
#        test_count < 0
#    ):
#
#        raise SystemExit(
#            "validation_trajectories and "
#            "test_trajectories must be non-negative."
#        )
#
#    if total_holdout >= len(rep_names):
#
#        raise SystemExit(
#            f"Requested {total_holdout} held-out trajectories, "
#            f"but only {len(rep_names)} trajectories are available."
#        )
#
#    if total_holdout == 0:
#
#        return (
#            [],
#            [],
#            rep_names,
#        )
#
#    if mode == "random":
#
#        if seed is None:
#
#            raise SystemExit(
#                "random_seed is required when "
#                "holdout_selection_mode='random'."
#            )
#
#        rng = random.Random(
#            seed
#        )
#
#        selected = rng.sample(
#            rep_names,
#            total_holdout,
#        )
#
#    elif mode == "systematic":
#
#        selected_positions = []
#
#        n = len(rep_names)
#
#        for i in range(
#            1,
#            total_holdout + 1,
#        ):
#
#            position = (
#                round(
#                    i
#                    * n
#                    / (
#                        total_holdout
#                        + 1
#                    )
#                )
#                - 1
#            )
#
#            position = max(
#                0,
#                min(
#                    position,
#                    n - 1,
#                ),
#            )
#
#            if (
#                position
#                not in selected_positions
#            ):
#
#                selected_positions.append(
#                    position
#                )
#
#        for position in range(n):
#
#            if (
#                len(selected_positions)
#                >= total_holdout
#            ):
#
#                break
#
#            if (
#                position
#                not in selected_positions
#            ):
#
#                selected_positions.append(
#                    position
#                )
#
#        selected_positions = sorted(
#            selected_positions[
#                :total_holdout
#            ]
#        )
#
#        selected = [
#            rep_names[position]
#            for position
#            in selected_positions
#        ]
#
#    else:
#
#        raise SystemExit(
#            "holdout_selection_mode must be "
#            "'systematic' or 'random'."
#        )
#
#    validation_reps = selected[
#        :validation_count
#    ]
#
#    test_reps = selected[
#        validation_count:
#    ]
#
#    return (
#        validation_reps,
#        test_reps,
#        rep_names,
#    )


def write_trajectory_list(
    path: Path,
    reps,
):

    path.write_text(
        "\n".join(
            str(x)
            for x in reps
        )
        +
        (
            "\n"
            if reps
            else ""
        )
    )


def make_dataset_splits(
    frames,
    validation_reps,
    test_reps,
    output_dir: Path,
):

    validation_set = set(
        validation_reps
    )

    test_set = set(
        test_reps
    )

    training_frames = []
    validation_frames = []
    test_frames = []

    for frame in frames:

        rep = get_rep(frame)

        if rep in validation_set:

            validation_frames.append(
                frame
            )

        elif rep in test_set:

            test_frames.append(
                frame
            )

        else:

            training_frames.append(
                frame
            )

    if not training_frames:

        raise SystemExit(
            "Training pool is empty."
        )

    if (
        validation_reps
        and
        not validation_frames
    ):

        raise SystemExit(
            "Validation set is empty."
        )

    if (
        test_reps
        and
        not test_frames
    ):

        raise SystemExit(
            "Test set is empty."
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    training_path = (
        output_dir
        / "training_pool.extxyz"
    )

    validation_path = (
        output_dir
        / "validation_set.extxyz"
    )

    test_path = (
        output_dir
        / "test_set.extxyz"
    )

    write(
        str(training_path),
        training_frames,
        format="extxyz",
    )

    write(
        str(validation_path),
        validation_frames,
        format="extxyz",
    )

    write(
        str(test_path),
        test_frames,
        format="extxyz",
    )

    return (
        training_path,
        validation_path,
        test_path,
        training_frames,
        validation_frames,
        test_frames,
    )


# ============================================================
# VALIDATION / EVALUATION
# ============================================================

def evaluate_dataset(
    model_path: Path,
    dataset_path: Path,
    output_csv: Path,
    summary_path: Path,
    config: dict,
):

    run_command(
        [
            sys.executable,
            str(
                ROOT
                / "validate_model.py"
            ),
            "--model",
            str(model_path),
            "--validation",
            str(dataset_path),
            "--output",
            str(output_csv),
            "--device",
            config["mace"]["device"],
            "--default-dtype",
            config["mace"]["default_dtype"],
            "--summary",
            str(summary_path),
        ]
    )

    if not output_csv.exists():

        raise SystemExit(
            f"Validation output was not created:\n"
            f"{output_csv}"
        )

    if not summary_path.exists():

        raise SystemExit(
            f"Validation summary was not created:\n"
            f"{summary_path}"
        )

    return load_csv_rows(
        output_csv
    )


def load_csv_rows(
    path: Path,
):

    with path.open() as f:

        return list(
            csv.DictReader(f)
        )


def augment_result_rows(
    rows,
    dataset_frames,
):

    for row in rows:

        index = int(
            row["configuration"]
        )

        if (
            index < 0
            or
            index >= len(dataset_frames)
        ):

            row["trajectory"] = (
                "unknown"
            )

            row["timestep"] = str(
                index
            )

            continue

        atoms = dataset_frames[
            index
        ]

        row["trajectory"] = get_rep(
            atoms
        )

        row["timestep"] = str(
            get_timestep(
                atoms,
                fallback_index=index,
            )
        )

    return rows


def write_csv(
    path: Path,
    rows,
):

    if not rows:

        path.write_text("")
        return

    with path.open(
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(rows)


def write_trajectory_summary(
    path: Path,
    rows,
):

    grouped = defaultdict(
        list
    )

    for row in rows:

        grouped[
            row["trajectory"]
        ].append(
            row
        )

    summary = []

    for rep in sorted(
        grouped,
        key=trajectory_sort_key,
    ):

        group = grouped[
            rep
        ]

        force = np.asarray(
            [
                float(
                    row[
                        "force_rmse_mev_A"
                    ]
                )
                for row in group
            ],
            dtype=float,
        )

        energy_abs = np.asarray(
            [
                abs(
                    float(
                        row[
                            "energy_error_mev_atom"
                        ]
                    )
                )
                for row in group
            ],
            dtype=float,
        )

        summary.append(
            {
                "trajectory":
                    rep,

                "n_configurations":
                    len(group),

                "force_rmse_mev_A":
                    float(
                        np.sqrt(
                            np.mean(
                                force ** 2
                            )
                        )
                    ),

                "mean_force_error_mev_A":
                    float(
                        np.mean(
                            force
                        )
                    ),

                "max_force_error_mev_A":
                    float(
                        np.max(
                            force
                        )
                    ),

                "mean_abs_energy_error_mev_atom":
                    float(
                        np.mean(
                            energy_abs
                        )
                    ),

                "max_abs_energy_error_mev_atom":
                    float(
                        np.max(
                            energy_abs
                        )
                    ),
            }
        )

    write_csv(
        path,
        summary,
    )

    return summary


def create_excel_workbook(
    path: Path,
    sheets: dict,
):

    try:

        from openpyxl import Workbook

    except ImportError:

        print()
        print(
            "WARNING: openpyxl is not installed."
        )

        print(
            "CSV trajectory results were written, "
            "but the .xlsx file was not created."
        )

        return False

    workbook = Workbook()

    first = True

    for sheet_name, rows in sheets.items():

        if first:

            worksheet = workbook.active

            worksheet.title = (
                sheet_name[:31]
            )

            first = False

        else:

            worksheet = (
                workbook.create_sheet(
                    sheet_name[:31]
                )
            )

        if not rows:
            continue

        headers = list(
            rows[0].keys()
        )

        worksheet.append(
            headers
        )

        for row in rows:

            worksheet.append(
                [
                    row.get(
                        header,
                        "",
                    )
                    for header in headers
                ]
            )

        worksheet.freeze_panes = "A2"

        worksheet.auto_filter.ref = (
            worksheet.dimensions
        )

        for column_cells in (
            worksheet.columns
        ):

            max_length = 0

            for cell in column_cells:

                value = (
                    ""
                    if cell.value is None
                    else str(cell.value)
                )

                max_length = max(
                    max_length,
                    len(value),
                )

            worksheet.column_dimensions[
                column_cells[
                    0
                ].column_letter
            ].width = min(
                max_length + 2,
                40,
            )

    workbook.save(
        path
    )

    return True


# ============================================================
# HIGH ERROR SELECTION
# ============================================================

def select_high_error_rows(
    rows,
    force_threshold,
):

    selected = []

    for row in rows:

        force_error = float(
            row[
                "force_rmse_mev_A"
            ]
        )

        if (
            force_error
            >=
            force_threshold
        ):

            row[
                "force_rmse_mev_A"
            ] = str(
                force_error
            )

            selected.append(
                row
            )

    return selected


def select_new_data(
    high_error_rows,
    training_pool_frames,
    new_data_percent,
    mode,
    seed=None,
):

    if not (
        0
        <=
        new_data_percent
        <=
        100
    ):

        raise SystemExit(
            "new_data_percent must be "
            "between 0 and 100."
        )

    rows = list(
        high_error_rows
    )

    if mode == "trajectory_serial":

        rows.sort(
            key=lambda row: (
                get_rep_number(
                    row.get(
                        "trajectory",
                        "unknown",
                    )
                ),

                float(
                    row.get(
                        "timestep",
                        row[
                            "configuration"
                        ],
                    )
                ),

                int(
                    row[
                        "configuration"
                    ]
                ),
            )
        )

    elif mode == "random":

        if seed is None:

            raise SystemExit(
                "random_seed is required when "
                "new_data_selection_mode='random'."
            )

        rng = random.Random(
            seed
        )

        rng.shuffle(
            rows
        )

    else:

        raise SystemExit(
            "new_data_selection_mode must be "
            "'trajectory_serial' or 'random'."
        )

    number = round(
        len(rows)
        *
        new_data_percent
        /
        100.0
    )

    selected_rows = rows[
        :number
    ]

    selected_frames = []

    for row in selected_rows:

        index = int(
            row[
                "configuration"
            ]
        )

        if (
            0
            <=
            index
            <
            len(training_pool_frames)
        ):

            selected_frames.append(
                training_pool_frames[
                    index
                ]
            )

    return (
        selected_rows,
        selected_frames,
    )


# ============================================================
# OLD TRAINING DATA
# ============================================================

def select_old_training_data(
    old_frames,
    percent,
    mode,
    seed=None,
):

    if not (
        0
        <=
        percent
        <=
        100
    ):

        raise SystemExit(
            "old_data_percent must be "
            "between 0 and 100."
        )

    number = round(
        len(old_frames)
        *
        percent
        /
        100.0
    )

    if mode == "random":

        if seed is None:

            raise SystemExit(
                "random_seed is required when "
                "old_data_selection_mode='random'."
            )

        rng = random.Random(
            seed
        )

        return rng.sample(
            old_frames,
            number,
        )

    if mode == "systematic":

        return old_frames[
            :number
        ]

    raise SystemExit(
        "old_data_selection_mode must be "
        "'random' or 'systematic'."
    )


def build_training_dataset(
    old_frames,
    new_frames,
    old_percent,
    new_percent,
    old_mode,
    new_mode,
    seed,
    output_path,
):

    selected_old = (
        select_old_training_data(
            old_frames,
            old_percent,
            old_mode,
            (
                seed
                if old_mode == "random"
                else None
            ),
        )
    )

    selected_new = new_frames

    combined = (
        selected_old
        +
        selected_new
    )

    if (
        old_mode == "random"
        and
        new_mode == "random"
    ):

        rng = random.Random(
            seed
        )

        rng.shuffle(
            combined
        )

    write(
        str(output_path),
        combined,
        format="extxyz",
    )

    return (
        selected_old,
        selected_new,
        combined,
    )


# ============================================================
# PACKAGE CANDIDATE
# ============================================================

def create_dataset_zip(
    input_file: Path,
    output_file: Path,
    archive_name: str,
):

    if not input_file.exists():

        raise SystemExit(
            f"Cannot package missing dataset:\n"
            f"{input_file}"
        )

    with zipfile.ZipFile(
        output_file,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:

        archive.write(
            input_file,
            arcname=archive_name,
        )


def package_candidate(
    attempt_dir: Path,
    candidate_model: Path,
    work: Path,
    source_model: str,
    source_checkpoint: Path,
    source_epoch: int,
    training_path: Path,
    validation_set: Path,
    test_set: Path,
    comparison: dict,
    config_path: Path,
):

    model_package = (
        attempt_dir
        / "model"
    )

    results_dir = (
        attempt_dir
        / "results"
    )

    if model_package.exists():

        shutil.rmtree(
            model_package
        )

    if results_dir.exists():

        shutil.rmtree(
            results_dir
        )

    model_package.mkdir(
        parents=True,
        exist_ok=False,
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    logs_dir = (
        model_package
        / "logs"
    )

    logs_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoints_source = (
        work
        / "checkpoints"
    )

    if not checkpoints_source.exists():

        raise SystemExit(
            "Candidate checkpoint directory does not exist:\n"
            f"{checkpoints_source}"
        )

    checkpoint_files = list(
        checkpoints_source.glob(
            "*.pt"
        )
    )

    if not checkpoint_files:

        raise SystemExit(
            "No candidate checkpoints found in:\n"
            f"{checkpoints_source}"
        )

    shutil.copy2(
        candidate_model,
        model_package
        / "model.model",
    )

    shutil.copytree(
        checkpoints_source,
        model_package
        / "checkpoints",
    )

    create_dataset_zip(
        training_path,
        model_package
        / "training_data.zip",
        "training.extxyz",
    )

    create_dataset_zip(
        validation_set,
        model_package
        / "validation_data.zip",
        "validation.extxyz",
    )

    create_dataset_zip(
        test_set,
        model_package
        / "test_data.zip",
        "test.extxyz",
    )

    shutil.copy2(
        config_path,
        model_package
        / "update_model.json",
    )

    promotion_ok = all(
        [
            comparison[
                "validation_target_force_met"
            ],

            comparison[
                "validation_target_energy_met"
            ],

            comparison[
                "test_target_force_met"
            ],

            comparison[
                "test_target_energy_met"
            ],
        ]
    )

    metadata = {
        "model_id":
            "MANUAL_RENAME_REQUIRED",

        "source_model":
            source_model,

        "source_checkpoint":
            source_checkpoint.name,

        "source_epoch":
            source_epoch,

        "candidate":
            comparison["candidate"],

        "workflow":
            "active_learning",

        "status":
            "READY_FOR_MANUAL_REVIEW",

        "promotion_criteria_met":
            promotion_ok,

        "files": {
            "model":
                "model.model",

            "training_data":
                "training_data.zip",

            "validation_data":
                "validation_data.zip",

            "test_data":
                "test_data.zip",

            "checkpoints":
                "checkpoints/",

            "logs":
                "logs/",

            "configuration":
                "update_model.json",

            "results":
                "../results/",
        },

        "performance": {
            key:
                comparison[key]

            for key in [
                "source_validation_force_rmse_mev_A",
                "source_validation_energy_rmse_mev_atom",
                "candidate_validation_force_rmse_mev_A",
                "candidate_validation_energy_rmse_mev_atom",
                "source_test_force_rmse_mev_A",
                "source_test_energy_rmse_mev_atom",
                "candidate_test_force_rmse_mev_A",
                "candidate_test_energy_rmse_mev_atom",
            ]
        },
    }

    (
        model_package
        / "metadata.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=4,
        )
        + "\n"
    )

    package_info = {
        "source_model":
            source_model,

        "source_checkpoint":
            source_checkpoint.name,

        "source_epoch":
            source_epoch,

        "candidate":
            comparison["candidate"],

        "status":
            "READY_FOR_MANUAL_REVIEW",

        "promotion_criteria_met":
            promotion_ok,

        "model_directory":
            str(model_package),

        "results_directory":
            str(results_dir),

        "model_file":
            "model.model",

        "configuration":
            "update_model.json",

        "training_data":
            "training_data.zip",

        "validation_data":
            "validation_data.zip",

        "test_data":
            "test_data.zip",

        "checkpoints":
            "checkpoints/",

        "logs":
            "logs/",
    }

    (
        model_package
        / "package_info.json"
    ).write_text(
        json.dumps(
            package_info,
            indent=4,
        )
        + "\n"
    )

    for source_file in (
        attempt_dir.iterdir()
    ):

        if not source_file.is_file():
            continue

        if (
            source_file.suffix.lower()
            not in {
                ".csv",
                ".json",
                ".txt",
            }
        ):

            continue

        shutil.copy2(
            source_file,
            results_dir
            / source_file.name,
        )

    if work.exists():

        for log_file in work.rglob(
            "*"
        ):

            if not log_file.is_file():
                continue

            if (
                log_file.suffix.lower()
                not in {
                    ".log",
                    ".out",
                    ".err",
                }
            ):

                continue

            relative = (
                log_file.relative_to(
                    work
                )
            )

            destination = (
                logs_dir
                / "mace_work"
                / relative
            )

            destination.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            shutil.copy2(
                log_file,
                destination,
            )

    return (
        model_package,
        results_dir,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default=str(
            ROOT
            / "configs"
            / "update_model.json"
        ),
    )

    parser.add_argument(
        "--validation",
        default="",
        help=(
            "Override validation.extxyz path "
            "from the JSON."
        ),
    )

    parser.add_argument(
        "--source-model",
        default=None,
    )

    args = parser.parse_args()

    config_path = expand_path(
        args.config
    )

    config = load_config(
        config_path
    )

    # --------------------------------------------------------
    # SOURCE MODEL
    # --------------------------------------------------------

    source = (
        args.source_model
        or
        config["source_model"]
    )

    model_dir = latest_model(
        ROOT,
        source,
    )

    (
        source_checkpoint,
        source_epoch,
    ) = find_source_checkpoint(
        model_dir
    )

    print("=" * 70)
    print("ACTIVE-LEARNING MODEL UPDATE")
    print("=" * 70)

    print(
        f"Source model      : {source}"
    )

    print(
        f"Source checkpoint : "
        f"{source_checkpoint.name}"
    )

    print(
        f"Source epoch      : "
        f"{source_epoch}"
    )

    # --------------------------------------------------------
    # VALIDATION DATASET
    # --------------------------------------------------------

    if args.validation:

        validation_path = (
            expand_path(
                args.validation
            )
        )

    else:

        data_selection = config.get(
            "data_selection",
            {},
        )

        configured_path = (
            data_selection.get(
                "validation_path"
            )
        )

        if configured_path:

            validation_path = (
                expand_path(
                    configured_path
                )
            )

        else:

            runfolder = config[
                "HPC"
            ][
                "Runfolder"
            ]

            scratch_root = Path(
                os.environ.get(
                    "MODEL_UPDATE_SCRATCH",
                    "/mnt/scratch",
                )
            )

            validation_path = (
                scratch_root
                /
                os.environ.get(
                    "USER",
                    os.environ.get(
                        "LOGNAME",
                        "unknown",
                    ),
                )
                /
                runfolder
                /
                "01_validation"
                /
                "validation"
                /
                "validation.extxyz"
            )

    if not validation_path.exists():

        raise SystemExit(
            f"Validation dataset not found:\n"
            f"{validation_path}\n\n"
            "Set data_selection.validation_path "
            "in update_model.json or use --validation."
        )

    print(
        f"Validation dataset: "
        f"{validation_path}"
    )

    # --------------------------------------------------------
    # ATTEMPT DIRECTORY
    # --------------------------------------------------------

    runfolder = config[
        "HPC"
    ][
        "Runfolder"
    ]

    scratch_root = Path(
        os.environ.get(
            "MODEL_UPDATE_SCRATCH",
            "/mnt/scratch",
        )
    )

    attempt_id = config.get(
        "attempt_id",
        "attempt_001",
    )

    attempt_dir = (
        scratch_root
        /
        os.environ.get(
            "USER",
            os.environ.get(
                "LOGNAME",
                "unknown",
            ),
        )
        /
        runfolder
        /
        "02_model_update"
        /
        attempt_id
    )

    attempt_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    status_file = (
        attempt_dir
        / "STATUS"
    )

    if status_file.exists():

        status = (
            status_file
            .read_text()
            .strip()
        )

        if status in {
            "READY_FOR_MANUAL_REVIEW",
            "MODEL_OK_USE_EXISTING",
            "NO_HIGH_ERROR_CONFIGURATIONS",
        }:

            print(
                f"Attempt already terminal: "
                f"{status}"
            )

            return 0

    # --------------------------------------------------------
    # SAVE COMPLETE VALIDATION INPUT
    # --------------------------------------------------------

    full_validation_copy = (
        attempt_dir
        / "validation.extxyz"
    )

    if not full_validation_copy.exists():

        shutil.copy2(
            validation_path,
            full_validation_copy,
        )

    # --------------------------------------------------------
    # STEP 1
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "STEP 1: SELECT COMPLETE "
        "VALIDATION/TEST TRAJECTORIES"
    )
    print("=" * 70)

    all_frames = load_frames(
        full_validation_copy
    )

    data_selection = config.get(
        "data_selection",
        {},
    )

    holdout_mode = data_selection.get(
        "holdout_selection_mode",
        "systematic",
    )

    validation_count = int(
        data_selection.get(
            "validation_trajectories",
            2,
        )
    )

    test_count = int(
        data_selection.get(
            "test_trajectories",
            1,
        )
    )
    selection_seed = data_selection.get(
    	"random_seed"
    )
 
    fixed_validation = data_selection.get(
        "validation_trajectory_ids",
        [],
    )
    
    fixed_test = data_selection.get(
        "test_trajectory_ids",
        [],
    )
    
    (
        validation_reps,
        test_reps,
        all_reps,
    ) = split_complete_trajectories(
        frames=all_frames,
        validation_count=validation_count,
        test_count=test_count,
        mode=holdout_mode,
        seed=selection_seed,
        fixed_validation=fixed_validation,
        fixed_test=fixed_test,
    )

    #selection_seed = (
    #    data_selection.get(
    #        "random_seed"
    #    )
    #)

    #(
    #    validation_reps,
    #    test_reps,
    #    all_reps,
    #) = split_complete_trajectories(
    #    frames=all_frames,
    #    validation_count=validation_count,
    #    test_count=test_count,
    #    mode=holdout_mode,
    #    seed=selection_seed,
    #)

    print()
    print(
        f"All trajectories: "
        f"{len(all_reps)}"
    )

    print(
        f"Holdout mode: "
        f"{holdout_mode}"
    )

    print()
    print(
        "VALIDATION TRAJECTORIES:"
    )

    for rep in validation_reps:

        print(
            f"  {rep}"
        )

    print()
    print(
        "TEST TRAJECTORIES:"
    )

    for rep in test_reps:

        print(
            f"  {rep}"
        )

    (
        training_pool,
        validation_set,
        test_set,
        training_pool_frames,
        validation_frames,
        test_frames,
    ) = make_dataset_splits(
        frames=all_frames,
        validation_reps=validation_reps,
        test_reps=test_reps,
        output_dir=(
            attempt_dir
            / "split"
        ),
    )

    write_trajectory_list(
        attempt_dir
        / "all_trajectories.txt",
        all_reps,
    )

    write_trajectory_list(
        attempt_dir
        / "heldout_validation_trajectories.txt",
        validation_reps,
    )

    write_trajectory_list(
        attempt_dir
        / "heldout_test_trajectories.txt",
        test_reps,
    )

    # --------------------------------------------------------
    # STEP 2
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "STEP 2: SOURCE MODEL ON "
        "ACTIVE-LEARNING POOL"
    )
    print("=" * 70)

    training_pool_results = (
        attempt_dir
        / "training_pool_results.csv"
    )

    training_pool_summary = (
        attempt_dir
        / "training_pool_summary.json"
    )

    pool_rows = evaluate_dataset(
        model_path=(
            model_dir
            / "model.model"
        ),
        dataset_path=training_pool,
        output_csv=training_pool_results,
        summary_path=training_pool_summary,
        config=config,
    )

    pool_rows = augment_result_rows(
        pool_rows,
        training_pool_frames,
    )

    write_csv(
        training_pool_results,
        pool_rows,
    )

    pool_trajectory_summary = (
        attempt_dir
        / "training_pool_trajectory_summary.csv"
    )

    pool_trajectory_rows = (
        write_trajectory_summary(
            pool_trajectory_summary,
            pool_rows,
        )
    )

    # --------------------------------------------------------
    # STEP 3
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "STEP 3: SOURCE MODEL ON "
        "HELD-OUT VALIDATION"
    )
    print("=" * 70)

    source_validation_results = (
        attempt_dir
        / "source_validation.csv"
    )

    source_validation_summary = (
        attempt_dir
        / "source_summary.json"
    )

    source_validation_rows = evaluate_dataset(
        model_path=(
            model_dir
            / "model.model"
        ),
        dataset_path=validation_set,
        output_csv=source_validation_results,
        summary_path=source_validation_summary,
        config=config,
    )

    source_validation_rows = (
        augment_result_rows(
            source_validation_rows,
            validation_frames,
        )
    )

    write_csv(
        source_validation_results,
        source_validation_rows,
    )

    source_validation_trajectory_summary = (
        attempt_dir
        / "source_validation_trajectory_summary.csv"
    )

    source_validation_trajectory_rows = (
        write_trajectory_summary(
            source_validation_trajectory_summary,
            source_validation_rows,
        )
    )

    source_summary = json.loads(
        source_validation_summary.read_text()
    )

    source_validation_force = float(
        source_summary[
            "force_rmse_mev_A"
        ]
    )

    source_validation_energy = float(
        source_summary[
            "energy_rmse_mev_atom"
        ]
    )

    print()
    print(
        "SOURCE MODEL — VALIDATION"
    )

    print(
        f"Force RMSE  : "
        f"{source_validation_force:.6f} meV/A"
    )

    print(
        f"Energy RMSE : "
        f"{source_validation_energy:.6f} meV/atom"
    )

    # --------------------------------------------------------
    # STEP 4
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "STEP 4: SOURCE MODEL ON "
        "HELD-OUT TEST"
    )
    print("=" * 70)

    source_test_results = (
        attempt_dir
        / "source_test.csv"
    )

    source_test_summary = (
        attempt_dir
        / "source_test_summary.json"
    )

    source_test_rows = evaluate_dataset(
        model_path=(
            model_dir
            / "model.model"
        ),
        dataset_path=test_set,
        output_csv=source_test_results,
        summary_path=source_test_summary,
        config=config,
    )

    source_test_rows = (
        augment_result_rows(
            source_test_rows,
            test_frames,
        )
    )

    write_csv(
        source_test_results,
        source_test_rows,
    )

    source_test_trajectory_summary = (
        attempt_dir
        / "source_test_trajectory_summary.csv"
    )

    source_test_trajectory_rows = (
        write_trajectory_summary(
            source_test_trajectory_summary,
            source_test_rows,
        )
    )

    source_test_summary_data = json.loads(
        source_test_summary.read_text()
    )

    source_test_force = float(
        source_test_summary_data[
            "force_rmse_mev_A"
        ]
    )

    source_test_energy = float(
        source_test_summary_data[
            "energy_rmse_mev_atom"
        ]
    )

    # --------------------------------------------------------
    # TARGETS
    # --------------------------------------------------------

    target_force = float(
        config[
            "validation"
        ][
            "force_rmse_target_mev_A"
        ]
    )

    target_energy = float(
        config[
            "validation"
        ][
            "energy_rmse_target_mev_atom"
        ]
    )

    # --------------------------------------------------------
    # OPTIONAL EARLY EXIT
    # --------------------------------------------------------

    if (
        source_validation_force
        <=
        target_force
        and
        source_validation_energy
        <=
        target_energy
    ):

        status = (
            "MODEL_OK_USE_EXISTING"
        )

        status_file.write_text(
            status
            +
            "\n"
        )

        print()
        print(
            "Source model already meets "
            "the validation targets."
        )

        print(
            "No model update is required."
        )

        return 0

    # --------------------------------------------------------
    # STEP 5
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "STEP 5: IDENTIFY HIGH-ERROR "
        "CONFIGURATIONS"
    )
    print("=" * 70)

    threshold = float(
        config[
            "validation"
        ][
            "high_error_force_threshold_mev_A"
        ]
    )

    high_error_rows = (
        select_high_error_rows(
            pool_rows,
            threshold,
        )
    )

    high_error_csv = (
        attempt_dir
        / "high_error.csv"
    )

    write_csv(
        high_error_csv,
        high_error_rows,
    )

    print(
        f"Force-error threshold: "
        f"{threshold:.6f} meV/A"
    )

    print(
        f"High-error configurations found: "
        f"{len(high_error_rows)}"
    )

    if not high_error_rows:

        status_file.write_text(
            "NO_HIGH_ERROR_CONFIGURATIONS\n"
        )

        print(
            "No high-error configurations found."
        )

        return 0

    # --------------------------------------------------------
    # STEP 6
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "STEP 6: SELECT NEW "
        "PROBLEMATIC TRAINING DATA"
    )
    print("=" * 70)

    training_update = config.get(
        "training_update",
        {},
    )

    new_percent = float(
        training_update.get(
            "new_data_percent",
            100.0,
        )
    )

    new_mode = training_update.get(
        "new_data_selection_mode",
        "trajectory_serial",
    )

    random_seed = (
        training_update.get(
            "random_seed",
            data_selection.get(
                "random_seed"
            ),
        )
    )

    (
        selected_problematic_rows,
        new_problematic_frames,
    ) = select_new_data(
        high_error_rows=high_error_rows,
        training_pool_frames=training_pool_frames,
        new_data_percent=new_percent,
        mode=new_mode,
        seed=(
            random_seed
            if new_mode == "random"
            else None
        ),
    )

    selected_problematic_csv = (
        attempt_dir
        / "selected_problematic.csv"
    )

    write_csv(
        selected_problematic_csv,
        selected_problematic_rows,
    )

    new_problematic = (
        attempt_dir
        / "new_problematic.extxyz"
    )

    write(
        str(new_problematic),
        new_problematic_frames,
        format="extxyz",
    )

    print(
        f"Selection mode: "
        f"{new_mode}"
    )

    print(
        f"High-error available: "
        f"{len(high_error_rows)}"
    )

    print(
        f"New data percentage: "
        f"{new_percent:.2f}%"
    )

    print(
        f"New configurations selected: "
        f"{len(new_problematic_frames)}"
    )

    if not new_problematic_frames:

        status_file.write_text(
            "NO_HIGH_ERROR_CONFIGURATIONS\n"
        )

        print(
            "No configurations were selected."
        )

        return 0

    # --------------------------------------------------------
    # STEP 7
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "STEP 7: PREPARE OLD "
        "TRAINING DATA"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # STEP 7: OLD TRAINING DATA
    #
    # Existing models may contain either:
    #
    #     train_data.zip
    #
    # or:
    #
    #     training_data.zip
    #
    # The existing model in this project uses:
    #
    #     train_data.zip
    #     valid_data.zip
    #     test_data.zip
    #
    # For model updating, train_data.zip is the original
    # training dataset and is therefore used here.
    # --------------------------------------------------------

    old_training_zip_candidates = [
        model_dir / "train_data.zip",
        model_dir / "training_data.zip",
    ]

    old_training_zip = None

    for candidate_zip in old_training_zip_candidates:

        if candidate_zip.exists():

            old_training_zip = candidate_zip

            break

    if old_training_zip is None:

        raise SystemExit(
            "Approved model has no training-data archive.\n"
            "Expected one of:\n"
            f"  {model_dir / 'train_data.zip'}\n"
            f"  {model_dir / 'training_data.zip'}"
        )

    print(
        f"Old training archive: "
        f"{old_training_zip}"
    )

    old_training_dir = (
        attempt_dir
        / "old_training"
    )

    old_training_extxyz = (
        extract_training(
            old_training_zip,
            old_training_dir,
        )
    )

    old_training_frames = (
        load_frames(
            old_training_extxyz
        )
    )

    # --------------------------------------------------------
    # STEP 8
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "STEP 8: BUILD UPDATED "
        "TRAINING DATASET"
    )
    print("=" * 70)

    training_path = (
        attempt_dir
        / "training.extxyz"
    )

    old_percent = float(
        training_update.get(
            "old_data_percent",
            100.0,
        )
    )

    old_mode = training_update.get(
        "old_data_selection_mode",
        "random",
    )

    (
        selected_old_frames,
        selected_new_frames,
        combined_frames,
    ) = build_training_dataset(
        old_frames=old_training_frames,
        new_frames=new_problematic_frames,
        old_percent=old_percent,
        new_percent=new_percent,
        old_mode=old_mode,
        new_mode=new_mode,
        seed=random_seed,
        output_path=training_path,
    )

    print(
        f"Old data available: "
        f"{len(old_training_frames)}"
    )

    print(
        f"Old data selected: "
        f"{len(selected_old_frames)}"
    )

    print(
        f"Old data mode: "
        f"{old_mode}"
    )

    print(
        f"New data selected: "
        f"{len(selected_new_frames)}"
    )

    print(
        f"New data mode: "
        f"{new_mode}"
    )

    print(
        f"Final training configurations: "
        f"{len(combined_frames)}"
    )

    selection_report = {
        "training_mode":
            training_mode,

        "source_checkpoint":
            source_checkpoint.name
            if training_mode == "restart"
            else None,

        "old_data_percent":
            old_percent,

        "old_data_selection_mode":
            old_mode,

        "new_data_percent":
            new_percent,

        "new_data_selection_mode":
            new_mode,

        "old_configurations_available":
            len(old_training_frames),

        "old_configurations_selected":
            len(selected_old_frames),

        "high_error_configurations_available":
            len(high_error_rows),

        "new_configurations_selected":
            len(selected_new_frames),

        "final_training_configurations":
            len(combined_frames),
    }

    (
        attempt_dir
        / "training_selection_summary.json"
    ).write_text(
        json.dumps(
            selection_report,
            indent=4,
        )
        +
        "\n"
    )

    # --------------------------------------------------------
    # STEP 9
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "STEP 9: TRAIN "
        "CANDIDATE MACE MODEL"
    )
    print("=" * 70)

    work = (
        attempt_dir
        / "mace_work"
    )

    work.mkdir(
        parents=True,
        exist_ok=True,
    )

    training_mode = str(
        config.get(
            "training_mode",
            config.get(
                "mace",
                {},
            ).get(
                "training_mode",
                "restart",
            ),
        )
    ).strip().lower()

    if training_mode not in {
        "restart",
        "scratch",
    }:
        raise SystemExit(
            "training_mode must be either 'restart' or 'scratch'.\n"
            f"Received: {training_mode}"
        )

    print()
    print(f"MACE training mode: {training_mode}")

    work = (
        attempt_dir
        / "mace_work"
    )

    work.mkdir(
        parents=True,
        exist_ok=True,
    )

    candidate_checkpoints = (
        work
        / "checkpoints"
    )

    if training_mode == "restart":

        if not candidate_checkpoints.exists():
            candidate_checkpoints.mkdir(
                parents=True,
                exist_ok=True,
            )

        selected_source_copy = (
            candidate_checkpoints
            / source_checkpoint.name
        )

        if not list(candidate_checkpoints.glob("*.pt")):

            shutil.copy2(
                source_checkpoint,
                selected_source_copy,
            )

            print(
                "Copied selected source checkpoint "
                "to candidate work directory:"
            )
            print(f"  {selected_source_copy}")

        else:

            print(
                "Existing candidate checkpoints preserved "
                "for restart/timeout continuation."
            )

            for checkpoint_file in sorted(
                candidate_checkpoints.glob("*.pt")
            ):
                print(f"  {checkpoint_file.name}")

    else:

        if candidate_checkpoints.exists():
            shutil.rmtree(candidate_checkpoints)

        print(
            "Scratch mode selected: no source checkpoint "
            "will be used."
        )

    candidate = (
        f"{source}_candidate_{attempt_id}"
    )

    train_command = [
        sys.executable,
        str(
            ROOT
            / "train_mace.py"
        ),
        "--train",
        str(training_path),
        "--valid",
        str(validation_set),
        "--name",
        candidate,
        "--work-dir",
        str(work),
        "--device",
        config[
            "mace"
        ][
            "device"
        ],
    ]

    if training_mode == "restart":
        train_command.append("--restart")

    run_command(train_command)

    # --------------------------------------------------------
    # STEP 10
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "STEP 10: LOCATE "
        "CANDIDATE MODEL"
    )
    print("=" * 70)

    exact_candidates = [
        work / f"{candidate}.model",
        work / "checkpoints" / f"{candidate}.model",
    ]

    candidate_model_source = next(
        (
            path
            for path in exact_candidates
            if path.exists()
        ),
        None,
    )

    if candidate_model_source is None:

        model_candidates = [
            path
            for path in sorted(
                work.rglob("*.model")
            )
            if (
                candidate in path.stem
                and not path.name.endswith("_compiled.model")
                and not path.name.endswith("_stagetwo.model")
            )
        ]

        if len(model_candidates) == 1:
            candidate_model_source = model_candidates[0]

        elif len(model_candidates) > 1:

            checkpoint_candidates = [
                path
                for path in model_candidates
                if path.parent == (work / "checkpoints")
            ]

            if len(checkpoint_candidates) == 1:
                candidate_model_source = checkpoint_candidates[0]
            else:
                raise SystemExit(
                    "More than one possible candidate MACE model "
                    "was found. The workflow will not guess.\n\n"
                    +
                    "\n".join(
                        f"  {path}"
                        for path in model_candidates
                    )
                )

        else:

            raise SystemExit(
                "MACE did not produce a candidate model.\n\n"
                f"Expected candidate name containing: {candidate}\n"
                f"Work directory: {work}\n\n"
                "Available .model files are:\n"
                +
                "\n".join(
                    str(path)
                    for path in sorted(
                        work.rglob("*.model")
                    )
                )
            )

    print()
    print("MACE-selected candidate model:")
    print(f"  {candidate_model_source}")

    candidate_model = (
        attempt_dir
        / "candidate.model"
    )

    shutil.copy2(
        candidate_model_source,
        candidate_model,
    )

    print(
        f"Candidate model: "
        f"{candidate_model}"
    )

    # --------------------------------------------------------
    # STEP 11
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "STEP 11: CANDIDATE ON "
        "SAME VALIDATION TRAJECTORIES"
    )
    print("=" * 70)

    candidate_validation_results = (
        attempt_dir
        / "candidate_validation.csv"
    )

    candidate_validation_summary = (
        attempt_dir
        / "candidate_summary.json"
    )

    candidate_validation_rows = (
        evaluate_dataset(
            model_path=candidate_model,
            dataset_path=validation_set,
            output_csv=(
                candidate_validation_results
            ),
            summary_path=(
                candidate_validation_summary
            ),
            config=config,
        )
    )

    candidate_validation_rows = (
        augment_result_rows(
            candidate_validation_rows,
            validation_frames,
        )
    )

    write_csv(
        candidate_validation_results,
        candidate_validation_rows,
    )

    candidate_validation_trajectory_summary = (
        attempt_dir
        /
        "candidate_validation_trajectory_summary.csv"
    )

    candidate_validation_trajectory_rows = (
        write_trajectory_summary(
            candidate_validation_trajectory_summary,
            candidate_validation_rows,
        )
    )

    candidate_summary = json.loads(
        candidate_validation_summary.read_text()
    )

    candidate_validation_force = float(
        candidate_summary[
            "force_rmse_mev_A"
        ]
    )

    candidate_validation_energy = float(
        candidate_summary[
            "energy_rmse_mev_atom"
        ]
    )

    # --------------------------------------------------------
    # STEP 12
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "STEP 12: CANDIDATE ON "
        "SAME TEST TRAJECTORIES"
    )
    print("=" * 70)

    candidate_test_results = (
        attempt_dir
        / "candidate_test.csv"
    )

    candidate_test_summary = (
        attempt_dir
        / "candidate_test_summary.json"
    )

    candidate_test_rows = (
        evaluate_dataset(
            model_path=candidate_model,
            dataset_path=test_set,
            output_csv=candidate_test_results,
            summary_path=candidate_test_summary,
            config=config,
        )
    )

    candidate_test_rows = (
        augment_result_rows(
            candidate_test_rows,
            test_frames,
        )
    )

    write_csv(
        candidate_test_results,
        candidate_test_rows,
    )

    candidate_test_trajectory_summary = (
        attempt_dir
        /
        "candidate_test_trajectory_summary.csv"
    )

    candidate_test_trajectory_rows = (
        write_trajectory_summary(
            candidate_test_trajectory_summary,
            candidate_test_rows,
        )
    )

    candidate_test_summary_data = json.loads(
        candidate_test_summary.read_text()
    )

    candidate_test_force = float(
        candidate_test_summary_data[
            "force_rmse_mev_A"
        ]
    )

    candidate_test_energy = float(
        candidate_test_summary_data[
            "energy_rmse_mev_atom"
        ]
    )

    # --------------------------------------------------------
    # STEP 13
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "STEP 13: BEFORE/AFTER "
        "COMPARISON"
    )
    print("=" * 70)

    validation_force_improvement = (
        (
            source_validation_force
            -
            candidate_validation_force
        )
        /
        source_validation_force
        *
        100.0
        if source_validation_force
        else 0.0
    )

    validation_energy_improvement = (
        (
            source_validation_energy
            -
            candidate_validation_energy
        )
        /
        source_validation_energy
        *
        100.0
        if source_validation_energy
        else 0.0
    )

    test_force_improvement = (
        (
            source_test_force
            -
            candidate_test_force
        )
        /
        source_test_force
        *
        100.0
        if source_test_force
        else 0.0
    )

    test_energy_improvement = (
        (
            source_test_energy
            -
            candidate_test_energy
        )
        /
        source_test_energy
        *
        100.0
        if source_test_energy
        else 0.0
    )

    comparison = {

        "source_model":
            source,

        "source_checkpoint":
            source_checkpoint.name,

        "source_epoch":
            source_epoch,

        "training_mode":
            training_mode,

        "candidate":
            candidate,

        "holdout_selection_mode":
            holdout_mode,

        "validation_trajectories":
            validation_reps,

        "test_trajectories":
            test_reps,

        "source_validation_force_rmse_mev_A":
            source_validation_force,

        "source_validation_energy_rmse_mev_atom":
            source_validation_energy,

        "candidate_validation_force_rmse_mev_A":
            candidate_validation_force,

        "candidate_validation_energy_rmse_mev_atom":
            candidate_validation_energy,

        "source_test_force_rmse_mev_A":
            source_test_force,

        "source_test_energy_rmse_mev_atom":
            source_test_energy,

        "candidate_test_force_rmse_mev_A":
            candidate_test_force,

        "candidate_test_energy_rmse_mev_atom":
            candidate_test_energy,

        "validation_force_improvement_percent":
            validation_force_improvement,

        "validation_energy_improvement_percent":
            validation_energy_improvement,

        "test_force_improvement_percent":
            test_force_improvement,

        "test_energy_improvement_percent":
            test_energy_improvement,

        "validation_target_force_met":
            (
                candidate_validation_force
                <=
                target_force
            ),

        "validation_target_energy_met":
            (
                candidate_validation_energy
                <=
                target_energy
            ),

        "test_target_force_met":
            (
                candidate_test_force
                <=
                target_force
            ),

        "test_target_energy_met":
            (
                candidate_test_energy
                <=
                target_energy
            ),
    }

    comparison_path = (
        attempt_dir
        / "comparison.json"
    )

    comparison_path.write_text(
        json.dumps(
            comparison,
            indent=4,
        )
        +
        "\n"
    )

    # --------------------------------------------------------
    # STEP 14
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "STEP 14: CREATE "
        "TRAJECTORY-WISE RESULTS"
    )
    print("=" * 70)

    validation_before_after = []

    candidate_validation_by_index = {
        int(
            row[
                "configuration"
            ]
        ):
            row

        for row
        in candidate_validation_rows
    }

    for row in source_validation_rows:

        index = int(
            row[
                "configuration"
            ]
        )

        candidate_row = (
            candidate_validation_by_index.get(
                index,
                {},
            )
        )

        validation_before_after.append(
            {
                "configuration":
                    index,

                "trajectory":
                    row[
                        "trajectory"
                    ],

                "timestep":
                    row[
                        "timestep"
                    ],

                "source_force_rmse_mev_A":
                    float(
                        row[
                            "force_rmse_mev_A"
                        ]
                    ),

                "candidate_force_rmse_mev_A":
                    float(
                        candidate_row.get(
                            "force_rmse_mev_A",
                            float("nan"),
                        )
                    ),

                "source_energy_error_mev_atom":
                    float(
                        row[
                            "energy_error_mev_atom"
                        ]
                    ),

                "candidate_energy_error_mev_atom":
                    float(
                        candidate_row.get(
                            "energy_error_mev_atom",
                            float("nan"),
                        )
                    ),
            }
        )

    test_before_after = []

    candidate_test_by_index = {
        int(
            row[
                "configuration"
            ]
        ):
            row

        for row
        in candidate_test_rows
    }

    for row in source_test_rows:

        index = int(
            row[
                "configuration"
            ]
        )

        candidate_row = (
            candidate_test_by_index.get(
                index,
                {},
            )
        )

        test_before_after.append(
            {
                "configuration":
                    index,

                "trajectory":
                    row[
                        "trajectory"
                    ],

                "timestep":
                    row[
                        "timestep"
                    ],

                "source_force_rmse_mev_A":
                    float(
                        row[
                            "force_rmse_mev_A"
                        ]
                    ),

                "candidate_force_rmse_mev_A":
                    float(
                        candidate_row.get(
                            "force_rmse_mev_A",
                            float("nan"),
                        )
                    ),

                "source_energy_error_mev_atom":
                    float(
                        row[
                            "energy_error_mev_atom"
                        ]
                    ),

                "candidate_energy_error_mev_atom":
                    float(
                        candidate_row.get(
                            "energy_error_mev_atom",
                            float("nan"),
                        )
                    ),
            }
        )

    validation_before_after_csv = (
        attempt_dir
        /
        "validation_before_after.csv"
    )

    test_before_after_csv = (
        attempt_dir
        /
        "test_before_after.csv"
    )

    write_csv(
        validation_before_after_csv,
        validation_before_after,
    )

    write_csv(
        test_before_after_csv,
        test_before_after,
    )

    trajectory_excel = (
        attempt_dir
        /
        "trajectory_error_results.xlsx"
    )

    create_excel_workbook(
        trajectory_excel,
        {
            "validation_before_after":
                validation_before_after,

            "test_before_after":
                test_before_after,

            "validation_summary_before":
                source_validation_trajectory_rows,

            "validation_summary_after":
                candidate_validation_trajectory_rows,

            "test_summary_before":
                source_test_trajectory_rows,

            "test_summary_after":
                candidate_test_trajectory_rows,

            "training_pool_summary":
                pool_trajectory_rows,

            "selected_problematic":
                selected_problematic_rows,
        },
    )

    # --------------------------------------------------------
    # STEP 15
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "STEP 15: PACKAGE "
        "MODEL AND RESULTS"
    )
    print("=" * 70)

    (
        model_package,
        results_dir,
    ) = package_candidate(
        attempt_dir=attempt_dir,
        candidate_model=candidate_model,
        work=work,
        source_model=source,
        source_checkpoint=source_checkpoint,
        source_epoch=source_epoch,
        training_path=training_path,
        validation_set=validation_set,
        test_set=test_set,
        comparison=comparison,
        config_path=config_path,
    )

    status_file.write_text(
        "READY_FOR_MANUAL_REVIEW\n"
    )

    print()
    print("=" * 70)
    print(
        "MODEL UPDATE COMPLETE"
    )
    print("=" * 70)

    print(
        json.dumps(
            comparison,
            indent=2,
        )
    )

    print()
    print(
        f"Candidate model package:\n"
        f"{model_package}"
    )

    print()
    print(
        f"Results directory:\n"
        f"{results_dir}"
    )

    print()
    print(
        f"Trajectory Excel file:\n"
        f"{trajectory_excel}"
    )

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "The candidate has NOT been automatically "
        "promoted to models/."
    )

    return 0


if __name__ == "__main__":

    raise SystemExit(
        main()
    )