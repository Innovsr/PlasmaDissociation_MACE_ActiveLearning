#!/usr/bin/env python3

"""
Build the updated MACE training dataset.

OLD DATA:
    Can be selected systematically or randomly.

NEW DATA:
    Can be selected in trajectory/timestep order or randomly.

For systematic new-data selection:

    rep-1 -> timestep order
    rep-2 -> timestep order
    rep-3 -> timestep order
    ...

No random seed is required unless a random selection mode is used.
"""

from __future__ import annotations

import argparse
import random

from ase.io import read, write


# ============================================================
# ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description="Build updated MACE training dataset."
)

parser.add_argument(
    "--old",
    required=True,
)

parser.add_argument(
    "--new",
    required=True,
)

parser.add_argument(
    "--output",
    required=True,
)

parser.add_argument(
    "--old-percent",
    type=float,
    required=True,
)

parser.add_argument(
    "--new-percent",
    type=float,
    required=True,
)

parser.add_argument(
    "--old-selection-mode",
    choices=[
        "random",
        "systematic",
    ],
    default="random",
)

parser.add_argument(
    "--new-selection-mode",
    choices=[
        "random",
        "trajectory_serial",
    ],
    default="trajectory_serial",
)

parser.add_argument(
    "--seed",
    type=int,
    default=None,
)


args = parser.parse_args()


# ============================================================
# CHECK
# ============================================================

if not 0 <= args.old_percent <= 100:

    raise SystemExit(
        "ERROR: old-percent must be between 0 and 100."
    )


if not 0 <= args.new_percent <= 100:

    raise SystemExit(
        "ERROR: new-percent must be between 0 and 100."
    )


random_mode_used = (
    args.old_selection_mode == "random"
    or
    args.new_selection_mode == "random"
)


if random_mode_used and args.seed is None:

    raise SystemExit(
        "ERROR: --seed is required when a random "
        "selection mode is used."
    )


# ============================================================
# HELPERS
# ============================================================

def get_rep(frame):

    return str(
        frame.info.get(
            "rep",
            frame.info.get(
                "trajectory",
                "unknown",
            ),
        )
    )


def rep_number(frame):

    rep = get_rep(frame)

    try:

        return int(
            rep.split("-")[-1]
        )

    except Exception:

        return 999999


def get_timestep(frame, index):

    for key in (
        "timestep",
        "Timestep",
        "step",
        "Step",
    ):

        if key in frame.info:

            try:

                return float(
                    frame.info[key]
                )

            except Exception:

                pass

    # If timestep metadata does not exist,
    # preserve the EXTXYZ configuration order.
    return float(index)


def systematic_order(frames):

    indexed = list(
        enumerate(frames)
    )

    indexed.sort(
        key=lambda item: (
            rep_number(item[1]),
            get_timestep(
                item[1],
                item[0],
            ),
            item[0],
        )
    )

    return [
        frame
        for _, frame
        in indexed
    ]


# ============================================================
# READ DATA
# ============================================================

print()
print("=" * 70)
print("BUILD UPDATED TRAINING DATASET")
print("=" * 70)

print(
    f"Old dataset : {args.old}"
)

print(
    f"New dataset : {args.new}"
)

old = read(
    args.old,
    index=":",
)

new = read(
    args.new,
    index=":",
)

old_total = len(old)
new_total = len(new)

print()
print(
    f"Old configurations available : {old_total}"
)

print(
    f"New configurations available : {new_total}"
)


# ============================================================
# NUMBER TO SELECT
# ============================================================

old_number = round(
    old_total
    * args.old_percent
    / 100.0
)

new_number = round(
    new_total
    * args.new_percent
    / 100.0
)


# ============================================================
# RANDOM GENERATOR
# ============================================================

rng = None

if random_mode_used:

    rng = random.Random(
        args.seed
    )


# ============================================================
# OLD DATA
# ============================================================

if args.old_selection_mode == "random":

    selected_old = rng.sample(
        old,
        min(
            old_number,
            old_total,
        ),
    )

else:

    ordered_old = systematic_order(
        old
    )

    selected_old = ordered_old[
        :old_number
    ]


# ============================================================
# NEW DATA
# ============================================================

if args.new_selection_mode == "random":

    selected_new = rng.sample(
        new,
        min(
            new_number,
            new_total,
        ),
    )

else:

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # Keep problematic configurations in:
    #
    #     trajectory order
    #         then
    #     timestep order
    #
    # before applying new_data_percent.
    # --------------------------------------------------------

    ordered_new = systematic_order(
        new
    )

    selected_new = ordered_new[
        :new_number
    ]


# ============================================================
# COMBINE
# ============================================================

# ------------------------------------------------------------
# Do NOT shuffle when the new-data selection is systematic.
#
# This preserves:
#
#     old data
#     +
#     rep-1 problematic frames
#     +
#     rep-2 problematic frames
#     +
#     rep-3 problematic frames
#     ...
#
# If random selection is explicitly requested for the new data,
# randomisation is allowed.
# ------------------------------------------------------------

training_data = (
    selected_old
    +
    selected_new
)


if (
    args.old_selection_mode == "random"
    and
    args.new_selection_mode == "random"
):

    rng.shuffle(
        training_data
    )


# ============================================================
# WRITE
# ============================================================

write(
    args.output,
    training_data,
    format="extxyz",
)


# ============================================================
# REPORT
# ============================================================

print()
print("=" * 70)
print("TRAINING DATASET CREATED")
print("=" * 70)

print(
    f"Output file : {args.output}"
)

print()

print(
    f"Old available  : {old_total}"
)

print(
    f"Old selected   : {len(selected_old)}"
)

print(
    f"Old mode       : "
    f"{args.old_selection_mode}"
)

print()

print(
    f"New available  : {new_total}"
)

print(
    f"New selected   : {len(selected_new)}"
)

print(
    f"New mode       : "
    f"{args.new_selection_mode}"
)

print()

print(
    f"Total training configurations : "
    f"{len(training_data)}"
)

print("=" * 70)
