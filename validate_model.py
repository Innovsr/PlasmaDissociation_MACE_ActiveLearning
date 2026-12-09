
#!/usr/bin/env python3

import argparse
import csv
import json
import sys

import numpy as np

from ase.io import iread
from mace.calculators import MACECalculator


EV2MEV = 1000.0


# ============================================================
# HELPERS
# ============================================================

def get_rep(atoms):

    return str(
        atoms.info.get(
            "rep",
            atoms.info.get(
                "trajectory",
                "unknown",
            ),
        )
    )


def get_timestep(atoms, index):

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

    return float(index)


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True,
    )

    parser.add_argument(
        "--validation",
        required=True,
    )

    parser.add_argument(
        "--output",
        default="validation_results.csv",
    )

    parser.add_argument(
        "--device",
        default="cpu",
    )

    parser.add_argument(
        "--default-dtype",
        default="float64",
    )

    parser.add_argument(
        "--summary",
        default="",
    )

    parser.add_argument(
        "--progress-interval",
        type=int,
        default=500,
        help=(
            "Print progress every N configurations. "
            "Default: 500."
        ),
    )

    args = parser.parse_args()


    # ========================================================
    # START
    # ========================================================

    print()
    print(
        "============================================================",
        flush=True,
    )

    print(
        "MACE VALIDATION",
        flush=True,
    )

    print(
        "============================================================",
        flush=True,
    )

    print(
        f"Model      : {args.model}",
        flush=True,
    )

    print(
        f"Validation : {args.validation}",
        flush=True,
    )

    print(
        f"Output     : {args.output}",
        flush=True,
    )

    print(
        f"Device     : {args.device}",
        flush=True,
    )

    print(
        f"Dtype      : {args.default_dtype}",
        flush=True,
    )

    print(
        f"Progress   : every {args.progress_interval} configurations",
        flush=True,
    )

    print(
        "============================================================",
        flush=True,
    )


    if args.progress_interval <= 0:

        raise SystemExit(
            "--progress-interval must be greater than zero."
        )


    # ========================================================
    # CREATE MACE CALCULATOR
    # ========================================================

    print(
        "Loading MACE model...",
        flush=True,
    )

    calc = MACECalculator(
        model_paths=args.model,
        device=args.device,
        default_dtype=args.default_dtype,
    )

    print(
        "MACE model loaded.",
        flush=True,
    )


    # ========================================================
    # CSV SETUP
    # ========================================================

    fieldnames = [
        "configuration",
        "trajectory",
        "timestep",
        "n_atoms",
        "energy_error_mev_atom",
        "abs_energy_error_mev_atom",
        "force_rmse_mev_A",
        "max_force_error_mev_A",
    ]


    # Open the output immediately.
    #
    # This is important because the file will now exist while
    # validation is still running.
    output_file = open(
        args.output,
        "w",
        newline="",
        buffering=1,
    )

    writer = csv.DictWriter(
        output_file,
        fieldnames=fieldnames,
    )

    writer.writeheader()

    output_file.flush()


    # ========================================================
    # RUNNING METRICS
    # ========================================================

    n_configurations = 0

    energy_squared_error_sum = 0.0

    force_squared_error_sum = 0.0

    force_component_count = 0


    # ========================================================
    # EVALUATE
    # ========================================================

    print(
        "Starting configuration evaluation...",
        flush=True,
    )

    try:

        for index, atoms in enumerate(
            iread(
                args.validation,
                index=":",
            )
        ):

            # ------------------------------------------------
            # CHECK REFERENCE DATA
            # ------------------------------------------------

            if (
                "REF_energy"
                not in atoms.info
                or
                "REF_forces"
                not in atoms.arrays
            ):

                raise KeyError(
                    "Missing REF_energy or REF_forces "
                    f"in configuration {index}"
                )


            # ------------------------------------------------
            # ASSIGN CALCULATOR
            # ------------------------------------------------

            atoms.calc = calc


            # ------------------------------------------------
            # ENERGY
            # ------------------------------------------------

            ref_energy = (
                float(
                    atoms.info[
                        "REF_energy"
                    ]
                )
                /
                len(atoms)
            )

            pred_energy = (
                float(
                    atoms.get_potential_energy()
                )
                /
                len(atoms)
            )


            energy_error = (
                pred_energy
                -
                ref_energy
            ) * EV2MEV

            abs_energy_error = abs(
                energy_error
            )


            # ------------------------------------------------
            # FORCES
            # ------------------------------------------------

            ref_forces = np.asarray(
                atoms.arrays[
                    "REF_forces"
                ],
                dtype=float,
            )

            pred_forces = np.asarray(
                atoms.get_forces(),
                dtype=float,
            )


            force_difference = (
                pred_forces
                -
                ref_forces
            )


            force_error = (
                np.sqrt(
                    np.mean(
                        force_difference
                        ** 2
                    )
                )
                *
                EV2MEV
            )


            max_force_error = (
                np.max(
                    np.abs(
                        force_difference
                    )
                )
                *
                EV2MEV
            )


            # ------------------------------------------------
            # WRITE CONFIGURATION RESULT IMMEDIATELY
            # ------------------------------------------------

            row = {
                "configuration":
                    index,

                "trajectory":
                    get_rep(
                        atoms
                    ),

                "timestep":
                    get_timestep(
                        atoms,
                        index,
                    ),

                "n_atoms":
                    len(atoms),

                "energy_error_mev_atom":
                    energy_error,

                "abs_energy_error_mev_atom":
                    abs_energy_error,

                "force_rmse_mev_A":
                    force_error,

                "max_force_error_mev_A":
                    max_force_error,
            }


            writer.writerow(
                row
            )

            output_file.flush()


            # ------------------------------------------------
            # UPDATE RUNNING METRICS
            # ------------------------------------------------

            energy_squared_error_sum += (
                energy_error
                /
                EV2MEV
            ) ** 2

            force_squared_error_sum += (
                np.sum(
                    force_difference
                    ** 2
                )
            )

            force_component_count += (
                force_difference.size
            )

            n_configurations += 1


            # ------------------------------------------------
            # PROGRESS REPORT
            # ------------------------------------------------

            if (
                n_configurations
                %
                args.progress_interval
                == 0
            ):

                current_energy_rmse = (
                    np.sqrt(
                        energy_squared_error_sum
                        /
                        n_configurations
                    )
                    *
                    EV2MEV
                )

                current_force_rmse = (
                    np.sqrt(
                        force_squared_error_sum
                        /
                        force_component_count
                    )
                    *
                    EV2MEV
                )

                print(
                    f"Progress: "
                    f"{n_configurations} configurations | "
                    f"Energy RMSE: "
                    f"{current_energy_rmse:.3f} meV/atom | "
                    f"Force RMSE: "
                    f"{current_force_rmse:.3f} meV/A",
                    flush=True,
                )


    finally:

        output_file.flush()

        output_file.close()


    # ========================================================
    # CHECK FOR EMPTY DATASET
    # ========================================================

    if n_configurations == 0:

        raise SystemExit(
            "No configurations were found in the validation dataset."
        )


    # ========================================================
    # OVERALL METRICS
    # ========================================================

    energy_rmse = (
        np.sqrt(
            energy_squared_error_sum
            /
            n_configurations
        )
        *
        EV2MEV
    )


    force_rmse = (
        np.sqrt(
            force_squared_error_sum
            /
            force_component_count
        )
        *
        EV2MEV
    )


    # ========================================================
    # SUMMARY
    # ========================================================

    summary = {

        "energy_rmse_mev_atom":
            float(
                energy_rmse
            ),

        "force_rmse_mev_A":
            float(
                force_rmse
            ),

        "n_configurations":
            int(
                n_configurations
            ),
    }


    if args.summary:

        with open(
            args.summary,
            "w",
        ) as f:

            json.dump(
                summary,
                f,
                indent=4,
            )

        print(
            f"Summary written to: "
            f"{args.summary}",
            flush=True,
        )


    # ========================================================
    # FINAL OUTPUT
    # ========================================================

    print()
    print(
        "============================================================",
        flush=True,
    )

    print(
        "MACE VALIDATION COMPLETE",
        flush=True,
    )

    print(
        "============================================================",
        flush=True,
    )

    print(
        f"Configurations : "
        f"{n_configurations}",
        flush=True,
    )

    print(
        f"Energy RMSE    : "
        f"{energy_rmse:.3f} meV/atom",
        flush=True,
    )

    print(
        f"Force RMSE     : "
        f"{force_rmse:.3f} meV/A",
        flush=True,
    )

    print(
        f"Results        : "
        f"{args.output}",
        flush=True,
    )

    if args.summary:

        print(
            f"Summary        : "
            f"{args.summary}",
            flush=True,
        )

    print(
        "============================================================",
        flush=True,
    )

    return 0


if __name__ == "__main__":

    raise SystemExit(
        main()
    )
