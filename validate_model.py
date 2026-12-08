#!/usr/bin/env python3

import argparse
import csv
import json

import numpy as np

from ase.io import read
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

    args = parser.parse_args()


    # ========================================================
    # READ DATA
    # ========================================================

    frames = read(
        args.validation,
        index=":",
    )

    calc = MACECalculator(
        model_paths=args.model,
        device=args.device,
        default_dtype=args.default_dtype,
    )


    rows = []

    energy_ref = []
    energy_pred = []

    force_ref = []
    force_pred = []


    # ========================================================
    # EVALUATE
    # ========================================================

    for index, atoms in enumerate(
        frames
    ):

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


        atoms.calc = calc


        ref_energy = (
            float(
                atoms.info[
                    "REF_energy"
                ]
            )
            / len(atoms)
        )

        pred_energy = (
            float(
                atoms.get_potential_energy()
            )
            / len(atoms)
        )


        ref_forces = np.asarray(
            atoms.arrays[
                "REF_forces"
            ]
        )

        pred_forces = np.asarray(
            atoms.get_forces()
        )


        force_error = (
            np.sqrt(
                np.mean(
                    (
                        pred_forces
                        -
                        ref_forces
                    ) ** 2
                )
            )
            * EV2MEV
        )


        energy_error = (
            pred_energy
            -
            ref_energy
        ) * EV2MEV


        max_force_error = (
            np.max(
                np.abs(
                    pred_forces
                    -
                    ref_forces
                )
            )
            * EV2MEV
        )


        rows.append(
            {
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
                    abs(
                        energy_error
                    ),

                "force_rmse_mev_A":
                    force_error,

                "max_force_error_mev_A":
                    max_force_error,
            }
        )


        energy_ref.append(
            ref_energy
        )

        energy_pred.append(
            pred_energy
        )

        force_ref.append(
            ref_forces.ravel()
        )

        force_pred.append(
            pred_forces.ravel()
        )


    # ========================================================
    # OVERALL METRICS
    # ========================================================

    energy_ref = np.asarray(
        energy_ref
    )

    energy_pred = np.asarray(
        energy_pred
    )

    force_ref = np.concatenate(
        force_ref
    )

    force_pred = np.concatenate(
        force_pred
    )


    energy_rmse = (
        np.sqrt(
            np.mean(
                (
                    energy_pred
                    -
                    energy_ref
                ) ** 2
            )
        )
        * EV2MEV
    )


    force_rmse = (
        np.sqrt(
            np.mean(
                (
                    force_pred
                    -
                    force_ref
                ) ** 2
            )
        )
        * EV2MEV
    )


    # ========================================================
    # WRITE CSV
    # ========================================================

    with open(
        args.output,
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

        writer.writerows(
            rows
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
            len(frames),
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
        f"Energy RMSE: "
        f"{energy_rmse:.3f} meV/atom"
    )

    print(
        f"Force RMSE : "
        f"{force_rmse:.3f} meV/A"
    )

    print(
        f"Per-configuration results: "
        f"{args.output}"
    )


if __name__ == "__main__":

    main()
