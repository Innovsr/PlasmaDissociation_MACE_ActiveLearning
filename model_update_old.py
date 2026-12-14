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

