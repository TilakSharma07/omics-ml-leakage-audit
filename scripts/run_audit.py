#!/usr/bin/env python3
"""Run the full leakage audit: two tasks, four protocols, external validation.

Writes results/ and figures/. Assumes the three series matrices are already in
data/raw/ (see scripts/download_cohorts.py).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from leakage_audit import figures as F  # noqa: E402
from leakage_audit.load import align_cohorts, load_series_matrix  # noqa: E402
from leakage_audit.pipelines import (  # noqa: E402
    N_REPEATS,
    external_validation,
    protocol_contrasts,
    repeated_comparison,
    run_protocol,
)
from leakage_audit.tasks import smoking_task, tissue_task  # noqa: E402

RAW = Path("data/raw")
RESULTS = Path("results")
FIGURES = Path("figures")

# Which cohort supplies the external test set for each task. The tissue task
# uses GSE18842 (same platform family, tumour/normal design); the smoking task
# needs a cohort annotated with smoking status, which GSE18842 is not.
EXTERNAL = {
    "tissue": "GSE18842",
    "smoking": "GSE31210",
    "smoking_paired": "GSE31210",
}

# Three tasks, because the two leakage modes need different conditions to be
# visible and no single task provides both:
#
#   tissue          saturated (AUC 1.0 everywhere). A negative control: leakage
#                   inflates by borrowing headroom, and there is none.
#   smoking         hard, tumour samples only. Removes the tissue confound, but
#                   one sample per patient, so *no* patient is paired and the
#                   group-leak protocol has nothing to leak -- with unique
#                   groups, patient-level k-fold reduces to ordinary k-fold.
#   smoking_paired  hard, both tissue types. Restores the pairing, so the
#                   group-leak protocol can actually split a patient across the
#                   fold boundary. This is the only task where its contrast
#                   means what its name says.
#
# Reporting the group-leak contrast on `smoking` alone would be a mistake we
# nearly made: it came out at +0.021 with p = 0.045, which reads as a small
# real leak and is in fact fold-geometry noise.
TASKS = ("tissue", "smoking", "smoking_paired")


def cohort_path(accession: str) -> Path:
    return RAW / f"{accession}_series_matrix.txt.gz"


def builder_for(name: str):
    if name == "tissue":
        return tissue_task
    if name == "smoking":
        return smoking_task
    if name == "smoking_paired":
        # Keeping the adjacent-normal samples restores patient pairing, at the
        # cost of admitting tissue type as a confound. That trade is the point:
        # this task exists to make the group leak measurable, not to give the
        # best smoking classifier.
        return lambda cohort: smoking_task(cohort, tumour_only=False)
    raise ValueError(f"unknown task {name!r}")


def build_tasks(train_accession: str):
    train = load_series_matrix(cohort_path(train_accession))
    tasks = {}
    for name in TASKS:
        external_cohort = load_series_matrix(cohort_path(EXTERNAL[name]))
        # Align before building the tasks: both sides must end up on identical,
        # identically ordered probes or the external estimate is meaningless.
        a, b = align_cohorts(train, external_cohort)
        builder = builder_for(name)
        tasks[name] = (builder(a), builder(b))
    return tasks


def cohort_discriminability(train_task, external_task, n_features: int) -> float:
    """AUC for predicting which study a sample came from.

    A high value means the two cohorts are separable on batch alone, which
    bounds how much of any external drop can be attributed to the model.
    """
    X = np.vstack([train_task.X, external_task.X])
    y = np.r_[np.zeros(len(train_task.y)), np.ones(len(external_task.y))]
    result = run_protocol("leaky_scaling", X, y.astype(int), n_features=n_features)
    return float(result.mean_auc)


def permutation_null(train_task, external_task, n_permutations: int, seed: int):
    """Label-permuted external AUCs: the band an honest estimate must clear."""
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_permutations):
        y_shuffled = rng.permutation(external_task.y)
        aucs.append(
            external_validation(
                train_task.X, train_task.y, external_task.X, y_shuffled
            )["auc"]
        )
    return np.quantile(aucs, [0.025, 0.975]).tolist()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="GSE10072", help="training cohort accession")
    parser.add_argument("--repeats", type=int, default=N_REPEATS)
    parser.add_argument("--permutations", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)

    tasks = build_tasks(args.train)

    repeated: dict[str, pd.DataFrame] = {}
    contrasts: dict[str, pd.DataFrame] = {}
    external: dict[str, dict] = {}

    for name, (train_task, external_task) in tasks.items():
        print(f"[{name}] {train_task.summary()}")

        rep = repeated_comparison(
            train_task.X, train_task.y, groups=train_task.groups,
            n_repeats=args.repeats,
        )
        repeated[name] = rep
        rep.to_csv(RESULTS / f"repeated_{name}.csv", index=False)

        con = protocol_contrasts(rep)
        contrasts[name] = con
        con.to_csv(RESULTS / f"contrasts_{name}.csv")

        ext = external_validation(
            train_task.X, train_task.y, external_task.X, external_task.y
        )
        external[name] = {
            "task": train_task.summary(),
            "external_cohort": external_task.summary(),
            "external": ext,
        }
        print(f"[{name}] external AUC {ext['auc']:.3f} on {external_task.cohort}")

    (RESULTS / "external.json").write_text(json.dumps(external, indent=2))

    # Diagnostics bound the smoking task's external estimate: how separable are
    # the cohorts, and where does chance sit?
    train_task, external_task = tasks["smoking"]
    q025, q975 = permutation_null(
        train_task, external_task, args.permutations, args.seed
    )
    diagnostics = {
        "cohort_discriminability_auc": cohort_discriminability(
            train_task, external_task, n_features=100
        ),
        "external_auc": external["smoking"]["external"]["auc"],
        "permutation_q025": q025,
        "permutation_q975": q975,
        "n_permutations": args.permutations,
        "train_cohort": train_task.cohort,
        "external_cohort": external_task.cohort,
    }
    (RESULTS / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2))

    # Render through the package so this script and check_figures.py cannot
    # disagree about which results feed which panel.
    for fig in F.build_all(RESULTS, FIGURES):
        plt.close(fig)

    print(
        f"\ndone\n"
        f"  cohort discriminability AUC: "
        f"{diagnostics['cohort_discriminability_auc']:.2f}\n"
        f"  chance band: {q025:.2f}-{q975:.2f}\n"
        f"  results/ and figures/ updated"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
