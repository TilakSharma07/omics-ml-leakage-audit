"""Tests for the audit's design decisions, not its numerics.

These pin choices that are easy to undo by accident and expensive to notice:
which task feeds which panel, and which tasks are reported at all. A regression
here does not crash anything -- it silently changes what the figures claim.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from leakage_audit import figures as F  # noqa: E402


def test_contrast_panel_reads_the_paired_task():
    """fig2 must draw its contrasts from a task with paired patients.

    On the tumour-only smoking task no patient contributes two samples, so
    patient-level k-fold reduces to ordinary k-fold and the group-leak contrast
    measures fold geometry rather than leakage -- it came out at +0.021 with
    p = 0.045, which reads as a small real effect and is not one.
    """
    assert F.CONTRAST_TASK == "smoking_paired"


def test_all_three_tasks_are_reported():
    """The audit reports three tasks and each earns its place.

    tissue is the saturated negative control, smoking removes the tissue
    confound, smoking_paired restores the pairing the group leak needs. Dropping
    any one of them removes a condition the other two cannot supply.
    """
    import run_audit

    assert run_audit.TASKS == ("tissue", "smoking", "smoking_paired")
    assert set(run_audit.EXTERNAL) == set(run_audit.TASKS)


def test_every_task_has_a_figure_label():
    """A task without a label raises KeyError mid-render, after the compute."""
    import run_audit

    for task in run_audit.TASKS:
        assert task in F.TASK_LABEL


def test_paired_task_keeps_normal_samples():
    """The paired variant must not be the tumour-only task under a new name."""
    import numpy as np
    import pandas as pd
    import run_audit

    from leakage_audit.load import Cohort

    index = [f"GSM{i:06d}" for i in range(4)]
    cohort = Cohort(
        expression=pd.DataFrame(
            np.arange(16, dtype=float).reshape(4, 4), index=index
        ),
        samples=pd.DataFrame(
            {
                "label": [1, 0, 1, 0],
                "smoking_status": ["current smoker"] * 2 + ["never smoked"] * 2,
                "patient": ["A", "A", "B", "B"],
            },
            index=index,
        ),
        name="GSE00000",
    )

    paired = run_audit.builder_for("smoking_paired")(cohort)
    tumour_only = run_audit.builder_for("smoking")(cohort)

    assert len(paired.y) == 4
    assert paired.n_paired_patients == 2
    assert len(tumour_only.y) == 2
    assert tumour_only.n_paired_patients == 0


def test_unknown_task_name_is_rejected():
    import run_audit

    with pytest.raises(ValueError, match="unknown task"):
        run_audit.builder_for("smoking_unpaired_v2")
