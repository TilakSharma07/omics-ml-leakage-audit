"""Tests for the two prediction tasks.

The smoking task carries the load: its label is a patient attribute, which is
what makes patient-level splitting matter. These tests pin the clinical
grouping decisions and the drop-rather-than-guess behaviour, both of which
change the reported numbers if they silently regress.
"""

import numpy as np
import pandas as pd
import pytest

from leakage_audit.load import Cohort
from leakage_audit.tasks import (
    SMOKING_MAP,
    TASK_BUILDERS,
    _smoking_column,
    smoking_task,
    tissue_task,
)


def _cohort(
    labels, smoking=None, patients=None, name="GSE00000", column="smoking_status"
):
    n = len(labels)
    index = [f"GSM{i:06d}" for i in range(n)]
    expression = pd.DataFrame(
        np.arange(n * 4, dtype=float).reshape(n, 4),
        index=index,
        columns=["p1", "p2", "p3", "p4"],
    )
    samples = pd.DataFrame({"label": labels}, index=index)
    if smoking is not None:
        samples[column] = smoking
    if patients is not None:
        samples["patient"] = patients
    return Cohort(expression=expression, samples=samples, name=name)


# --- tissue task -----------------------------------------------------------


def test_tissue_task_uses_every_sample():
    cohort = _cohort([1, 0, 1, 0], patients=["A", "A", "B", "B"])
    task = tissue_task(cohort)
    assert len(task.y) == 4
    assert task.n_positive == 2 and task.n_negative == 2
    assert task.n_paired_patients == 2


def test_tissue_task_reports_zero_paired_when_unpaired():
    """n_paired_patients == 0 must be visible, not inferred by the reader.

    Zero means the group leak cannot occur in this cohort at all, which changes
    how the corresponding panel should be read.
    """
    task = tissue_task(_cohort([1, 0, 1, 0]))
    assert task.groups is None
    assert task.n_paired_patients == 0


# --- smoking task ----------------------------------------------------------


def test_smoking_task_restricts_to_tumour_by_default():
    """Mixing tissue types would let the model predict smoking via tissue.

    Every normal sample is dropped so the remaining variation is between
    patients, not between tumour and adjacent normal.
    """
    cohort = _cohort(
        labels=[1, 0, 1, 0],
        smoking=["current smoker", "current smoker", "never smoked", "never smoked"],
        patients=["A", "A", "B", "B"],
    )
    task = smoking_task(cohort)
    assert len(task.y) == 2
    assert task.y.tolist() == [1, 0]


def test_smoking_task_can_keep_normals_when_asked():
    cohort = _cohort(
        labels=[1, 0, 1, 0],
        smoking=["current smoker", "current smoker", "never smoked", "never smoked"],
        patients=["A", "A", "B", "B"],
    )
    task = smoking_task(cohort, tumour_only=False)
    assert len(task.y) == 4
    assert task.n_paired_patients == 2


def test_smoking_label_is_constant_within_a_patient():
    """The property the whole group-leakage argument depends on.

    Both of a patient's samples must carry the same smoking label; if they did
    not, recognising the individual would carry no information about the label
    and the group leak could not inflate anything.
    """
    cohort = _cohort(
        labels=[1, 0, 1, 0],
        smoking=["former smoker", "former smoker", "never smoker", "never smoker"],
        patients=["A", "A", "B", "B"],
    )
    task = smoking_task(cohort, tumour_only=False)
    frame = pd.DataFrame({"patient": task.groups, "y": task.y})
    assert (frame.groupby("patient")["y"].nunique() == 1).all()


@pytest.mark.parametrize(
    "descriptor, expected",
    [
        ("current smoker", 1),
        # A clinical judgement, pinned deliberately: the exposure has occurred
        # and its expression consequences persist, so a former smoker is an
        # ever-smoker. Changing this changes what the task measures.
        ("former smoker", 1),
        ("never smoked", 0),
        ("never-smoker", 0),
        ("non-smoker", 0),
    ],
)
def test_smoking_map_pins_each_clinical_decision(descriptor, expected):
    assert SMOKING_MAP[descriptor] == expected


def test_smoking_task_drops_unmapped_descriptors():
    """An unlisted descriptor must drop the sample, never be guessed.

    'unknown' is not a class. Assigning it one would move samples into whichever
    label happens to be listed first and bias every rate downstream.
    """
    cohort = _cohort(
        labels=[1, 1, 1],
        smoking=["current smoker", "unknown", "never smoked"],
        patients=["A", "B", "C"],
    )
    task = smoking_task(cohort)
    assert len(task.y) == 2
    assert "GSM000001" not in list(task.samples)


def test_smoking_task_is_case_and_whitespace_insensitive():
    cohort = _cohort(
        labels=[1, 1],
        smoking=["  Current Smoker ", "NEVER SMOKED"],
        patients=["A", "B"],
    )
    assert smoking_task(cohort).y.tolist() == [1, 0]


def test_smoking_column_is_found_under_any_known_name():
    for column in ("cigarette_smoking_status", "smoking_status", "smoking"):
        cohort = _cohort([1], smoking=["current smoker"], column=column)
        assert _smoking_column(cohort.samples) == column


def test_missing_smoking_column_names_what_it_looked_for():
    """The error must list both what was sought and what the cohort has.

    A bare KeyError here sends the reader to the wrong cohort; the annotation
    field name differs between series and is the thing to check.
    """
    cohort = _cohort([1, 0])
    with pytest.raises(KeyError, match="no smoking column"):
        _smoking_column(cohort.samples)


# --- summary and registry --------------------------------------------------


def test_task_summary_reports_the_counts_a_reader_needs():
    cohort = _cohort(
        labels=[1, 0, 1, 0],
        smoking=["current smoker"] * 2 + ["never smoked"] * 2,
        patients=["A", "A", "B", "B"],
    )
    summary = smoking_task(cohort, tumour_only=False).summary()
    assert summary["n_samples"] == 4
    assert summary["n_positive"] == 2
    assert summary["n_negative"] == 2
    assert summary["n_patients"] == 2
    assert summary["n_paired_patients"] == 2
    assert summary["positive"] == "ever-smoker"
    assert summary["negative"] == "never-smoker"


def test_task_builders_registry_matches_the_task_names():
    assert set(TASK_BUILDERS) == {"tissue", "smoking"}
    for name, builder in TASK_BUILDERS.items():
        cohort = _cohort(
            labels=[1, 0, 1, 0],
            smoking=["current smoker"] * 2 + ["never smoked"] * 2,
            patients=["A", "A", "B", "B"],
        )
        assert builder(cohort).name == name
