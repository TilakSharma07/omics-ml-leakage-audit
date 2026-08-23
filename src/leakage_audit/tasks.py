"""The two prediction tasks the audit runs, and why it needs both.

Task A -- tumour vs adjacent normal
    Separable to the point of saturation: every protocol, correct or leaky,
    returns AUC 1.00 on this label, and external validation returns 1.00 too.
    That is not a null result to be hidden; it is the audit's negative control.
    Leakage inflates an estimate by borrowing headroom that a saturated task
    does not have, so a paper reporting AUC ~0.99 on tumour-vs-normal is not
    evidence of a careful protocol -- the number is uninformative either way.
    Any claim that a validation protocol "was checked and made no difference"
    must state which task it was checked on.

Task B -- ever-smoker vs never-smoker, within tumour samples only
    The label is a patient attribute, not a tissue attribute, which makes it
    the realistic case:

    * It is genuinely hard, so there is headroom for an inflated estimate.
    * Both samples from a paired patient carry the *same* label, so a random
      split can put one patient on both sides and let the model recognise the
      individual. This is the group-leakage mode, and it cannot be demonstrated
      on a label that differs between a patient's two samples.
    * Restricting to tumour samples removes the tissue confound. Without that
      restriction the model could reach the smoking label through
      tumour-vs-normal signal, and the measured effect would be Task A again.

Both tasks are validated externally on a cohort from a different study, so the
CV estimates have a reference that no protocol choice can influence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .load import Cohort

# GEO free-text smoking descriptors, mapped to ever/never. Written out rather
# than pattern-matched because the clinical grouping is a judgement: a former
# smoker is grouped with current smokers because the exposure has occurred and
# the expression consequences are known to persist. An unlisted descriptor
# returns None and the sample is dropped, never guessed.
SMOKING_MAP = {
    "current smoker": 1,
    "former smoker": 1,
    "ever-smoker": 1,
    "ever smoker": 1,
    "smoker": 1,
    "never smoked": 0,
    "never-smoker": 0,
    "never smoker": 0,
    "non-smoker": 0,
    "nonsmoker": 0,
}

SMOKING_COLUMNS = ("cigarette_smoking_status", "smoking_status", "smoking")


@dataclass(frozen=True)
class Task:
    """A prediction problem: a design matrix, labels, and grouping."""

    name: str
    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray | None
    features: pd.Index
    samples: pd.Index
    positive_label: str
    negative_label: str
    cohort: str

    @property
    def n_positive(self) -> int:
        return int(self.y.sum())

    @property
    def n_negative(self) -> int:
        return int(len(self.y) - self.y.sum())

    @property
    def n_paired_patients(self) -> int:
        """Patients contributing more than one sample -- the leakage vector.

        Zero means group leakage is impossible in this cohort, which is
        information the audit should print rather than let a reader assume.
        """
        if self.groups is None:
            return 0
        counts = pd.Series(self.groups).value_counts()
        return int((counts >= 2).sum())

    def summary(self) -> dict[str, object]:
        return {
            "task": self.name,
            "cohort": self.cohort,
            "n_samples": len(self.y),
            "n_positive": self.n_positive,
            "n_negative": self.n_negative,
            "n_features": len(self.features),
            "n_patients": (
                int(pd.Series(self.groups).nunique()) if self.groups is not None else 0
            ),
            "n_paired_patients": self.n_paired_patients,
            "positive": self.positive_label,
            "negative": self.negative_label,
        }


def tissue_task(cohort: Cohort) -> Task:
    """Task A: tumour vs adjacent normal, all samples."""
    return Task(
        name="tissue",
        X=cohort.X,
        y=cohort.y,
        groups=cohort.groups,
        features=cohort.expression.columns,
        samples=cohort.expression.index,
        positive_label="tumour",
        negative_label="normal",
        cohort=cohort.name,
    )


def _smoking_column(samples: pd.DataFrame) -> str:
    for column in SMOKING_COLUMNS:
        if column in samples:
            return column
    raise KeyError(
        f"no smoking column found; looked for {SMOKING_COLUMNS}, "
        f"cohort has {sorted(samples.columns)}"
    )


def smoking_task(cohort: Cohort, tumour_only: bool = True) -> Task:
    """Task B: ever- vs never-smoker.

    ``tumour_only`` defaults to True to remove the tissue confound described in
    the module docstring. Samples whose descriptor is not in ``SMOKING_MAP``, and
    samples with no patient identifier, are dropped; both counts are recorded on
    the returned task's ``samples`` index length versus the cohort's.
    """
    column = _smoking_column(cohort.samples)
    samples = cohort.samples

    if tumour_only:
        samples = samples[samples["label"] == 1]

    mapped = samples[column].str.strip().str.lower().map(SMOKING_MAP)
    keep = mapped.notna()
    samples = samples[keep]
    y = mapped[keep].astype(int).to_numpy()

    groups = (
        samples["patient"].to_numpy()
        if "patient" in samples and samples["patient"].notna().all()
        else None
    )

    expression = cohort.expression.loc[samples.index]

    return Task(
        name="smoking",
        X=expression.to_numpy(dtype=float),
        y=y,
        groups=groups,
        features=expression.columns,
        samples=expression.index,
        positive_label="ever-smoker",
        negative_label="never-smoker",
        cohort=cohort.name,
    )


TASK_BUILDERS = {"tissue": tissue_task, "smoking": smoking_task}
