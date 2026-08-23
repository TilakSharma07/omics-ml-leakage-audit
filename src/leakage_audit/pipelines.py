"""Four cross-validation protocols, three of which are wrong on purpose.

The point of this module is that all four report an AUC, all four look like
they worked, and only one of them estimates what the paper would claim. The
audit measures the gap between them on real data.

The protocols
-------------

``leaky_features``
    Univariate feature selection is run **once on the full dataset**, then
    cross-validation is performed on the selected features. This is the single
    most common leakage error in published omics classifiers: the selection step
    has seen the test fold's labels, so the test fold is no longer held out. The
    reported AUC is optimistic and the amount is not predictable from the data.

``leaky_scaling``
    Features are standardised using the mean and variance of the **whole**
    dataset before splitting. Milder than label leakage -- no labels are
    involved -- but it still lets test-fold information into training, and it is
    the error most often defended as harmless.

``leaky_groups``
    Feature selection is done correctly inside each fold, but samples are split
    at random while the study is **paired**: a patient's tumour sample can land
    in training while their adjacent-normal sample lands in test. The model can
    then identify the patient rather than the disease. Correct-looking code,
    wrong unit of analysis.

``honest``
    Feature selection and scaling happen inside each training fold only, and
    folds are split by patient so no individual appears on both sides. This is
    the estimate a reader is entitled to assume was reported.

Ground truth
------------
Cross-validation on one cohort -- however carefully done -- still estimates
performance on that cohort's patients, laboratory and scan date. So the audit
also fits each protocol on the full training cohort and evaluates it once on an
independent cohort from a different study (``external_validation``). Where the
honest CV estimate lands near the external AUC and the leaky estimates do not,
the leakage has been demonstrated rather than asserted.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

N_FEATURES = 100
N_SPLITS = 5
RANDOM_STATE = 0

PROTOCOLS = ("leaky_features", "leaky_scaling", "leaky_groups", "honest")


def default_estimator() -> LogisticRegression:
    """L2 logistic regression.

    Deliberately a simple, strongly regularised model: the audit is about the
    validation protocol, and a model with its own hyperparameter search would
    add a second, confounding source of optimism.
    """
    # ``penalty="l2"`` is deprecated from scikit-learn 1.8; l1_ratio=0 is the
    # documented replacement and means the same thing.
    return LogisticRegression(
        l1_ratio=0.0, C=1.0, max_iter=2000, solver="liblinear",
        random_state=RANDOM_STATE,
    )


@dataclass
class FoldResult:
    """One fold's outcome, kept per-fold so the spread is reportable."""

    fold: int
    auc: float
    n_train: int
    n_test: int
    selected: tuple[int, ...] = field(default=(), repr=False)


@dataclass
class ProtocolResult:
    """All folds for one protocol, plus the summary the figures consume."""

    protocol: str
    folds: list[FoldResult]

    @property
    def aucs(self) -> np.ndarray:
        return np.array([f.auc for f in self.folds], dtype=float)

    @property
    def mean_auc(self) -> float:
        return float(self.aucs.mean())

    @property
    def std_auc(self) -> float:
        return float(self.aucs.std(ddof=1)) if len(self.folds) > 1 else 0.0

    def feature_stability(self) -> float:
        """Mean pairwise Jaccard overlap of the features chosen across folds.

        A protocol that selects features on the full dataset picks the *same*
        features every fold, so its stability is 1.0 by construction. That
        apparent reproducibility is an artefact of the leak, not evidence the
        signature is robust -- which is why this number is plotted next to the
        AUC rather than reported on its own.
        """
        sets = [set(f.selected) for f in self.folds if f.selected]
        if len(sets) < 2:
            return float("nan")
        overlaps = [
            len(a & b) / len(a | b)
            for i, a in enumerate(sets)
            for b in sets[i + 1 :]
            if a or b
        ]
        return float(np.mean(overlaps)) if overlaps else float("nan")


def select_features(
    X: np.ndarray, y: np.ndarray, n_features: int = N_FEATURES
) -> np.ndarray:
    """Indices of the ``n_features`` probes with the largest ANOVA F statistic.

    Univariate selection is used because it is what the leakage error is usually
    committed with, and because its correct and incorrect forms differ only in
    *where* the call sits relative to the split -- which is the point.
    """
    scores, _ = f_classif(X, y)
    scores = np.nan_to_num(scores, nan=-np.inf)
    return np.argsort(scores)[::-1][:n_features]


def _splitter(
    groups: np.ndarray | None, respect_groups: bool, seed: int = RANDOM_STATE
) -> Callable[[np.ndarray, np.ndarray], Iterator[tuple[np.ndarray, np.ndarray]]]:
    """Return a fold generator, grouped by patient or not."""
    if respect_groups:
        if groups is None:
            raise ValueError(
                "patient-level splitting requested but the cohort carries no "
                "patient identifiers"
            )
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        return lambda X, y: cv.split(X, y, groups=groups)

    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    return lambda X, y: cv.split(X, y)


def run_protocol(
    protocol: str,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | None = None,
    estimator=None,
    n_features: int = N_FEATURES,
    seed: int = RANDOM_STATE,
) -> ProtocolResult:
    """Cross-validate under one of the four protocols.

    Every protocol uses the same estimator, the same number of folds and the
    same feature count, so any difference in the reported AUC comes from the
    validation protocol alone.

    ``seed`` controls the fold assignment only. With a cohort this small a
    single 5-fold split has a fold-to-fold spread comparable to the effect being
    measured, so a single seed cannot separate a real protocol difference from
    which patients happened to land together. Callers should use
    :func:`repeated_comparison` rather than reading one seed's result.
    """
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol!r}; expected one of {PROTOCOLS}")

    estimator = estimator or default_estimator()
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)

    # --- the leaks, applied before any split is made -----------------------
    leaked_features: np.ndarray | None = None
    if protocol == "leaky_features":
        # Selection sees every label, including the test folds' labels.
        leaked_features = select_features(X, y, n_features)
        X_work = X[:, leaked_features]
    elif protocol == "leaky_scaling":
        # Scaling sees every sample's values, including the test folds'.
        X_work = StandardScaler().fit_transform(X)
    else:
        X_work = X

    respect_groups = protocol == "honest"
    split = _splitter(groups, respect_groups, seed=seed)

    folds: list[FoldResult] = []
    for i, (train_idx, test_idx) in enumerate(split(X_work, y)):
        X_train, X_test = X_work[train_idx], X_work[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        if leaked_features is not None:
            # Features already chosen (using the test labels); nothing to do.
            selected = tuple(int(j) for j in leaked_features)
        else:
            # Correct: selection sees only this fold's training labels.
            idx = select_features(X_train, y_train, n_features)
            selected = tuple(int(j) for j in idx)
            X_train, X_test = X_train[:, idx], X_test[:, idx]

        if protocol != "leaky_scaling":
            # Correct: the scaler is fitted on training rows only.
            scaler = StandardScaler().fit(X_train)
            X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

        model = clone(estimator).fit(X_train, y_train)
        scores = model.predict_proba(X_test)[:, 1]
        folds.append(
            FoldResult(
                fold=i,
                auc=float(roc_auc_score(y_test, scores)),
                n_train=len(train_idx),
                n_test=len(test_idx),
                selected=selected,
            )
        )

    return ProtocolResult(protocol=protocol, folds=folds)


def external_validation(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    estimator=None,
    n_features: int = N_FEATURES,
) -> dict[str, float]:
    """Fit on the whole training cohort, evaluate once on an independent cohort.

    This is the reference the CV estimates are judged against. It cannot leak:
    the test cohort is a different study, different patients, different
    laboratory, and it is touched exactly once.

    Feature selection and scaling are fitted on the training cohort only. Note
    that scaling across platforms is doing real work here -- the two cohorts
    are different Affymetrix arrays -- so a drop relative to internal CV is
    expected even with no methodological error. The audit's claim is about the
    *size* of each protocol's gap, not about the drop existing at all.
    """
    estimator = estimator or default_estimator()
    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)

    idx = select_features(X_train, np.asarray(y_train, dtype=int), n_features)
    scaler = StandardScaler().fit(X_train[:, idx])

    model = clone(estimator).fit(scaler.transform(X_train[:, idx]), y_train)
    scores = model.predict_proba(scaler.transform(X_test[:, idx]))[:, 1]

    return {
        "auc": float(roc_auc_score(y_test, scores)),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "n_features": int(len(idx)),
    }


def compare_protocols(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | None = None,
    estimator=None,
    n_features: int = N_FEATURES,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Run all four protocols on one fold assignment, honest protocol last.

    Single-seed output. For anything reported, use :func:`repeated_comparison`:
    the fold-to-fold spread on a cohort this size is the same order as the
    protocol differences, so one seed is not a measurement.
    """
    rows = []
    for protocol in PROTOCOLS:
        result = run_protocol(
            protocol, X, y, groups=groups, estimator=estimator,
            n_features=n_features, seed=seed,
        )
        rows.append(
            {
                "protocol": protocol,
                "mean_auc": result.mean_auc,
                "std_auc": result.std_auc,
                "min_auc": float(result.aucs.min()),
                "max_auc": float(result.aucs.max()),
                "feature_stability": result.feature_stability(),
                "n_folds": len(result.folds),
            }
        )
    return pd.DataFrame(rows).set_index("protocol")


N_REPEATS = 20


def repeated_comparison(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | None = None,
    estimator=None,
    n_features: int = N_FEATURES,
    n_repeats: int = N_REPEATS,
) -> pd.DataFrame:
    """Repeat the four-protocol comparison over ``n_repeats`` fold assignments.

    Returns one row per (protocol, seed) with that repeat's mean AUC.

    Why this exists: with ~58 samples a single 5-fold split has a fold-to-fold
    AUC spread of roughly 0.06-0.12, which is the same size as the differences
    between protocols. Reading one seed would mean reporting whichever way the
    patients happened to fall. Repeating over seeds turns "these two numbers
    differ" into a claim that can be tested.

    All four protocols see the *same* seed within a repeat, so the comparison is
    paired: the seed-to-seed variation that affects every protocol equally
    cancels, and :func:`protocol_contrasts` can test the within-seed differences
    rather than two independent samples.
    """
    rows = []
    for seed in range(n_repeats):
        for protocol in PROTOCOLS:
            result = run_protocol(
                protocol, X, y, groups=groups, estimator=estimator,
                n_features=n_features, seed=seed,
            )
            rows.append(
                {
                    "protocol": protocol,
                    "seed": seed,
                    "mean_auc": result.mean_auc,
                    "std_auc": result.std_auc,
                    "feature_stability": result.feature_stability(),
                }
            )
    return pd.DataFrame(rows)


def protocol_contrasts(repeated: pd.DataFrame) -> pd.DataFrame:
    """Test each leaky protocol against the honest one, paired by seed.

    Uses a Wilcoxon signed-rank test on the within-seed differences. Signed-rank
    rather than a paired t-test because AUC is bounded and its differences are
    not expected to be normal near the ceiling; paired rather than two-sample
    because both protocols saw identical fold assignments.

    The reported effect is the median within-seed inflation -- the number of AUC
    points a reader would be misled by -- not a mean of two separately averaged
    columns, which would discard the pairing.
    """
    from scipy import stats as sps

    wide = repeated.pivot(index="seed", columns="protocol", values="mean_auc")
    honest = wide["honest"]

    rows = []
    for protocol in PROTOCOLS:
        if protocol == "honest":
            continue
        diff = (wide[protocol] - honest).to_numpy()

        if np.allclose(diff, 0.0):
            # Every seed identical: the task is saturated, so there is no
            # headroom for the leak to exploit. Reported as an exact zero
            # rather than pushed through a test that cannot run on all-zero
            # differences.
            statistic, p_value = float("nan"), 1.0
        else:
            statistic, p_value = sps.wilcoxon(diff, alternative="greater")

        rows.append(
            {
                "protocol": protocol,
                "median_inflation": float(np.median(diff)),
                "mean_inflation": float(np.mean(diff)),
                "q05_inflation": float(np.quantile(diff, 0.05)),
                "q95_inflation": float(np.quantile(diff, 0.95)),
                "seeds_inflated": int((diff > 0).sum()),
                "n_seeds": int(len(diff)),
                "statistic": float(statistic),
                "p_value": float(p_value),
            }
        )
    return pd.DataFrame(rows).set_index("protocol")
