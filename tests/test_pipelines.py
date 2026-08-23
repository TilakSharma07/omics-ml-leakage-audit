"""Tests for the four validation protocols.

The central test here is a negative control on pure noise: with no signal in
the data, the honest protocol must land at chance and the leaky protocols must
land above it. That is the entire claim of the repository, and it is checkable
without any real cohort -- if leakage does not manufacture accuracy from noise,
the implementation is not leaking the way it claims to.
"""

import numpy as np
import pandas as pd
import pytest

from leakage_audit.pipelines import (
    PROTOCOLS,
    compare_protocols,
    external_validation,
    protocol_contrasts,
    repeated_comparison,
    run_protocol,
    select_features,
)

N, P = 40, 2000


def _noise(seed: int):
    """Pure noise with balanced labels: no learnable signal whatsoever.

    Many features relative to samples, which is the regime that makes
    selection-before-splitting so damaging: with 2000 candidates and 40
    samples, some probe correlates with the labels by chance, and selection on
    all data finds it using the test folds' labels.

    The label alternates within patient, mirroring the tissue task: each
    patient contributes one positive and one negative sample.
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, P))
    y = np.array([0, 1] * (N // 2))
    # Paired: two samples per patient, as in the real cohorts.
    groups = np.repeat(np.arange(N // 2), 2)
    return X, y, groups


@pytest.fixture
def noise():
    return _noise(0)


def _patient_noise(seed: int, offset: float = 2.0):
    """Noise where the label is a property of the *patient*, not the sample.

    Both of a patient's samples carry the same label and share a per-patient
    offset -- the structure of the smoking task, and the only structure in
    which recognising the individual helps predict the label. Contrast with
    :func:`_noise`, where a patient contributes one sample of each class.
    """
    rng = np.random.default_rng(seed)
    n_patients = N // 2
    groups = np.repeat(np.arange(n_patients), 2)
    y = np.repeat(rng.integers(0, 2, n_patients), 2)
    per_patient = rng.standard_normal((n_patients, P)).repeat(2, axis=0)
    X = rng.standard_normal((N, P)) + per_patient * offset
    return X, y, groups


@pytest.fixture
def separable():
    """A task with real signal in the first few features."""
    rng = np.random.default_rng(1)
    n, p = 60, 200
    y = np.array([0, 1] * (n // 2))
    X = rng.standard_normal((n, p))
    X[:, :5] += y[:, None] * 3.0
    groups = np.repeat(np.arange(n // 2), 2)
    return X, y, groups


# --- the negative control --------------------------------------------------


def test_honest_protocol_is_at_chance_on_noise():
    """No signal in, no accuracy out. If this fails, the honest path leaks.

    Averaged over independent noise datasets, not over fold assignments of one
    dataset. On a single 40-sample dataset the honest protocol scored 0.66,
    which is not a defect: some probe among 2000 correlates with the labels by
    chance, and that spurious structure is a property of *that draw*, so every
    fold assignment sees it. Re-drawing the data is what averages it away --
    the same reason the module's own docstring tells callers not to read one
    seed.
    """
    aucs = []
    for seed in range(8):
        X, y, groups = _noise(seed)
        aucs.append(run_protocol("honest", X, y, groups=groups).mean_auc)
    assert np.mean(aucs) == pytest.approx(0.5, abs=0.10)


def test_feature_selection_leak_manufactures_accuracy_from_noise(noise):
    """Selecting on all data must beat chance on data containing no signal.

    This is the headline failure mode: the reported AUC is not a property of
    the data, it is a property of having looked at the test labels.
    """
    X, y, groups = noise
    leaky = run_protocol("leaky_features", X, y, groups=groups)
    honest = run_protocol("honest", X, y, groups=groups)

    assert leaky.mean_auc > honest.mean_auc
    assert leaky.mean_auc > 0.65, (
        f"selection leak produced only {leaky.mean_auc:.3f} on pure noise; "
        "the leak may not be wired to see the test folds"
    )


def test_group_leak_inflates_when_the_label_is_a_patient_attribute():
    """Splitting by sample must beat honest when the label belongs to the patient.

    Recognising the individual only helps if knowing who someone is tells you
    their label. That holds for smoking status -- a patient attribute both of
    their samples carry -- and it is the condition under which the group leak
    manufactures accuracy from noise.
    """
    inflated = 0
    for seed in range(5):
        X, y, groups = _patient_noise(seed)
        leaky = run_protocol("leaky_groups", X, y, groups=groups).mean_auc
        honest = run_protocol("honest", X, y, groups=groups).mean_auc
        inflated += leaky > honest
    assert inflated >= 4, f"group leak inflated only {inflated}/5 noise draws"


def test_group_leak_does_not_inflate_when_the_label_varies_within_patient():
    """The leak is conditional, and the audit must not claim otherwise.

    In the tissue task each patient contributes one tumour and one normal
    sample, so the label is *not* a patient attribute. Recognising the
    individual then carries no information about the label -- it is actively
    misleading, because the nearest sample to a held-out tumour is that same
    patient's normal, which has the opposite label. Measured AUC lands well
    below chance rather than above it.

    Recorded as a test because it is the reason the audit reports two tasks:
    a reader who assumes "paired samples => group leakage inflates" would draw
    the wrong conclusion from the tissue panel.
    """
    X, y, groups = _noise(0)
    rng = np.random.default_rng(2)
    X = X + rng.standard_normal((len(np.unique(groups)), P)).repeat(2, axis=0) * 2.0

    leaky = run_protocol("leaky_groups", X, y, groups=groups).mean_auc
    assert leaky < 0.5


# --- protocol mechanics ----------------------------------------------------


def test_unknown_protocol_is_rejected(separable):
    X, y, groups = separable
    with pytest.raises(ValueError, match="unknown protocol"):
        run_protocol("nearly_honest", X, y, groups=groups)


def test_honest_protocol_requires_patient_identifiers(separable):
    """The honest protocol must refuse to run without groups, not fall back.

    Silently degrading to a random split is precisely the bug being audited,
    so it has to be an error rather than a warning.
    """
    X, y, _ = separable
    with pytest.raises(ValueError, match="patient-level splitting"):
        run_protocol("honest", X, y, groups=None)


def test_leaked_selection_uses_one_identical_gene_set(noise):
    """Selection before splitting means every fold sees the same list.

    The apparent reproducibility this produces is an artefact of the leak, and
    is reported as such: it is the diagnostic a reader can check in a paper
    that does not publish its splitting code.
    """
    X, y, groups = noise
    leaky = run_protocol("leaky_features", X, y, groups=groups)
    honest = run_protocol("honest", X, y, groups=groups)

    assert leaky.feature_stability() == pytest.approx(1.0)
    assert honest.feature_stability() < 1.0


def test_honest_folds_do_not_split_a_patient(noise):
    """No patient may appear in both halves of any honest fold."""
    from leakage_audit.pipelines import _splitter

    X, y, groups = noise
    split = _splitter(groups, respect_groups=True)
    for train_idx, test_idx in split(X, y):
        assert not set(groups[train_idx]) & set(groups[test_idx])


def test_sample_level_split_does_split_patients(noise):
    """The group-leak protocol must actually commit the error it names."""
    from leakage_audit.pipelines import _splitter

    X, y, groups = noise
    split = _splitter(groups, respect_groups=False)
    shared = [
        bool(set(groups[a]) & set(groups[b])) for a, b in split(X, y)
    ]
    assert any(shared)


def test_select_features_returns_requested_count_and_real_signal(separable):
    X, y, _ = separable
    idx = select_features(X, y, n_features=10)
    assert len(idx) == 10
    # The five planted features must be among the top ten.
    assert len(set(idx[:10]) & set(range(5))) >= 4


def test_select_features_survives_constant_columns():
    """A zero-variance probe gives f_classif NaN; it must not propagate."""
    rng = np.random.default_rng(3)
    X = rng.standard_normal((20, 10))
    X[:, 3] = 1.0
    y = np.array([0, 1] * 10)
    idx = select_features(X, y, n_features=5)
    assert len(idx) == 5
    assert not np.isnan(idx).any()


# --- seeds and repetition --------------------------------------------------


def test_seed_changes_the_fold_assignment(noise):
    X, y, groups = noise
    a = run_protocol("honest", X, y, groups=groups, seed=0)
    b = run_protocol("honest", X, y, groups=groups, seed=7)
    assert a.aucs.tolist() != b.aucs.tolist()


def test_same_seed_is_reproducible(noise):
    X, y, groups = noise
    a = run_protocol("honest", X, y, groups=groups, seed=3)
    b = run_protocol("honest", X, y, groups=groups, seed=3)
    assert a.aucs.tolist() == b.aucs.tolist()


def test_compare_protocols_covers_every_protocol(separable):
    X, y, groups = separable
    out = compare_protocols(X, y, groups=groups)
    assert list(out.index) == list(PROTOCOLS)
    assert out["mean_auc"].between(0, 1).all()


def test_repeated_comparison_pairs_protocols_within_a_seed(noise):
    """All four protocols must see the same fold assignment in each repeat.

    That pairing is what lets the contrast test cancel seed-to-seed variation;
    without it the comparison is two independent samples and the test is wrong.
    """
    X, y, groups = noise
    rep = repeated_comparison(X, y, groups=groups, n_repeats=3)
    assert len(rep) == 3 * len(PROTOCOLS)
    per_seed = rep.groupby("seed")["protocol"].apply(set)
    assert all(s == set(PROTOCOLS) for s in per_seed)


# --- contrasts -------------------------------------------------------------


def test_contrasts_report_inflation_for_each_leaky_protocol():
    """One row per leaky protocol, and the honest baseline is not a row."""
    seeds = range(10)
    rows = []
    for seed in seeds:
        rows.append({"protocol": "honest", "seed": seed, "mean_auc": 0.80})
        rows.append({"protocol": "leaky_features", "seed": seed, "mean_auc": 0.90})
        rows.append({"protocol": "leaky_scaling", "seed": seed, "mean_auc": 0.81})
        rows.append({"protocol": "leaky_groups", "seed": seed, "mean_auc": 0.82})
    out = protocol_contrasts(pd.DataFrame(rows))

    # protocol_contrasts returns a frame indexed by protocol.
    assert "honest" not in out.index
    assert set(out.index) == set(PROTOCOLS) - {"honest"}

    features = out.loc["leaky_features"]
    assert features["median_inflation"] == pytest.approx(0.10)
    assert features["seeds_inflated"] == 10
    assert features["p_value"] < 0.05


def test_contrasts_report_exact_zero_on_a_saturated_task():
    """Identical AUCs every seed must not be pushed through the test.

    A saturated task leaves no headroom, so the difference is exactly zero;
    Wilcoxon cannot run on all-zero differences and would raise.
    """
    rows = []
    for seed in range(10):
        for protocol in PROTOCOLS:
            rows.append({"protocol": protocol, "seed": seed, "mean_auc": 1.0})
    out = protocol_contrasts(pd.DataFrame(rows))

    assert (out["median_inflation"] == 0).all()
    assert (out["p_value"] == 1.0).all()
    assert out["statistic"].isna().all()


def test_contrasts_do_not_claim_inflation_when_honest_wins():
    """A leaky protocol scoring below honest must not report a positive effect."""
    rows = []
    for seed in range(10):
        rows.append({"protocol": "honest", "seed": seed, "mean_auc": 0.90})
        for protocol in ("leaky_features", "leaky_scaling", "leaky_groups"):
            rows.append({"protocol": protocol, "seed": seed, "mean_auc": 0.85})
    out = protocol_contrasts(pd.DataFrame(rows))

    assert (out["median_inflation"] < 0).all()
    assert (out["p_value"] > 0.05).all()


# --- external validation ---------------------------------------------------


def test_external_validation_fits_train_and_scores_test_once(separable):
    """The external estimate must be a single held-out evaluation."""
    X, y, _ = separable
    rng = np.random.default_rng(4)
    X_ext = rng.standard_normal((30, X.shape[1]))
    y_ext = np.array([0, 1] * 15)
    X_ext[:, :5] += y_ext[:, None] * 3.0

    out = external_validation(X, y, X_ext, y_ext)
    assert 0.0 <= out["auc"] <= 1.0
    # Real signal, same generative process: it should be well above chance.
    assert out["auc"] > 0.7
