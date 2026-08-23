"""Tests for parsing GEO series matrices and recovering patient identity.

The tests here build small synthetic series matrices rather than reading the
downloaded cohorts, so the suite needs neither the network nor the ~90 MB of
raw data. Where a test pins behaviour that a real cohort exposed, the accession
is named in the test.
"""

import gzip

import numpy as np
import pandas as pd
import pytest

from leakage_audit.load import (
    Cohort,
    _characteristics,
    align_cohorts,
    label_from_text,
    load_series_matrix,
    patient_from_title,
)

# --- label extraction ------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Human Lung Tumor", 1),
        ("Normal Lung", 0),
        ("lung adenocarcinoma", 1),
        ("adjacent non-tumour tissue", 0),
        ("primary lung cancer", 1),
        # GSE31210 writes the plural. A \b-terminated singular pattern matched
        # nothing here and silently dropped all 226 tumour samples.
        ("frozen tissue of primary lung tumors", 1),
        ("lung carcinomas", 1),
        ("normals", 0),
    ],
)
def test_label_from_text_recognises_both_classes(text, expected):
    assert label_from_text(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "peripheral blood",
        "cell line",
        "",
        # Both patterns present: genuinely ambiguous, so it must not guess.
        "tumour and adjacent normal tissue",
        "non-tumour control adjacent to carcinoma",
    ],
)
def test_label_from_text_returns_none_when_unclear(text):
    """An unrecognised or ambiguous descriptor must drop the sample loudly.

    Defaulting to a class would silently move samples into the majority label
    and inflate every downstream estimate.
    """
    assert label_from_text(text) is None


# --- patient identity ------------------------------------------------------


@pytest.mark.parametrize(
    "title, expected",
    [
        # GSE10072: an underscore-prefixed subject code. Regression test --
        # \b does not match between '_' and a letter, so an earlier pattern
        # missed this entire convention and reported the study as unpaired.
        ("Lung Tumor_GT00006", "GT00006"),
        ("Normal Lung_GT00006", "GT00006"),
        # GSE18842: a bare trailing subject number after a class word.
        ("Tumor 2", "S0002"),
        ("Control 2", "S0002"),
        ("Tumour 17", "S0017"),
    ],
)
def test_patient_from_title_reads_both_conventions(title, expected):
    assert patient_from_title(title) == expected


def test_paired_titles_agree_on_patient():
    """The tumour and normal half of one patient must map to one identifier.

    This is the property the whole group-leakage argument rests on: if the two
    halves do not collide, patient-level splitting silently degrades to random
    splitting and the audit measures nothing.
    """
    assert patient_from_title("Lung Tumor_GT00006") == patient_from_title(
        "Normal Lung_GT00006"
    )
    assert patient_from_title("Tumor 2") == patient_from_title("Control 2")


@pytest.mark.parametrize(
    "title", ["lung tissue", "GSM254625", "sample", "", "batch 3 of 7"]
)
def test_patient_from_title_returns_none_when_absent(title):
    """None means 'this study is not paired', not 'invent one per sample'.

    A fabricated per-sample identifier would make StratifiedGroupKFold behave
    exactly like a random split while appearing to respect patients.
    """
    assert patient_from_title(title) is None


# --- characteristics reshaping --------------------------------------------


def test_characteristics_splits_field_and_value():
    meta = {
        "Sample_characteristics_ch1": [
            "gender: male", "gender: female",
            "cigarette smoking status: current smoker",
            "cigarette smoking status: never smoked",
        ]
    }
    out = _characteristics(meta, n_samples=2)
    assert list(out.columns) == ["gender", "cigarette_smoking_status"]
    assert out["cigarette_smoking_status"].tolist() == [
        "current smoker",
        "never smoked",
    ]


def test_characteristics_suffixes_colliding_fields():
    """Two attributes annotated with the same label must not overwrite."""
    meta = {
        "Sample_characteristics_ch1": [
            "stage: IA", "stage: IB",
            "stage: T1", "stage: T2",
        ]
    }
    out = _characteristics(meta, n_samples=2)
    assert list(out.columns) == ["stage", "stage_2"]
    assert out["stage_2"].tolist() == ["T1", "T2"]


def test_characteristics_rejects_ragged_block():
    """A value count that does not divide by the sample count is a parse error.

    Reshaping it anyway would silently misalign every annotation against the
    expression matrix.
    """
    meta = {"Sample_characteristics_ch1": ["a: 1", "a: 2", "a: 3"]}
    with pytest.raises(ValueError, match="do not divide"):
        _characteristics(meta, n_samples=2)


def test_characteristics_absent_returns_empty_frame():
    out = _characteristics({}, n_samples=3)
    assert len(out) == 3
    assert out.empty or out.shape[1] == 0


# --- whole-file loading ----------------------------------------------------


def _write_series_matrix(path, titles, sources, probes, values, characteristics=None):
    """Write a minimal but structurally real series matrix."""
    lines = ["!Series_title\t\"synthetic\""]
    lines.append("!Sample_title\t" + "\t".join(f'"{t}"' for t in titles))
    lines.append("!Sample_source_name_ch1\t" + "\t".join(f'"{s}"' for s in sources))
    lines.append(
        "!Sample_geo_accession\t"
        + "\t".join(f'"GSM{i:06d}"' for i in range(len(titles)))
    )
    for line in characteristics or []:
        lines.append(
            "!Sample_characteristics_ch1\t"
            + "\t".join(f'"{v}"' for v in line)
        )
    lines.append("!series_matrix_table_begin")
    lines.append('"ID_REF"\t' + "\t".join(f'"GSM{i:06d}"' for i in range(len(titles))))
    for probe, row in zip(probes, values, strict=True):
        lines.append(f'"{probe}"\t' + "\t".join(str(v) for v in row))
    lines.append("!series_matrix_table_end")
    with gzip.open(path, "wt") as handle:
        handle.write("\n".join(lines) + "\n")


def test_load_series_matrix_orients_samples_as_rows(tmp_path):
    """Samples must be rows: every estimator expects that orientation."""
    path = tmp_path / "GSE00001_series_matrix.txt.gz"
    _write_series_matrix(
        path,
        titles=["Lung Tumor_PT001", "Normal Lung_PT001", "Lung Tumor_PT002"],
        sources=["Human Lung Tumor", "Normal Lung", "Human Lung Tumor"],
        probes=["1000_at", "1001_at", "1002_at", "1003_at"],
        values=[[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]],
    )
    cohort = load_series_matrix(path)

    assert cohort.expression.shape == (3, 4)
    assert cohort.name == "GSE00001"
    assert cohort.y.tolist() == [1, 0, 1]
    assert cohort.groups.tolist() == ["PT001", "PT001", "PT002"]
    assert cohort.expression.index.equals(cohort.samples.index)


def test_load_series_matrix_drops_unlabelled_samples(tmp_path):
    path = tmp_path / "GSE00002_series_matrix.txt.gz"
    _write_series_matrix(
        path,
        titles=["Tumor 1", "Control 1", "Reference 9"],
        sources=["Human Lung Tumor", "Normal Lung", "pooled reference RNA"],
        probes=["1000_at", "1001_at"],
        values=[[1, 2, 3], [4, 5, 6]],
    )
    cohort = load_series_matrix(path)
    assert len(cohort) == 2
    assert cohort.y.tolist() == [1, 0]


def test_load_series_matrix_reads_characteristics(tmp_path):
    path = tmp_path / "GSE00003_series_matrix.txt.gz"
    _write_series_matrix(
        path,
        titles=["Tumor 1", "Control 1"],
        sources=["Human Lung Tumor", "Normal Lung"],
        probes=["1000_at"],
        values=[[1, 2]],
        characteristics=[
            ["smoking status: current smoker", "smoking status: never smoked"]
        ],
    )
    cohort = load_series_matrix(path)
    assert cohort.samples["smoking_status"].tolist() == [
        "current smoker",
        "never smoked",
    ]


# --- Cohort invariants -----------------------------------------------------


def test_cohort_rejects_misaligned_annotation():
    """The alignment check is the guard against sample/label mix-ups."""
    expression = pd.DataFrame(np.zeros((2, 3)), index=["a", "b"])
    samples = pd.DataFrame({"label": [1, 0]}, index=["a", "c"])
    with pytest.raises(ValueError, match="not aligned"):
        Cohort(expression=expression, samples=samples, name="X")


def test_cohort_groups_is_none_when_unpaired():
    expression = pd.DataFrame(np.zeros((2, 3)), index=["a", "b"])
    samples = pd.DataFrame({"label": [1, 0]}, index=["a", "b"])
    assert Cohort(expression=expression, samples=samples, name="X").groups is None


# --- cross-cohort alignment ------------------------------------------------


def test_align_cohorts_intersects_probes_in_one_order():
    """Both cohorts must come back on identical, identically ordered columns.

    An external estimate computed on differently ordered features is not an
    estimate of anything; it is the model reading the wrong genes.
    """
    train = Cohort(
        expression=pd.DataFrame(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            index=["s1", "s2"], columns=["p1", "p2", "p3"],
        ),
        samples=pd.DataFrame({"label": [1, 0]}, index=["s1", "s2"]),
        name="TRAIN",
    )
    test = Cohort(
        expression=pd.DataFrame(
            [[9.0, 8.0], [7.0, 6.0]],
            index=["t1", "t2"], columns=["p3", "p1"],
        ),
        samples=pd.DataFrame({"label": [1, 0]}, index=["t1", "t2"]),
        name="TEST",
    )

    a, b = align_cohorts(train, test)
    assert list(a.expression.columns) == list(b.expression.columns)
    assert set(a.expression.columns) == {"p1", "p3"}
    # Values must follow the reordering, not just the column names.
    assert b.expression.loc["t1", "p1"] == 8.0
    assert b.expression.loc["t1", "p3"] == 9.0
