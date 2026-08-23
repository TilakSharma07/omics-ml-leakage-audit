"""Parse GEO series-matrix files into an expression matrix plus sample table.

A series-matrix file is two documents concatenated: ``!``-prefixed metadata
lines, then a tab-delimited expression table between the
``!series_matrix_table_begin`` and ``!series_matrix_table_end`` markers. Both
halves are parsed here so that labels and patient identifiers come from the
file itself rather than from a hand-typed sample list -- a hand-typed list is
the most common way a published class label silently stops matching its data.

Two cohorts are used by this audit:

GSE10072  (GPL96, U133A)      lung adenocarcinoma vs adjacent normal, paired
GSE18842  (GPL570, U133Plus2) lung tumour vs control, independent study

GPL570 probe identifiers are a superset of GPL96, so the two cohorts intersect
directly on probe ID with no cross-platform mapping step. That matters for the
external-validation claim: a model trained on one and tested on the other is
being tested on genuinely unseen patients from a different laboratory.
"""

from __future__ import annotations

import gzip
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TABLE_BEGIN = "!series_matrix_table_begin"
TABLE_END = "!series_matrix_table_end"


@dataclass(frozen=True)
class Cohort:
    """An expression matrix with its aligned sample annotation.

    Attributes
    ----------
    expression:
        Samples x probes. Samples are rows because every scikit-learn estimator
        expects that orientation, and transposing at the last moment is how
        sample/feature mix-ups happen.
    samples:
        One row per sample, indexed identically to ``expression``. Carries
        ``label`` (1 = tumour, 0 = normal) and, where the study is paired,
        ``patient``.
    name:
        GEO series accession, used in figure labels and provenance.
    """

    expression: pd.DataFrame
    samples: pd.DataFrame
    name: str

    def __post_init__(self) -> None:
        if not self.expression.index.equals(self.samples.index):
            raise ValueError("expression and samples are not aligned")

    @property
    def X(self) -> np.ndarray:
        return self.expression.to_numpy(dtype=float)

    @property
    def y(self) -> np.ndarray:
        return self.samples["label"].to_numpy(dtype=int)

    @property
    def groups(self) -> np.ndarray | None:
        """Patient identifiers, or None when the study is not paired."""
        if "patient" not in self.samples:
            return None
        return self.samples["patient"].to_numpy()

    def __len__(self) -> int:
        return len(self.samples)


def _read_metadata(path: Path) -> dict[str, list[str]]:
    """Collect the ``!``-prefixed header lines, keyed by field name.

    A field can appear several times (GEO writes one
    ``!Sample_characteristics_ch1`` line per annotated attribute), so values
    accumulate in a list and the caller decides which occurrence it wants.
    """
    meta: dict[str, list[str]] = {}
    with gzip.open(path, "rt", errors="replace") as fh:
        for line in fh:
            if line.startswith(TABLE_BEGIN):
                break
            if not line.startswith("!"):
                continue
            key, _, rest = line.rstrip("\n").partition("\t")
            values = [v.strip().strip('"') for v in rest.split("\t")]
            meta.setdefault(key.lstrip("!"), []).extend(values)
    return meta


def _read_table(path: Path) -> pd.DataFrame:
    """Read the expression table as probes x samples."""
    with gzip.open(path, "rt", errors="replace") as fh:
        for line in fh:
            if line.startswith(TABLE_BEGIN):
                break
        else:
            raise ValueError(f"{path.name}: no {TABLE_BEGIN} marker")

        table = pd.read_csv(
            fh,
            sep="\t",
            index_col=0,
            comment="!",  # stops at series_matrix_table_end
            na_values=["null", "NA", ""],
        )

    table.index = table.index.astype(str).str.strip('"')
    table.columns = [str(c).strip('"') for c in table.columns]
    table.index.name = "probe"
    return table


def _sample_titles(meta: dict[str, list[str]]) -> list[str]:
    key = "Sample_title"
    if key not in meta:
        raise ValueError("series matrix has no !Sample_title line")
    return meta[key]


def label_from_text(text: str) -> int | None:
    """Map a GEO free-text sample descriptor to a binary class label.

    Returns 1 for tumour, 0 for normal/control, None when neither pattern is
    present. Returning None rather than defaulting to a class is deliberate:
    an unrecognised descriptor must drop the sample loudly, not silently
    assign it to the majority class.
    """
    lowered = text.lower()

    # Neutralise negated forms before looking for the tumour pattern. '-' is a
    # non-word character, so \btumour\b matches *inside* 'non-tumour': without
    # this, 'adjacent non-tumour tissue' matches both classes and is discarded
    # as ambiguous, when it is unambiguously normal. GEO uses this phrasing for
    # adjacent-normal samples routinely, so the cost is dropped controls.
    lowered = re.sub(
        r"\bnon-?\s?(tumors?|tumours?|cancerous|malignant|neoplastic)\b",
        " normal ",
        lowered,
    )

    # Plurals are optional throughout: GEO source names include both
    # 'Human Lung Tumor' and 'frozen tissue of primary lung tumors', and a
    # \b-terminated singular silently drops the entire second study.
    tumour = re.search(
        r"\b(tumors?|tumours?|carcinomas?|adenocarcinomas?|cancers?)\b", lowered
    )
    normal = re.search(
        r"\b(normals?|controls?|non-?tumors?|non-?tumours?|adjacent)\b", lowered
    )
    if tumour and not normal:
        return 1
    if normal and not tumour:
        return 0
    return None


def patient_from_title(title: str) -> str | None:
    """Extract a patient identifier from a GEO sample title.

    Recovering the patient is what makes patient-level cross-validation
    possible. Without it, a random split puts one patient's tumour sample in
    training and their adjacent-normal sample in test; the classifier can then
    recognise the *person* rather than the disease, and the resulting accuracy
    is not a prediction estimate at all. This is the second leakage mode the
    audit measures.

    Two title conventions appear in the cohorts used here, so both are handled:

    ``Lung Tumor_GT00006`` / ``Normal Lung_GT00006``  (GSE10072)
        An alphanumeric subject code, usually suffixed.
    ``Tumor 2`` / ``Control 2``                        (GSE18842)
        A bare subject number; the same number in a tumour and a control title
        is the same patient.

    Returns None when no identifier is present, which the caller treats as "this
    study is not paired" rather than inventing one per sample.
    """
    text = title.strip()

    # A GEO accession is not a patient. Some series title their samples with the
    # accession, which the subject-code pattern below would happily accept --
    # and because accessions are unique per sample, every sample would become
    # its own "patient". StratifiedGroupKFold would then behave exactly like a
    # random split while appearing to respect patients: the group leak this
    # module exists to measure, hidden by the code meant to prevent it.
    if re.fullmatch(r"gs[me]\d+", text, flags=re.IGNORECASE):
        return None

    # An explicit alphanumeric subject code, e.g. GT00006, PT_1042, S-17.
    # The leading boundary is (start | whitespace | _ | -) rather than \b,
    # because \b does not match between '_' and a letter -- '_GT00006' would
    # otherwise be missed, which is exactly the GSE10072 convention.
    match = re.search(r"(?:^|[\s_-])([A-Za-z]{1,4}[-_]?\d{3,})\s*$", text)
    if match:
        return match.group(1).upper()

    # A bare trailing number following a class word: 'Tumor 2', 'Control 2'.
    match = re.search(
        r"\b(?:tumor|tumour|control|normal|cancer)\b[\s_-]*(\d{1,4})\s*$",
        text,
        flags=re.IGNORECASE,
    )
    if match:
        return f"S{int(match.group(1)):04d}"

    return None


def _characteristics(meta: dict[str, list[str]], n_samples: int) -> pd.DataFrame:
    """Reshape the ``!Sample_characteristics_ch1`` lines into a sample table.

    GEO writes one line per annotated attribute, each with one value per sample,
    and each value is usually ``"field: value"``. The field name is taken from
    the first sample's value, because GEO repeats it on every sample. Columns
    whose name collides (some series annotate two different attributes with the
    same label) are suffixed rather than silently overwritten.
    """
    key = "Sample_characteristics_ch1"
    if key not in meta:
        return pd.DataFrame(index=range(n_samples))

    flat = meta[key]
    if len(flat) % n_samples != 0:
        raise ValueError(
            f"{len(flat)} characteristics values do not divide into "
            f"{n_samples} samples"
        )

    columns: dict[str, list[str]] = {}
    for start in range(0, len(flat), n_samples):
        block = flat[start : start + n_samples]
        first = block[0]
        field = (
            first.split(":", 1)[0].strip().lower()
            if ":" in first
            else "characteristic"
        )
        field = re.sub(r"[^a-z0-9]+", "_", field).strip("_") or "characteristic"

        values = [v.split(":", 1)[1].strip() if ":" in v else v.strip() for v in block]

        name = field
        suffix = 2
        while name in columns:
            name = f"{field}_{suffix}"
            suffix += 1
        columns[name] = values

    return pd.DataFrame(columns)


def load_series_matrix(path: str | Path, name: str | None = None) -> Cohort:
    """Load one GEO series matrix into a Cohort.

    Samples whose descriptor matches neither class are dropped, and the count
    is available afterwards as ``cohort.samples.attrs['dropped']`` so the
    exclusion appears in the audit rather than vanishing.
    """
    path = Path(path)
    name = name or path.name.split("_")[0]

    meta = _read_metadata(path)
    table = _read_table(path)

    titles = _sample_titles(meta)
    sources = meta.get("Sample_source_name_ch1", [""] * len(titles))
    accessions = meta.get("Sample_geo_accession", list(table.columns))

    if not (len(titles) == len(accessions) == table.shape[1]):
        raise ValueError(
            f"{name}: {len(titles)} titles, {len(accessions)} accessions, "
            f"{table.shape[1]} data columns -- header and table disagree"
        )

    rows = []
    for accession, title, source in zip(accessions, titles, sources, strict=True):
        # Prefer the source field: it names the tissue explicitly. Fall back to
        # the title, which in some series is the only place the class appears.
        label = label_from_text(source)
        if label is None:
            label = label_from_text(title)
        rows.append(
            {
                "sample": accession,
                "title": title,
                "source": source,
                "label": label,
                "patient": patient_from_title(title),
            }
        )

    samples = pd.DataFrame(rows)

    # Attach the clinical annotation. Kept alongside the tissue label because
    # the audit needs a second, harder prediction target: tumour-vs-normal is
    # separable enough that no protocol can distinguish itself on it (see
    # README), so the leakage demonstration runs on a clinical label instead.
    chars = _characteristics(meta, len(titles))
    if not chars.empty:
        samples = pd.concat([samples, chars], axis=1)

    samples = samples.set_index("sample")
    unlabelled = int(samples["label"].isna().sum())
    samples = samples[samples["label"].notna()].copy()
    samples["label"] = samples["label"].astype(int)

    expression = table.loc[:, samples.index].T
    expression.index.name = "sample"

    # Probes with any missing value are dropped rather than imputed: an imputed
    # feature in a leakage demonstration would confound the thing being
    # measured.
    keep = expression.notna().all(axis=0)
    expression = expression.loc[:, keep]

    samples.attrs["dropped"] = unlabelled
    samples.attrs["probes_dropped_for_missing"] = int((~keep).sum())

    return Cohort(expression=expression, samples=samples, name=name)


def align_cohorts(train: Cohort, test: Cohort) -> tuple[Cohort, Cohort]:
    """Restrict two cohorts to their shared probes, preserving column order.

    Called before external validation. The shared-probe count is recorded on
    both cohorts' ``samples.attrs`` so the README can state how much of the
    feature space survived, instead of implying the platforms matched exactly.
    """
    shared = train.expression.columns.intersection(test.expression.columns)
    if len(shared) == 0:
        raise ValueError(
            f"{train.name} and {test.name} share no probes; a platform "
            "mapping step is needed"
        )

    shared = pd.Index(sorted(shared))
    out = []
    for cohort in (train, test):
        expression = cohort.expression.loc[:, shared]
        samples = cohort.samples.copy()
        samples.attrs = dict(cohort.samples.attrs)
        samples.attrs["shared_probes"] = len(shared)
        out.append(Cohort(expression=expression, samples=samples, name=cohort.name))
    return out[0], out[1]
