# Which cross-validation leaks actually cost you accuracy?

Four validation protocols, three prediction tasks, three public lung-cancer
expression cohorts. Every protocol trains the identical classifier on the
identical data, so any difference in the reported AUC comes from the validation
protocol alone.

The question is not "is leakage bad" — it is **how much** each common mistake
inflates a published number, and under what conditions it inflates at all. The
answer here is less uniform than the usual advice implies.

## Headline

| Leak | Median AUC inflation | Paired test |
|---|---|---|
| Genes picked on all data | **+0.093** | p < 1e-6 |
| Split by sample, not patient | +0.016 | p = 0.18 |
| Scaled on all data | +0.004 | p = 0.35 |

*(paired smoking task, 20 fold assignments; inflation is measured within each
fold assignment against the honest protocol)*

Only **feature selection outside the fold** measurably inflates the estimate.
The other two leaks — the ones most often flagged in code review — do not
produce a detectable effect on these data, even where the design makes them
structurally possible.

Three things make that claim worth more than a single number:

**1. A saturated task hides every leak.** On tumour-vs-normal tissue, all four
protocols report AUC 1.00 and all three contrasts are exactly zero. There is no
headroom for a leak to exploit. A leakage demonstration run only on an easy task
shows nothing, and a paper reporting 0.99 on such a task is not necessarily
leaking — the task is simply easy.

**2. The group leak needs the label to be a patient property.** Splitting by
sample rather than patient only helps the classifier when both of a patient's
samples carry the same label, so recognising the patient predicts the label. On
the tumour-vs-normal task each patient contributes one sample of each class, and
recognising the patient is actively *anti*-predictive: on synthetic noise with
that structure the protocol scores 0.03 (5 draws, range 0.01–0.04), far below
chance, because the sample nearest a held-out one is its own patient's
oppositely-labelled partner. Paired samples do not
imply a group leak; paired samples *plus a patient-level label* do.

**3. Even then, it stays small here.** The smoking status label is patient-level
and 62% of samples belong to a patient with a partner in the data — the leak is
structurally available — and it still buys only +0.016 (p = 0.18). Reported as
an honest negative: on these cohorts, patient-level splitting is the right thing
to do and defensible on principle, but it is not what separates the credible
results from the inflated ones.

## The finding that matters more than any leak

The honest cross-validated AUC for smoking status is **0.85**. On an independent
cohort it is **0.52** — inside the label-permuted chance band (0.45–0.54).

The diagnostic explains it: a classifier trained to tell the two *cohorts* apart
scores **AUC 1.00**. The cohorts are perfectly separable, so the signal the
model learned within one study does not exist in the other. No cross-validation
protocol on the first cohort — honest or leaky — would have predicted this.

Removing every leak from the analysis would have moved the reported number by
0.09. Validating externally moved it by 0.33.

## Tasks

| Task | n | Paired patients | Purpose |
|---|---|---|---|
| `tissue` | 107 | 33 | Saturated negative control — no headroom |
| `smoking` | 58 | 0 | Removes the tissue confound; unpaired |
| `smoking_paired` | 107 | 33 | Restores pairing so the group leak is possible |

The third task exists because of a near-miss worth recording: the `smoking` task
has **zero** paired patients, so patient-level k-fold there reduces to ordinary
k-fold. Its group-leak contrast nonetheless came out at +0.021 with p = 0.045 —
a nominally significant "leak" that is pure fold geometry. It was on its way
into a figure captioned as leakage. The paired variant accepts tissue type as a
confound in exchange for a design where each protocol's contrast measures the
error its name describes.

## Protocols

- `honest` — feature selection, scaling and splitting all inside the fold;
  patient-level `StratifiedGroupKFold`. Raises rather than falling back if
  patient identifiers are missing, because silently degrading to a random split
  is the exact bug under audit.
- `leaky_features` — genes ranked on the full dataset before splitting.
- `leaky_scaling` — standardisation fitted on the full dataset.
- `leaky_groups` — random split by sample, ignoring patient identity.

## Data

Three GEO series matrices, downloaded by `scripts/download_cohorts.py`:

| Accession | Platform | Role |
|---|---|---|
| GSE10072 | GPL96 | Training cohort, both tasks |
| GSE18842 | GPL570 | External test set, tissue task |
| GSE31210 | GPL570 | External test set, smoking tasks |

The download writes to a `.partial` name and renames only after the byte count
matches what the server advertised, so an interrupted transfer cannot pass as
complete. Each file appends a line to `data/raw/download_provenance.log`.

## Running it

```bash
python scripts/download_cohorts.py     # ~90 MB, skips complete files
PYTHONPATH=src python scripts/run_audit.py
PYTHONPATH=src python -m pytest tests/ -q
```

`run_audit.py` writes `results/` and regenerates `figures/`. Runtime is a few
minutes on a laptop.

## Two bugs the tests caught

Both were found by the test suite, in the code whose job is to prevent leakage:

- **`non-tumour` matched the tumour pattern.** The hyphen is a non-word
  character, so a `\b`-delimited `tumour` matches inside `non-tumour`; samples
  labelled "adjacent non-tumour tissue" matched both classes and were discarded
  as ambiguous. Cost: silently dropped controls.
- **A GEO accession was accepted as a patient identifier.** Accessions are
  unique per sample, so every sample would have become its own patient — making
  patient-level splitting behave exactly like a random split while reporting
  itself as patient-aware. The leak the repository exists to measure, hidden by
  the code meant to prevent it.

The suite is 74 tests and needs neither network access nor the raw downloads;
its centre is a pure-noise negative control, where the honest protocol must land
at chance and the selection leak must land above it.

## Reading the figures

`fig1_protocols.png` — cross-validated AUC per protocol per task, one point per
fold assignment, with each task's external-cohort AUC as a dashed rule. The
gap between the cloud and the rule is the point of the whole repository.

`fig2_diagnostics.png` — (a) paired inflation per leak, with non-significant
contrasts drawn hollow and marked, so +0.093 is not read alongside +0.016 as
though both were measured effects; (b) full-data selection returns an identical
gene list in every fold, which looks like reproducibility and is an artefact of
the leak; (c) the cohort-discriminability result against the permuted chance
band.
