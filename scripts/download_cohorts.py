#!/usr/bin/env python3
"""Download the three GEO series matrices this audit uses.

Each file is fetched to a ``.part`` name and renamed only after the byte count
matches what the server advertised, so an interrupted transfer cannot be
mistaken for a complete one on the next run. A provenance line -- timestamp,
byte count, source URL -- is appended per file.

The cohorts:

GSE10072  training. Paired lung tumour / adjacent normal, and annotated with
          smoking status, which is what makes both tasks available from one
          cohort.
GSE18842  external test for the tissue task. Same design, different laboratory.
GSE31210  external test for the smoking task; GSE18842 carries no smoking
          annotation. Larger and on a superset platform, so probes intersect
          without cross-platform mapping.
"""

from __future__ import annotations

import sys
import time
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
LOG = RAW / "download_provenance.log"

ACCESSIONS = ("GSE10072", "GSE18842", "GSE31210")

URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/{stub}nnn/{acc}/matrix/"
    "{acc}_series_matrix.txt.gz"
)


def url_for(accession: str) -> str:
    # GEO buckets series by accession with the last three digits masked.
    return URL.format(stub=accession[:-3], acc=accession)


def expected_size(url: str) -> int | None:
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=60) as response:
        length = response.headers.get("Content-Length")
    return int(length) if length else None


def fetch(accession: str) -> None:
    url = url_for(accession)
    destination = RAW / f"{accession}_series_matrix.txt.gz"
    size = expected_size(url)

    if destination.exists() and size is not None and destination.stat().st_size == size:
        print(f"{accession}: already complete ({size:,} bytes)")
        return

    partial = destination.with_suffix(destination.suffix + ".part")
    print(
        f"{accession}: downloading {size:,} bytes"
        if size
        else f"{accession}: downloading"
    )
    urllib.request.urlretrieve(url, partial)

    written = partial.stat().st_size
    if size is not None and written != size:
        partial.unlink()
        raise RuntimeError(
            f"{accession}: got {written:,} bytes, expected {size:,}"
        )
    partial.rename(destination)

    with LOG.open("a") as handle:
        handle.write(
            f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\t"
            f"{destination.name}\t{written}\t{url}\n"
        )
    print(f"{accession}: {written:,} bytes")


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    for accession in ACCESSIONS:
        fetch(accession)
    if LOG.exists():
        print("\nprovenance:")
        print(LOG.read_text(), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
