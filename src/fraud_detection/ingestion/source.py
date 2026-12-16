"""Pinned facts about the Kaggle credit card fraud dataset, and what a valid copy must contain.

Decisions #2 and #5 fix these values. Changing any of them changes which data the project trusts, so
each change needs a reviewed pull request.
"""

from dataclasses import dataclass

KAGGLE_HANDLE = "mlg-ulb/creditcardfraud/versions/3"
KAGGLE_VERSION = 3
FILE_NAME = "creditcard.csv"
SOURCE_URL = "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
# Kaggle's file listing for version 3. Recorded as a warning when it differs, not a failure.
LISTED_SIZE_BYTES = 150_828_752

LICENSE = (
    "Database: Open Database License (ODbL) 1.0, https://opendatacommons.org/licenses/odbl/1-0/; "
    "contents: Database Contents License (DbCL) 1.0, https://opendatacommons.org/licenses/dbcl/1-0/"
)
ATTRIBUTION = (
    "Credit card fraud dataset by Worldline and the Machine Learning Group of Universite Libre de "
    f"Bruxelles (ULB). Cite the papers listed at {SOURCE_URL}."
)

COLUMNS: tuple[str, ...] = ("Time", *(f"V{i}" for i in range(1, 29)), "Amount", "Class")

ASSET_NAME = "creditcardfraud"
ASSET_VERSION = "1"

# SHA-256 of version 3's creditcard.csv. Set it only through a reviewed change, computed from your
# own download of version 3 on an approved machine (and checked against a job's report, if one ran).
# Never guess it, and never take it only from a job's output, which any job can overwrite. While it
# is None, registration and the staged upload route are refused.
KAGGLE_V3_SHA256: str | None = None


@dataclass(frozen=True)
class ExpectedDataset:
    """Row and fraud counts a file must have, and its exact header."""

    rows: int
    fraud_rows: int
    columns: tuple[str, ...] = COLUMNS


KAGGLE_V3 = ExpectedDataset(rows=284_807, fraud_rows=492)
