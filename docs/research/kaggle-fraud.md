# Kaggle credit card fraud: what we can replay

Use held-out rows to simulate payments. The [ULB data card][card] describes
the principal components but withholds the original features for confidentiality.
It provides no fitted transformation to reproduce `V1` through `V28` from raw
payment fields. Fitting a new PCA would not guarantee the same input space.
This supports [the planned replay][map], not live payment integration.

Reviewed public documentation and metadata on 2026-12-16. No transaction data
was downloaded or inspected.

## What the publisher reports

The [ULB card][card] credits Worldline and ULB's Machine Learning Group.
It covers two days in September 2013 for European cardholders. Of 284,807
transactions, 492 were fraudulent (0.172% on the card, 0.17275% calculated
from the counts). Predicting every transaction as genuine would score 99.83%
accuracy and catch no fraud. The card recommends precision-recall evaluation.
Two days cannot establish performance across seasons or on current traffic.

The [documented schema][metadata] implies 30 numeric inputs and one label:

| Field | Meaning | Replay use |
| --- | --- | --- |
| `Time` | Seconds since the first transaction, not an absolute timestamp | Preserve the original offset, not time since replay started. |
| `Amount` | Transaction amount; the card does not specify currency | Preserve the supplied value. |
| `V1`–`V28` | Anonymized PCA components | Pass all 28 values from the same row. |
| `Class` | 1 for fraud, 0 otherwise | Keep offline as the target, never a scoring input. |

Only `Time` and `Amount` bypassed PCA. The schema does not identify cards or
customers. [Generate an ID for replay][map] to match scores with labels, not as
a feature or evidence that customers are distinct across splits. The card
does not establish which rows were used to fit PCA or when labels became known.

## Access and reuse

[Kaggle metadata][metadata] lists `mlg-ulb/creditcardfraud` as public, version 3.
The [file listing][files] names one file, `creditcard.csv` (150,828,752 bytes).
For later ingestion, pin `mlg-ulb/creditcardfraud/versions/3` using
[KaggleHub's versioned download][download]. [KaggleHub][auth] requires sign-in
for private resources or public ones requiring consent. Confirm any consent
prompt and access from Azure ML at ingestion; public metadata alone does not
verify that path.

[Kaggle][metadata] lists Open Database for the database and Database Contents
for its contents. [DbCL §2][dbcl] allows reuse, including commercial use,
subject to [ODbL §§3–4][odbl]. Keep the dataset out of Git and retain the
source, license notices and [requested citations][card].

- Internal use of a derivative database does not trigger share-alike (§4.5).
- When redistributing the database publicly, retain notices and include the
  license or its URI. Public use of a Produced Work requires a source and
  license notice (§§4.2–4.3).
- Before external release, assess whether the output uses a derivative
  database. Public use of one, including via a Produced Work, triggers
  share-alike and an offer of the database or machine-readable changes
  (§§4.4–4.6). Do not assume all model artifacts are databases.

## Checks for the first Azure ML ingestion

These are proposed checks, not observations about the CSV:

1. Record the version, file size and SHA-256. Verify headers, column order,
   numeric parsing, finite values, missing values, ranges and binary labels.
   Reconcile row and fraud counts with the card.
2. Check `Time` bounds, ordering, gaps and ties. Count fraud and genuine rows
   by time window and in each proposed split before choosing cutoffs. Keep
   tied timestamps together for chronological evaluation.
3. Check exact duplicates, identical inputs with conflicting labels and
   overlap across splits. Report the effect of any exclusions on fraud counts.
   If one missed fraud changes recall materially (1 divided by the split's
   fraud count), report counts and uncertainty before ranking models.

[map]: https://github.com/harsha3187/canga-skills-demo/issues/1
[card]: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
[metadata]: https://www.kaggle.com/api/v1/datasets/view/mlg-ulb/creditcardfraud
[files]: https://www.kaggle.com/api/v1/datasets/list/mlg-ulb/creditcardfraud
[download]: https://github.com/Kaggle/kagglehub#download-dataset
[auth]: https://github.com/Kaggle/kagglehub#authenticate
[dbcl]: https://opendatacommons.org/licenses/dbcl/1-0/
[odbl]: https://opendatacommons.org/licenses/odbl/1-0/
