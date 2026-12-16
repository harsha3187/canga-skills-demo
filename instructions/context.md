# Phase 1: Credit card fraud detection with deep learning in Azure ML

## Resume planning

Use Wayfinder to continue the existing [Phase 1 fraud detection epic](https://github.com/harsha3187/canga-skills-demo/issues/1).
The goal is an implementation-ready plan. Do not write application code, provision
resources, run experiments or deploy models during planning.

Follow [continuous planning](planning.md) from the first available ticket through
the implementation epic and owner approval. Use GitHub Issues for progress and handoff.

## What to plan

- **Azure access and cost:** Use the selected MCAPS subscription. Before choosing
  compute, complete [Verify MCAPS workspace access, training quota and budget](https://github.com/harsha3187/canga-skills-demo/issues/14).
  Plan a dedicated workspace in a permitted region with available quota and capacity.
  Require separate spending approval and live workspace checks before training.
  Keep subscription and workspace identifiers, credentials and internal budget details
  out of Git and GitHub Issues.
- **Data pipeline:** Download and validate the [Kaggle credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
  and register it as a versioned Azure ML data asset. Define independent training,
  validation and test sets. Fit feature transformations on training data only.
- **Training pipeline:** Run all training and experimentation in Azure ML. Compare
  deep learning models, feature extraction and engineering techniques, ways to handle
  rare fraud cases, and optimization methods within the approved compute budget.
- **Evaluation:** Log precision, recall, average precision and false alarm counts
  for each experiment. Decide how many false alarms are acceptable, then use validation
  results to choose the model and review threshold. Reserve the test set for final
  evaluation. Run bulk evaluation offline.
- **Inference:** Plan one Azure ML online endpoint. Simulate a payment by replaying
  a held-out row with a generated transaction ID, `Time`, `Amount` and `V1` through
  `V28`. Keep `Class` for evaluation only. Return the ID, fraud score, review flag
  and model version. A review flag does not approve or decline a payment.

## Boundaries

The dataset does not establish debit card performance or provide the transformation
needed to turn raw payments into `V1` through `V28`. Leave debit card validation and
live payment integration for later. Keep this work independent of the colleague's
traditional machine learning experiments, including data splits and evaluation.

Branch from `deep-learning-experimentation` and target it for all implementation PRs.
Wayfinder research branches are references only: no PR or merge.
