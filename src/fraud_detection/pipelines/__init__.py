"""Train, tune and test the fraud models in Azure ML, within decision #9's run limits (#25).

- `plan` lists the 34 training runs and checks the settings against them.
- `runs` trains one run into a run folder, and loads run folders and the registered bundle.
- `select` re-scores run folders on validation and makes each stage's choice.
- `evaluate` scores the frozen winner on the test rows once, guarded by a claim.
- `tracking` opens one MLflow run per payload.
- `graph` renders the three Azure ML workflows; `driver` submits them.

`python -m fraud_detection.pipelines` is the entry point for the jobs and for the owner.
"""
