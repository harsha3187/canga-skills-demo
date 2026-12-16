"""Ingest the pinned Kaggle credit card fraud dataset, check it, and register it once in Azure ML.

The Azure ML command component in components/data/ runs `python -m fraud_detection.ingestion`.
Registration is a library call (`registration.register_validated_csv`) for the workflow driver.
Tests use synthetic CSV files and fake Kaggle and Azure ML clients, so CI never contacts either.
"""
