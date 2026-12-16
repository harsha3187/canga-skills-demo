# Azure ML for the fraud experiment and replay endpoint

Use Azure ML Python SDK v2 for a pipeline with a sweep step, MLflow for metrics,
and one managed online endpoint with a custom scoring script. Azure ML CLI v2
with YAML is an alternative for the same [pipeline and sweep][pipeline].
This is a recommendation for [the demo](https://github.com/harsha3187/canga-skills-demo/issues/1),
not a deployment result. No resources were provisioned or jobs run.

## From data to replay

1. **Pin the input.** Register the credit card CSV as a versioned `uri_file`.
   The [asset version][data] is immutable but points to storage. Keep each
   source file at a separate path, record its checksum and pin the version
   rather than using `latest`. Save this experiment's split assignments.
2. **Compare networks in Azure ML.** Chain preparation, training and offline
   evaluation as [pipeline components][pipeline]. Run a sweep per architecture
   on the same train and validation splits. For example, maximize validation
   average precision. The [sweep objective][tuning] must exactly match the
   metric name logged with `mlflow.log_metric`. Also log precision, recall,
   false alarm count and threshold. Select the model and threshold on validation
   data, then evaluate once on the held-out split, outside the sweep.
3. **Register the selected artifact.** Save preprocessing, feature order and
   threshold with the weights. [Register a versioned model][models] from the
   selected job's named output (`azureml://jobs/<run-id>/outputs/<output>/paths/<path>`).
   Record the run ID and pin the model and environment versions for replay.
4. **Serve only the replay.** [MLflow no-code deployment][nocode] can infer
   the environment and scoring logic for compatible models. For this contract,
   prefer a [managed online deployment][serve] with `score.py`: load the bundle
   in `init()` and use `run()` to score Time, Amount and V1–V28. Pass the
   generated ID through without using it as a feature. Return ID, fraud score,
   review flag and pinned model version. Keep Class offline. Check score and
   flag parity against the offline run before the demo.

## Checks before spending

- **Operator and jobs:** [AzureML Data Scientist][roles] can work in an existing
  workspace but cannot create or delete compute. Use existing compute or arrange
  AzureML Compute Operator access separately. For identity-based storage, choose
  the [compute managed identity][jobs] and scope [Storage Blob Data Reader][blob]
  to inputs and Storage Blob Data Contributor to outputs.
- **Endpoint and caller:** Verify the [endpoint identity][identity] can pull
  the image (`AcrPull`) and read model blobs (Storage Blob Data Reader on the
  default datastore). Separately, use [Microsoft Entra authentication][auth]
  (`aad_token`) and grant the replay client `onlineEndpoints/score/action`
  at the endpoint scope.
- **Quota:** Check [subscription usage by region and VM family][quota] before
  choosing trial concurrency. GPU quota can be zero. Start with a CPU trial
  if needed. For [SKUs subject to upgrade reserve][reserve], budget quota for
  `ceil(1.2 × replicas) × cores per VM`. One four-core replica needs eight
  cores of quota, not two running replicas.
- **Cost:** [Cap total trials, concurrent trials and timeout][pipeline]. Set the
  [training cluster minimum to zero][idle] so idle nodes deallocate. Estimate
  deployment VM time and storage separately. Delete the demo endpoint and
  deployments after replay; [even failed deployments can incur charges][cost].
  Confirm actual regional prices, available quota, permissions and a spending
  limit before running.

[pipeline]: https://learn.microsoft.com/azure/machine-learning/how-to-use-sweep-in-pipeline?view=azureml-api-2
[data]: https://learn.microsoft.com/azure/machine-learning/how-to-create-data-assets?view=azureml-api-2
[tuning]: https://learn.microsoft.com/azure/machine-learning/how-to-tune-hyperparameters?view=azureml-api-2
[models]: https://learn.microsoft.com/azure/machine-learning/how-to-manage-models?view=azureml-api-2
[nocode]: https://learn.microsoft.com/azure/machine-learning/how-to-deploy-mlflow-models-online-endpoints?view=azureml-api-2
[serve]: https://learn.microsoft.com/azure/machine-learning/how-to-deploy-online-endpoints?view=azureml-api-2
[roles]: https://learn.microsoft.com/azure/machine-learning/how-to-assign-roles?view=azureml-api-2
[jobs]: https://learn.microsoft.com/azure/machine-learning/how-to-read-write-data-v2?view=azureml-api-2
[blob]: https://learn.microsoft.com/azure/machine-learning/how-to-administrate-data-authentication?view=azureml-api-2
[identity]: https://learn.microsoft.com/azure/machine-learning/how-to-access-resources-from-endpoints-managed-identities?view=azureml-api-2
[auth]: https://learn.microsoft.com/azure/machine-learning/how-to-authenticate-online-endpoint?view=azureml-api-2
[quota]: https://learn.microsoft.com/azure/machine-learning/how-to-manage-quotas?view=azureml-api-2
[reserve]: https://learn.microsoft.com/azure/machine-learning/concept-endpoints-online?view=azureml-api-2
[idle]: https://learn.microsoft.com/azure/machine-learning/how-to-manage-optimize-cost?view=azureml-api-2
[cost]: https://learn.microsoft.com/azure/machine-learning/concept-plan-manage-cost?view=azureml-api-2
