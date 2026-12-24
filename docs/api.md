# PyMTLF HTTP API

## Scope and Ownership

PyMTLF is a private backend of one containing Go NWDAF. The Go NWDAF owns the
public SBI surface, peer transport, NRF access, and ADRF forwarding. PyMTLF owns
the backend state and decisions reached through the routes below. Go forwards
standard-API requests to PyMTLF at the same standard paths, so the Model
Provision, Model Monitor, and Model Training routes use 3GPP API names, and
PyMTLF owns their resource identifiers.

PyMTLF serves two listeners:

| Listener | Settings | Routes |
| --- | --- | --- |
| Internal | `server` | Requests forwarded by Go, callbacks under the MTLF endpoint, and readiness. |
| External | `external_server` | Model and round-artifact downloads, ADRF data retrieval notifications, and the private training trigger. |

The implementation is authoritative:

- route registration: `src/py_mtlf/app.py`;
- route handlers: `src/py_mtlf/api/`;
- wire models: `src/py_mtlf/wire/`; and
- runtime owners: `src/py_mtlf/core/`.

FastAPI exposes the exact running schema through `/openapi.json`, `/docs`, and
`/redoc`.

## Route Availability

| Runtime capability | Routes enabled |
| --- | --- |
| Always | readiness, artifact download, ADRF retrieval notifications |
| FL Server engine | Model Provision, Model Monitor, Model Training notification callbacks |
| FL Client engine | Model Training subscription create, replace, patch, and delete |
| Top-level coordinator with private trigger enabled | federated training-request routes |

## Complete Inbound Route Summary

### Readiness and artifacts

| Caller | Method and path | Success | Purpose |
| --- | --- | --- | --- |
| Operator | `GET /health/ready` (internal) | `200` or `503` | Report process identity and artifact readiness. |
| Model consumer | `GET /internal/v1/artifacts/{artifact_key}` (external) | `200` | Download an immutable completed-model bundle. |
| FL peer | `GET /internal/v1/fl-artifacts/{process_id}/{participant_id}/{round_indicator}/{role}/{digest}` (external) | `200` | Download a temporary round artifact by its exact identity and digest. |

Completed bundles use immutable cache headers and a SHA-256 ETag. Round
artifacts are temporary workspace objects and are removed with their FL
lifecycle.

### Training-data retrieval

| Caller | Method and path | Success | Purpose |
| --- | --- | --- | --- |
| ADRF (external listener) | `POST /callbacks/adrf-data-retrieval` | `204` | Deliver a data retrieval notification to the dataset coordinator. The retrieval subscription's `notificationURI` is `external_server.base_url` plus this path, and Go does not rewrite it. |

An FL Client takes the UEs of a flat Training subscription from `tgtRepUe`,
expands Internal Groups through the UDM, finds an ADRF that provides
`nadrf-datamanagement` through NRF, and retrieves each UE's data for the first
`timeWindows` entry. `minNumSamples` decides whether the data is enough.

### Model Provision

| Caller | Method and path | Success | Purpose |
| --- | --- | --- | --- |
| PyAnLF through Go | `POST /nnwdaf-mlmodelprovision/v1/subscriptions` | `201` | Create a provision resource. |
| PyAnLF through Go | `PUT /nnwdaf-mlmodelprovision/v1/subscriptions/{subscription_id}` | `200` | Replace a provision resource. |
| PyAnLF through Go | `DELETE /nnwdaf-mlmodelprovision/v1/subscriptions/{subscription_id}` | `204` | Delete a provision resource and cancel pending delivery. |

The request and response use the implemented Release 18-shaped
`NwdafMLModelProvSubsc` representation. Immediate reporting may include the
matching model notification in the response; otherwise PyMTLF dispatches the
notification asynchronously through Go with
`POST /internal/notifications/nnwdaf-mlmodelprovision`.

### Model Monitor

| Caller | Method and path | Success | Purpose |
| --- | --- | --- | --- |
| PyAnLF through Go | `POST /nnwdaf-mlmodelmonitor/v1/registrations` | `201` | Register one local model-use scope. |
| PyAnLF through Go | `DELETE /nnwdaf-mlmodelmonitor/v1/registrations/{registration_id}` | `204` | Remove the scope and reconcile its downstream monitor subscription. |
| Producer NWDAF through Go | `POST /callbacks/monitor/{notifCorrId}` | `204` | Deliver an accuracy-monitoring notification. |

Monitor notifications are correlated by `notifCorrId`. A degradation decision
may trigger the configured top-level coordinator only when
`orchestration.trigger` is `degradation`.

### Model Training

| Caller | Method and path | Success | Required engine |
| --- | --- | --- | --- |
| Peer NWDAF through Go | `POST /nnwdaf-mlmodeltraining/v1/subscriptions` | `201` | FL Client |
| Peer NWDAF through Go | `PUT /nnwdaf-mlmodeltraining/v1/subscriptions/{subscription_id}` | `200` | FL Client |
| Peer NWDAF through Go | `PATCH /nnwdaf-mlmodeltraining/v1/subscriptions/{subscription_id}` | `200` | FL Client |
| Peer NWDAF through Go | `DELETE /nnwdaf-mlmodeltraining/v1/subscriptions/{subscription_id}` | `204` | FL Client |
| Peer NWDAF through Go | `POST /callbacks/training/{notifCorreId}` | `204` | FL Server |

PyMTLF generates the subscription ID on create and returns a `Location` under
the external API root of its containing Go NWDAF. Replace, patch, and delete
use that identifier in the path. The FL Server builds each `notifUri` from the
MTLF endpoint it reads from Go: `{endpoint}/callbacks/training/{notifCorreId}`.

The request representation includes the implemented Release 18 Model Training
fields plus the current project-defined properties:

| Property | Meaning |
| --- | --- |
| `flTopology` | Recursive node instruction carrying candidates, direct-child policy, training strategy, reporting cadence, and descendants. Accepted only at Create; a PUT or PATCH that carries it gets 403. |
| `retainedResultReq` | Requests the latest retained result for the correlated procedure. Not executed: `true` gets 403. |

Model Training notifications may add:

| Property | Meaning |
| --- | --- |
| `flTopologyReport` | Recursive report of realized direct-child and descendant state. |
| `retainedResultStatus` | Result of a retained-result request. |

The current topology policy can express additional-candidate authority,
additional-candidate priority, selection method, minimum available nodes,
training fraction, minimum training nodes, failure acceptance, and minimum
completion rate. PyMTLF uses only the explicit children and does not accept
a policy with `allowAdditionalCandidates: true`. The current strategy
requires `method: fedProx`, an aggregation name, and
`methodParameters.proximalMu`. `reportAfter` carries a positive count and a
unit; a Leaf counts epochs, and a Branch reports after exactly one round, so a
Branch `reportAfter` with a larger round count is rejected with 403.

A Branch accepts a traffic (`UE_COMMUNICATION`) model whose format is in its
`client.model_interoperability_ids`, or an image-classification model. It asks
its children for the data it was asked for: the same `dataAvReq.inpEvents`, time
window, and UE group, with `mLEventFilter.networkArea.tais` limited for each
child to the TAIs that child's NRF profile serves. A child that serves none of
them fails the Branch preparation; a filter without `networkArea` is forwarded
unchanged.

A Branch also serves final validation (`mLAccChkFlg` and `skipFlInd`): it sends
the same `PATCH`, with the model reference unchanged, to its children and answers
once all of them succeeded. Its `ACCURACY_CHECK` result carries the summed error
and actual values and `subordinate_validation_summaries`, one per child.

Each direct parent-child edge has its own `subscriptionId` and `notifCorreId`.
`mlCorreId` correlates the edge-local resources that belong to one hierarchical
procedure. `roundInd` remains local to the Model Training relationship that
carries it.

### Federated training trigger

These routes exist only when the top-level coordinator is configured with
`orchestration.trigger: api`. With `trigger: degradation`, training is triggered
only by accuracy degradation.

| Caller | Method and path | Success | Purpose |
| --- | --- | --- | --- |
| Experiment controller | `POST /internal/v1/federated-learning/training-requests` | `202` | Submit one model family for training with a caller-provided UUIDv4 request ID. |
| Experiment controller | `GET /internal/v1/federated-learning/training-requests/{request_id}` | `200` | Read request state, plan identity, progress, result digest, or failure. |

## Outbound Dependencies Through Go NWDAF

PyMTLF does not perform public SBI routing itself. It reads its local
information from `GET /internal/nwdaf-context` and sends every outbound request
to the standard API path on the Go internal API, naming the peer with
`X-NWDAF-Target-Api-Root`:

| Go internal path | Purpose |
| --- | --- |
| `GET /nnrf-disc/v1/nf-instances` | Resolve UDM, ADRF, FL participants, or model-monitor peers through NRF discovery. |
| `GET /nudm-sdm/v2/group-data/group-identifiers` | Expand an Internal Group in `tgtRepUe` into member SUPIs. |
| `/nadrf-datamanagement/v1/data-retrieval-subscriptions...` | Create and remove ADRF data retrieval subscriptions for training data. |
| `/nnwdaf-mlmodeltraining/v1/subscriptions...` | Create, update, or remove peer Model Training resources. |
| `/nnwdaf-mlmodelmonitor/v1/subscriptions...` | Reconcile Model Monitor subscriptions at the producer. |
| `/nadrf-mlmodelmanagement/v1/mlmodel-store-records...` | Publish, query, or remove ADRF model records. |
| `POST /internal/notifications/{apiName}` with `X-NWDAF-Target-Uri` | Send Model Training and Model Provision notifications. |

Go marks each response with `X-NWDAF-Response-Source`. PyMTLF treats `GO` with
`502` or `504` as an unreachable peer. The other value is `PEER`, a response
forwarded from the peer.

## Error Representation

Standard-shaped private operations return `application/problem+json` errors.
Malformed request bodies and candidate extension violations return `400` with
`INVALID_MSG_FORMAT` and, when available, `invalidParams`. Candidate fields on
a Model Training resource that did not negotiate supported feature 3
(HierarchicalFLOrch) return `403 ML_MODEL_TRAINING_REQS_NOT_MET` with `suppFeats`
in `invalidParams`; the FL Client checks PUT and PATCH and the FL Server checks
notifications. Missing resources
return `404 RESOURCE_NOT_FOUND`. Unavailable runtime state returns `503` with
the corresponding cause.

Routes outside these standard-shaped families may return the private
`PrivateError` representation. Request validation for standard-shaped private
paths is normalized to HTTP `400`; other FastAPI validation failures use HTTP
`422`.

## Experiment Output

When experiment recording is enabled, PyMTLF writes node-local append-only
records to `<directory>/<mlCorreId>/observations.jsonl`. Record families
include:

- `MODEL_TRAINING_OPERATION` for sent and received create, replace, patch,
  delete, and notification operations;
- candidate, edge, repair, and topology-acceptance decisions;
- `ROUND_AGGREGATION` participant and acceptance outcomes;
- `MODEL_EVALUATION` validation loss and accuracy; and
- `MODEL_ARTIFACT_SAVED` for the Root final model.

The recorder preserves `subscriptionId`, peer NF instance identity, operation
direction, request start time, result time, outcome, cause, relevant message
fields, `roundInd`, and `mlCorreId` when those values exist at the recording
point. Every file contains observations from its local PyMTLF process only.
