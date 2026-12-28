# PyMTLF

PyMTLF is the private Model Training Logical Function backend used by this
project's Go NWDAF. It is not an independently registered 3GPP network
function. The containing Go NWDAF owns public SBI resources, NRF interaction,
and peer-NWDAF transport; PyMTLF owns model lifecycle, training, federated
learning coordination, local artifacts, and experiment records.

## Current Capabilities

- flat federated learning with Server and Client engines;
- recursive hierarchical federated learning with Root, Intermediate, and Leaf
  behavior assigned by protocol relationships rather than fixed process types;
- MNIST and CIFAR-10 image-classification workloads backed by local `.npz`
  shards;
- protocol-driven topology formation, participant policy, branch replacement,
  and direct Leaf reparenting;
- model provision and accuracy-monitoring resources behind the containing Go
  NWDAF;
- ADRF-backed data retrieval and ML model publication;
- immutable model bundles and temporary round artifacts; and
- node-local JSONL experiment recording, validation metrics, and final-model
  export.

## Runtime Architecture

One PyMTLF process belongs to one Go NWDAF process. It reads the containing
NWDAF identity, its external API root, and the endpoint Go assigned to the MTLF
role from the Go internal API on first use:

```http
GET /internal/nwdaf-context
```

`containing_nwdaf.internal_api_root` names that internal API. Requests to
peers, NRF, and ADRF use the standard API paths on it with the
`X-NWDAF-Target-Api-Root` header; notifications use
`POST /internal/notifications/{apiName}` with `X-NWDAF-Target-Uri`.

PyMTLF serves two listeners. `server` receives what Go forwards, at the
standard API paths and the callback paths under the MTLF endpoint, plus
`/health/ready`. `external_server` serves model and round-artifact downloads,
ADRF data retrieval notifications, and the private training trigger to callers
that do not pass through Go; its
`base_url` is the address written into download URLs.

A seed model is served by this process's URL (`mLFileAddr`). With
`model_provision.store_seed_models_in_adrf: true` it is first stored in an ADRF
and served as `mLModelAdrf`, without a list of allowed consumers. Storing starts
with the process and is retried until it succeeds; until then subscriptions get
no report of that model, and they are notified once it is stored.

A new PyMTLF process starts with empty volatile subscription, round, and FL
procedure state. Durable model artifacts, model catalog state, and publication
checkpoints are stored separately.

The FL roles are enabled by configuration:

| Configuration | Enabled behavior |
| --- | --- |
| `federated_learning.server` | FL Server engine, participant coordination, aggregation, publication, provision, and monitoring. |
| `federated_learning.client` | FL Client engine, local preparation, training, validation, and upstream notifications. |
| Both `server` and `client` | Intermediate-capable process: Client toward its parent and Server toward its direct children. |
| `federated_learning.orchestration` | Top-level coordinator (`FLCoordinator`). `trigger` says what starts training and `topology` where the participants come from. |

Hierarchy roles are not fixed configuration modes. The Root sends a recursive
`flTopology` instruction through Model Training subscriptions. An Intermediate
process applies the instruction to its direct children, reports the realized
subtree with `flTopologyReport`, aggregates child results, and reports its
domain result upstream.

## Configuration Profiles

Tracked profiles are examples and must be adapted for a real deployment:

| File | Purpose |
| --- | --- |
| `config/fl-server.yaml` | Flat FL Server triggered by accuracy degradation. |
| `config/fl-server-tracking-area.yaml` | Hierarchical FL Server triggered by accuracy degradation, grouping the monitored Clients under Branches by tracking area. |
| `config/fl-client.yaml` | FL Client taking training data from ADRF for the UEs in `tgtRepUe`. |
| `config/fl-server-client.yaml` | Combined Server and Client engines for an Intermediate node. |
| `config/fl-server-hierarchy.yaml` | Root-side static hierarchical orchestration with a private manual trigger. |
| `config/fl-client-image-classification.yaml` | Local-shard MNIST example; change the dataset and interoperability identifier for CIFAR-10. |
| `config/topology/hierarchical-topology.yaml` | Example Root topology, participant policies, FedProx strategy, reporting cadence, and branch-failure action. |
| `config/topology/single-layer-topology.yaml` | Example topology without a Branch: the Root trains its Leaves directly, with the flat-equivalent Root policy. |

`federated_learning.orchestration` takes a `trigger` and a `topology`:

| `trigger` | `topology` | Behavior |
| --- | --- | --- |
| `degradation` | `none` | Trains the monitored scopes' Clients on accuracy degradation, then runs final validation, publication, and cutover. |
| `degradation` | `tracking_area` | As `degradation` with `none`, with the monitored scopes' Clients grouped under Branches by tracking area. |
| `api` | `file` | Follows the topology file and is triggered through the private API. |

With `trigger: degradation`, `trigger_delay_seconds` (default 0) holds an
accepted degradation that long before preparation, so that data of the new
conditions accumulates. The request stays `ACCEPTED`, further degradations are
discarded as during training, and the requested data window is the one ending
after the wait. Setting it with `trigger: api` is a startup error.

The data window a Server requests is `server.preparation_data_window_seconds`
long and ends `server.preparation_data_delay_seconds` (default 0) before the
request, so that late data is not asked for. A Branch forwards the window it was
asked for.

A process fails to start with any other pair, when
`federated_learning.topology.config_file` does not match `topology` (`file`
requires it, the others forbid it), or when the topology file does not load. It also
fails to start when a `server` key would never be read:
`server.client_training` with `topology: file` (epochs come from the topology's
`report_after`), `server.client_training.proximal_mu` without
`topology: tracking_area`, `server.final_validation` without
`trigger: degradation`, and either section on a Branch. The FL workspace is temporary and must not overlap
durable artifact, publication, model-state, or experiment-record directories.

## Grouping By Tracking Area

With `topology: tracking_area`, every monitored scope of the model family is a
Leaf, identified by the NF that registered the monitor and located by the TAIs
of its `networkArea`. The Root asks the NRF for NWDAFs with
`FL_SERVER_AND_CLIENT` for the same analytics and model format:

| Case | Result |
| --- | --- |
| One Branch's profile serves all of the Leaf's TAIs | The Leaf goes under that Branch. |
| No Branch does, including a Branch that registers no TAI | The Leaf is a direct child of the Root. |
| More than one does | The training fails. |

Every node must take part and succeed; a failure fails the training and nothing
is repaired. Every Leaf trains `server.client_training.epochs` epochs per round
with FedProx (`proximal_mu`) and sample-weighted aggregation.

The data requirement uses standard fields. The Root asks a Branch for the UPF
`USER_DATA_USAGE_TRENDS` of its Leaves' TAIs and UE group, so the Leaves of one
Branch must agree on `tgtUe` and on the event filter apart from `networkArea`.
A Branch forwards the requirement and time window, limiting
`networkArea.tais` for each child to the TAIs its NRF profile serves. A Leaf
trains on the ADRF records whose `networkArea` equals the one it was asked for.

`config/fl-server-tracking-area.yaml`, `config/fl-server-client.yaml` (Branch) and
`config/fl-client.yaml` (Leaf) are examples to adapt, not a set that starts
together on one host: the first two use the same ports. Give every node its own
`server.port`, `external_server.port` and `external_server.base_url`. Every
node's `federated_learning.artifact_download.allowed_origins` must list the
`external_server.base_url` of the Root (a base model that is not in an ADRF
comes from there) and of its direct parent or children, and, when an ADRF is
used, the origin the ADRF serves models from.

The preparation request names the base model by `mLModelAdrf` and
`modelUniqueId` when the model is in an ADRF (a published model, or a seed model
stored there), and by `mLFileAddr` otherwise. A Branch forwards the reference
unchanged.

Final validation and publication follow the last round, as in flat FL. A Branch
holds no data: it forwards the validation `PATCH` to its children, requires all of
them to succeed, and reports their WAPE sums with each child's result. The Root
applies the performance gate per Leaf, and the publication records the Leaves and
their sample counts, not the Branches.

## Hierarchical FL Contract

PyMTLF accepts the Release 18-shaped Model Training fields implemented in
`src/py_mtlf/wire/ml_model_training.py` and the following project-defined JSON
properties, whose models and rules live in `src/py_mtlf/wire/fl_topology.py`:

- `flTopology`: recursive topology instruction;
- `flTopologyReport`: recursive realized-topology report;
- `retainedResultReq`: request for a retained result; and
- `retainedResultStatus`: retained-result outcome.

The schema of every property is kept, but PyMTLF executes only what the
experiments use: the topology is fixed when the subscription is created, so a
PUT or PATCH that carries `flTopology` is rejected with 403, and a
`retainedResultReq` set to true is rejected with 403.

Each direct parent-child relationship has its own Model Training subscription
ID and notification correlation. A shared `mlCorreId` correlates the local
relationships that belong to one hierarchical FL procedure. The receiving
PyMTLF generates the subscription ID and returns a `Location` under the
containing Go NWDAF's external API root.

The example topology supports:

- ordered explicit candidates through `priority` (no additional discovery);
- minimum available and training-node requirements;
- fractional participant selection;
- completion and failure acceptance policy;
- FedProx with sample-weighted aggregation;
- per-node `reportAfter` cadence (a Branch reports after one round); and
- `replace_branch` or `reparent_leaves_to_root` behavior after a Branch
  failure.

## Workloads and Model Bundles

UE communication forecasting uses the existing bundle family containing model
configuration, weights, Python model definition, and scaler state. The model's
`inference.feature_order` chooses its inputs: any of `total_vol`, `ul_vol`,
`dl_vol`, `total_nb_pkts`, `ul_nb_pkts`, `dl_nb_pkts`, `ul_thr`, `dl_thr`,
`ul_pkt_thr` and `dl_pkt_thr`, each at most once. The rows follow that order, and
the scaler and `model.input_size` must match it.

Two keys of `client.training` choose the traffic samples:

| Key | Default | Meaning |
| --- | --- | --- |
| `validation_split` | `oldest` | `oldest` validates on the oldest `validation_ratio` of the samples. `oldest_and_newest` takes half of that ratio from each end, at least one sample each, and trains on what lies between. |
| `training_window_seconds` | unset | Train only on samples whose rows all lie in the last this many seconds of the training rows, which end before the newest validation part. Unset trains on all of them. |

With either split the rows of training and validation do not overlap. Too little
data for both fails the preparation.

MNIST and CIFAR-10 use a shared small-CNN architecture with dataset-specific
initial weights. Image clients read a deployment-mounted `.npz` file containing
`images` and `labels`; the runtime does not download or repartition the
dataset. Image-classification bundles do not contain a scaler.

Import an image seed before using it in a Root profile:

```bash
uv run python tools/import_seed_model.py \
  --config config/fl-client-image-classification.yaml \
  --source seed_models/image_classification/mnist \
  --model-id 1001 \
  --model-interoperability pymtlf-image-classification-mnist
```

The command writes an immutable bundle under `storage.artifact_root` and prints
its artifact key. Configure that key in the matching Root seed-model entry.

## Experiment Records

When `federated_learning.experiment_recording` is configured, each node writes:

```text
<record-directory>/<mlCorreId>/observations.jsonl
```

Records include Model Training operations, topology and repair decisions,
accepted-round participant sets, model evaluations, and final-artifact events.
Each file contains observations made by that node only. Optional local
validation records accuracy and loss without changing Model Training messages.

A successful Root procedure also copies the final accepted model to:

```text
<record-directory>/<mlCorreId>/final-model.tar.gz
```

## Development

PyMTLF requires Python 3.12 or later. The Linux x86-64 dependency profile uses
PyTorch 2.5.1 from the CUDA 12.1 wheel index.

```bash
uv sync --dev
uv run python run.py --config config/fl-server.yaml
uv run pytest -q
uv run ruff check .
```

The listeners default to `127.0.0.1:9092` (`server`) and `127.0.0.1:9094`
(`external_server`). FastAPI exposes `/openapi.json`, `/docs`, and `/redoc` on
each listener while the process is running.

See [`docs/api.md`](docs/api.md) for the complete current private HTTP surface,
route availability, Model Training resource semantics, and outbound Go NWDAF
dependencies.

### Lint And Structure Checks

```bash
uv run python scripts/lint.py
```

The command runs every check and exits non-zero if any fails:

| Check | Tool | Rule |
| --- | --- | --- |
| Statements, complexity, parameters, public methods | ruff `PLR0915`, `C901`, `PLR0913`, `PLR0904` | 50 statements, complexity 15, 8 parameters, 20 public methods |
| Private access in tests, broad catch, HTTP libraries | ruff `SLF001` (`tests/`), `BLE001` (`src/`), `TID251` | `httpx` only in `clients/` and `tests/`; `requests` banned |
| Layers | import-linter | `app` and `api` over `core` over `clients` over `wire`, `models`, `config`; `TYPE_CHECKING` imports count |
| Unused code | vulture | `src/` and `run.py`, confidence 60 |
| Function and file size | `scripts/check_structure.py` | functions 80 lines (tests included), files 800 lines, `tests/` files 1,500 lines |

Exceptions for violations that already existed live only in these files, never
as `# noqa`:

- ruff: `[tool.ruff.lint.per-file-ignores]` in `pyproject.toml`
- import-linter: `ignore_imports` of the contract in `pyproject.toml` (empty today)
- vulture: `vulture_allowlist.py`
- sizes: `structure-check.json` (the current size is the ceiling)

Each entry gives a reason and the step that removes it. Delete an entry when
its code is fixed; the size check and the vulture allowlist check fail on
entries that are no longer needed.
