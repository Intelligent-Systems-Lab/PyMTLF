"""A top-level FLCoordinator over the fake FL world: planner, procedures and nodes are real.

Only the nodes, the local Go (NRF, ADRF) and the model catalog are replaced, at the HTTP boundary
or by a constructor argument. Shared by the hierarchical, single-layer and flat coordinator tests.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from fl_client_world import IMAGE_EVENT, MNIST_INTEROPERABILITY
from fl_server_world import SERVER_ID, World, wait_until
from nwdaf_context import context_client

from py_mtlf.clients.nrf import NrfClient
from py_mtlf.config import ExperimentRecordingSettings, OrchestrationSettings
from py_mtlf.core.experiment_recording import ExperimentRecorder
from py_mtlf.core.fl.coordinator import (
    CoordinatorParts,
    FLCoordinator,
    FLRequestSnapshot,
    TrainingRequest,
)
from py_mtlf.core.fl.discovery import NodeResolver
from py_mtlf.core.fl.participant import FLProcedureState
from py_mtlf.core.fl.topology import StaticTopology
from py_mtlf.core.fl.topology_planner import TopologyPlanner
from py_mtlf.core.seed_catalog import CatalogModel

API_FILE = OrchestrationSettings(trigger="api", topology="file")
DEGRADATION_NONE = OrchestrationSettings(trigger="degradation", topology="none")
FAMILY = "image-classification-default"
REQUEST_ID = "00000000-0000-4000-8000-000000000701"
FINISHED = {
    FLProcedureState.COMPLETE,
    FLProcedureState.FAILED,
    FLProcedureState.VALIDATION_REJECTED,
    FLProcedureState.CUTOVER_PENDING,
}


def branch_id(number: int) -> str:
    return f"10000000-0000-4000-8000-{number:012d}"


def leaf_id(number: int) -> str:
    return f"20000000-0000-4000-8000-{number:012d}"


@dataclass(frozen=True)
class Group:
    """A topology group: Branch candidates (id, priority) over Leaves (id, priority)."""

    branches: tuple[tuple[str, int], ...]
    leaves: tuple[tuple[str, int], ...]


def topology_yaml(
    groups: tuple[Group, ...],
    *,
    on_branch_failure: str | None,
    minimum_nodes: int,
    accept_failures: bool = False,
    completion_rate: float = 1.0,
) -> str:
    """A static topology file: every Branch group takes all its Leaves, the Root the given rule."""

    def policy(minimum: int, accept: bool, rate: float) -> str:
        return (
            "{allow_additional_candidates: false, additional_candidate_priority: 0, "
            f"selection_method: priority, min_available_nodes: {minimum}, fraction_train: 1.0, "
            f"min_train_nodes: {minimum}, accept_failures: {str(accept).lower()}, "
            f"min_completion_rate: {rate}}}"
        )

    lines = []
    if on_branch_failure is not None:
        lines.append(f"on_branch_failure: {on_branch_failure}")
    lines += [
        f"policy: {policy(minimum_nodes, accept_failures, completion_rate)}",
        "strategy: &strategy {method: fedProx, aggregation: sampleWeighted,"
        " method_parameters: {proximal_mu: 0.01}}",
        "branch_groups:",
    ]
    for group in groups:
        lines.append("  - strategy: *strategy")
        if group.branches:
            lines.append("    branches:")
            lines += [
                f"      - {{nf_instance_id: {nf_id}, priority: {priority}, "
                "report_after: {count: 1, unit: round}}"
                for nf_id, priority in group.branches
            ]
            lines.append(f"    policy: {policy(len(group.leaves), False, 1.0)}")
        lines.append("    leaves:")
        lines += [
            f"      - {{nf_instance_id: {nf_id}, priority: {priority}, "
            "report_after: {count: 1, unit: epoch}}"
            for nf_id, priority in group.leaves
        ]
    return "\n".join(lines) + "\n"


class Rig:
    """One coordinator, the world its participants live in, and the records it writes."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        nodes: tuple[str, ...],
        round_count: int = 2,
        topology: str | None = None,
        planner_for=None,
        closed_loop=None,
        final_validation: dict | None = None,
        orchestration: OrchestrationSettings = API_FILE,
    ) -> None:
        self.records_directory = tmp_path / "records"
        self.recorder = ExperimentRecorder(
            ExperimentRecordingSettings(directory=self.records_directory)
        )
        self.recorder.open(SERVER_ID)
        self.world = World(
            tmp_path,
            round_count=round_count,
            nodes=nodes,
            recorder=self.recorder,
            final_validation=final_validation,
        )
        for client in self.world.clients.values():
            client.auto_prepare = True
        # The requests the coordinator planned for, in order.
        self.requests: list[TrainingRequest] = []
        self.catalog = SimpleNamespace(
            current=lambda family: self.model if family == FAMILY else None,
            version_key_for_id=lambda model_id: model_id,
        )
        self.model = CatalogModel(
            family_key=FAMILY,
            version_key=1,
            generation=1,
            artifact=self.world.base_artifact,
            descriptor=SimpleNamespace(
                event=IMAGE_EVENT,
                event_filter={},
                model_interoperability=MNIST_INTEROPERABILITY,
            ),
        )
        resolver = NodeResolver(NrfClient(self.world.go, 30))
        context = context_client(nf_instance_id=SERVER_ID)
        if topology is not None:
            path = tmp_path / "topology.yaml"
            path.write_text(topology, encoding="utf-8")
            file = StaticTopology.load(path)

            def make_planner(request: TrainingRequest):
                del request
                return TopologyPlanner(
                    topology=file, resolver=resolver, nwdaf_context=context, recorder=self.recorder
                )
        else:
            make_planner = planner_for(resolver)

        def planner(request: TrainingRequest):
            self.requests.append(request)
            return make_planner(request)

        self.coordinator = FLCoordinator(
            orchestration=orchestration,
            server_settings=self.world.settings,
            parts=CoordinatorParts(
                nwdaf_context=context,
                catalog=self.catalog,
                workspace=self.world.server_workspace,
                procedures=self.world.table,
                transports=self.world.transports,
                planners=planner,
                recorder=self.recorder,
            ),
            closed_loop=closed_loop(self) if closed_loop is not None else None,
            terminal_status_ttl_seconds=60,
        )

    def submit(self, request_id: str = REQUEST_ID, family: str = FAMILY) -> FLRequestSnapshot:
        return self.coordinator.submit_manual(request_id=request_id, model_family_id=family)

    def wait(self, request_id: str = REQUEST_ID) -> FLRequestSnapshot:
        wait_until(lambda: self.coordinator.get(request_id).state in FINISHED)
        return self.coordinator.get(request_id)

    def run(self, request_id: str = REQUEST_ID) -> FLRequestSnapshot:
        self.submit(request_id)
        return self.wait(request_id)

    def records(self, plan_id: str, record_type: str | None = None) -> list[dict]:
        path = self.records_directory / plan_id / "observations.jsonl"
        if not path.exists():
            return []
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        return [item for item in records if record_type in (None, item["recordType"])]

    def record_types(self, plan_id: str) -> list[str]:
        return [item["recordType"] for item in self.records(plan_id)]

    def close(self) -> None:
        self.coordinator.close()
        self.world.close()
        self.recorder.close()
