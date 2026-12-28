"""A single-layer topology behaves as the flat profile (unification design 1.4 and 6).

The same two Leaves are driven once by the monitor-scope planner and once by a topology with no
Branch. The training operations they receive, in order, and the result of every round are the
same; the single-layer edges differ only in the extension fields (suppFeats and flTopology).
"""

from dataclasses import replace

import pytest
from fl_client_world import IMAGE_EVENT
from fl_coordinator_rig import (
    DEGRADATION_NONE,
    FAMILY,
    Group,
    Rig,
    leaf_id,
    topology_yaml,
)
from fl_server_world import first_weight
from test_fl_flat_coordinator import scopes

from py_mtlf.core.artifacts import ArtifactMetadata
from py_mtlf.core.fl.monitor_planner import MonitorScopePlanner
from py_mtlf.core.fl.participant import FLProcedureState
from py_mtlf.core.model_records import AdrfReference
from py_mtlf.core.trainer import TrustedBundleLoader
from py_mtlf.wire.internal_api import ML_MODEL_TRAINING_SUBSCRIPTIONS_PATH

LEAVES = (leaf_id(1), leaf_id(2))
ROUNDS = 2
EXTENSION = {"flTopology"}


def run_flat(tmp_path) -> Rig:
    rig = Rig(
        tmp_path / "flat",
        nodes=LEAVES,
        round_count=ROUNDS,
        orchestration=DEGRADATION_NONE,
        planner_for=lambda resolver: lambda request: MonitorScopePlanner(resolver, scopes(*LEAVES)),
    )
    rig.run()
    return rig


def run_single_layer(tmp_path) -> Rig:
    topology = topology_yaml(
        (Group((), tuple((nf_id, 10) for nf_id in LEAVES)),),
        on_branch_failure=None,
        minimum_nodes=len(LEAVES),
    )
    rig = Rig(tmp_path / "single", nodes=LEAVES, round_count=ROUNDS, topology=topology)
    rig.run()
    return rig


def test_both_planners_hand_out_a_base_model_that_is_in_adrf_by_its_reference(tmp_path):
    reference = AdrfReference(
        adrfInstanceId="00000000-0000-4000-8000-000000000010",
        storeTransId="store-base",
        resourceLocation="http://adrf.example/models/store-base",
    )
    expected = {
        "event": IMAGE_EVENT,
        "modelUniqueId": 1,
        "mLModelAdrf": {"adrfId": reference.adrf_instance_id, "storTransId": "store-base"},
    }
    flat = Rig(
        tmp_path / "flat",
        nodes=LEAVES,
        round_count=ROUNDS,
        orchestration=DEGRADATION_NONE,
        planner_for=lambda resolver: lambda request: MonitorScopePlanner(resolver, scopes(*LEAVES)),
    )
    topology = topology_yaml(
        (Group((), tuple((nf_id, 10) for nf_id in LEAVES)),),
        on_branch_failure=None,
        minimum_nodes=len(LEAVES),
    )
    single = Rig(tmp_path / "single", nodes=LEAVES, round_count=ROUNDS, topology=topology)

    for rig in (flat, single):
        rig.model = replace(rig.model, adrf_reference=reference)
        rig.run()
        for nf_id in LEAVES:
            (create,) = rig.world.clients[nf_id].creates
            assert create["mLModelInfos"] == [expected]
        rig.close()


def operations(rig: Rig) -> list[tuple[str, str, int | None]]:
    """What the nodes were asked, in order: method, node and, for a PATCH, its round."""
    return [
        (request.method, rig.world.client_of(request), body.get("roundInd"))
        for request, body in zip(rig.world.requests, rig.world.bodies, strict=True)
        if request.url.path.startswith(ML_MODEL_TRAINING_SUBSCRIPTIONS_PATH)
    ]


def rounds(rig: Rig) -> list[tuple]:
    plan_id = rig.coordinator.get(rig.requests[0].request_id).plan_id
    return [
        (
            item["roundInd"],
            item["accepted"],
            item["selectedNfInstanceIds"],
            item["successfulNfInstanceIds"],
            item["failedNfInstanceIds"],
        )
        for item in rig.records(plan_id, "ROUND_AGGREGATION")
    ]


def final_weight(rig: Rig) -> float:
    status = rig.coordinator.get(rig.requests[0].request_id)
    path = rig.records_directory / status.plan_id / "final-model.tar.gz"
    bundle = TrustedBundleLoader().load(
        ArtifactMetadata(
            key=status.candidate_digest, size_bytes=path.stat().st_size, path=path, url=str(path)
        )
    )
    return first_weight(bundle)


def model_reference(patch: dict) -> dict:
    """The model a PATCH hands out, without the id ADRF gives each stored round model."""
    (model,) = patch["mLModelInfos"]
    return {key: value for key, value in model.items() if key != "modelUniqueId"}


@pytest.fixture
def both(tmp_path):
    flat, single = run_flat(tmp_path), run_single_layer(tmp_path)
    yield flat, single
    flat.close()
    single.close()


def test_the_leaves_receive_the_same_operations_in_the_same_order(both):
    flat, single = both

    assert operations(single) == operations(flat)
    assert operations(flat) == [
        *[("POST", nf_id, None) for nf_id in LEAVES],
        *[("PATCH", nf_id, round_) for round_ in range(ROUNDS) for nf_id in LEAVES],
        *[("DELETE", nf_id, None) for nf_id in LEAVES],
    ]


def test_every_round_is_accepted_and_aggregated_the_same(both):
    flat, single = both

    assert rounds(single) == rounds(flat)
    assert [item[1] for item in rounds(flat)] == [True] * ROUNDS
    assert final_weight(single) == pytest.approx(final_weight(flat))
    for rig in both:
        assert rig.coordinator.get(rig.requests[0].request_id).state is FLProcedureState.COMPLETE
        assert rig.requests[0].model_family_id == FAMILY


def test_the_single_layer_edges_differ_only_in_the_extension_fields(both):
    flat, single = both

    for nf_id in LEAVES:
        (flat_create,) = flat.world.clients[nf_id].creates
        (single_create,) = single.world.clients[nf_id].creates
        assert set(single_create) - set(flat_create) == EXTENSION
        assert set(flat_create) - set(single_create) == set()
        assert (flat_create["suppFeats"], single_create["suppFeats"]) == ("0", "4")
        for field in ("mLPreFlag", "mLModelInfos", "eventReq", "mLTrainRepInfo"):
            assert single_create[field] == flat_create[field]
        assert [model_reference(patch) for patch in single.world.patches(nf_id)] == [
            model_reference(patch) for patch in flat.world.patches(nf_id)
        ]
