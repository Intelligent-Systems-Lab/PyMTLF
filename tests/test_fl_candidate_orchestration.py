from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta

import pytest

from py_mtlf.core.fl_candidate_orchestration import (
    CandidatePool,
    CandidateRelationshipStatus,
    LocalContractDefaults,
    LocalExecutionRole,
    client_local_work,
    intermediate_local_work,
    resolve_effective_node_contract,
)
from py_mtlf.core.fl_hierarchy_discovery import (
    HierarchyNodeRole,
    ResolvedHierarchyNode,
)
from py_mtlf.wire.fl_topology import (
    FlPolicy,
    FlReportAfter,
    FlStrategy,
    FlTopologyNode,
    FlTopologyReport,
)
from py_mtlf.wire.private import SelectedTarget
from py_mtlf.wire.training_errors import RequirementsError

ROOT = "00000000-0000-4000-8000-000000000001"
CHILD_A = "00000000-0000-4000-8000-000000000010"
CHILD_B = "00000000-0000-4000-8000-000000000011"
CHILD_C = "00000000-0000-4000-8000-000000000012"
CHILD_D = "00000000-0000-4000-8000-000000000013"
CHILD_E = "00000000-0000-4000-8000-000000000014"
CHILD_F = "00000000-0000-4000-8000-000000000015"


def policy(**updates) -> FlPolicy:
    values = {
        "allowAdditionalCandidates": False,
        "additionalCandidatePriority": 0,
        "selectionMethod": "priority",
        "minAvailableNodes": 2,
        "fractionTrain": 0.5,
        "minTrainNodes": 1,
        "acceptFailures": True,
        "minCompletionRate": 0.5,
    }
    values.update(updates)
    return FlPolicy.model_validate(values)


def strategy() -> FlStrategy:
    return FlStrategy.model_validate(
        {
            "method": "fedProx",
            "aggregation": "sampleWeighted",
            "methodParameters": {"proximalMu": 0.0},
        }
    )


def node(*, children=None, node_policy=None, report_count=2) -> FlTopologyNode:
    return FlTopologyNode.model_validate(
        {
            "nfInstanceId": ROOT,
            "policy": (node_policy or policy()).model_dump(
                by_alias=True, exclude_none=True
            ),
            "strategy": strategy().model_dump(by_alias=True),
            "reportAfter": {"count": report_count, "unit": "round"},
            **({"children": children} if children is not None else {}),
        }
    )


def child(identity: str, priority: int, *, enabled: bool = True) -> dict:
    return {"nfInstanceId": identity, "enabled": enabled, "priority": priority}


def resolved(
    identity: str,
    role: HierarchyNodeRole = HierarchyNodeRole.LEAF,
) -> ResolvedHierarchyNode:
    return ResolvedHierarchyNode(
        nf_instance_id=identity,
        role=role,
        target=SelectedTarget(
            nfInstanceId=identity,
            nfServiceInstanceId=f"training-{identity}",
            serviceName="nnwdaf-mlmodeltraining",
            apiRoot=f"http://{identity}.example",
        ),
    )


def contract(value: FlTopologyNode):
    return resolve_effective_node_contract(
        value,
        role=LocalExecutionRole.INTERMEDIATE,
        defaults=LocalContractDefaults(),
    )


def activate(pool: CandidatePool, identities: tuple[str, ...]) -> None:
    intents = pool.next_establishment_intents(len(identities))
    assert {intent.nf_instance_id for intent in intents} == set(identities)
    for intent in intents:
        assert pool.complete_establishment(
            intent.nf_instance_id,
            resource_location=f"http://child.example/{intent.nf_instance_id}",
        )


def test_effective_contract_applies_protocol_and_local_defaults():
    value = FlTopologyNode.model_validate(
        {
            "nfInstanceId": ROOT,
            "policy": {"minAvailableNodes": 2},
            "strategy": strategy().model_dump(by_alias=True),
        }
    )
    effective = resolve_effective_node_contract(
        value,
        role=LocalExecutionRole.INTERMEDIATE,
        defaults=LocalContractDefaults(
            policy=policy(),
            report_after=FlReportAfter(count=3, unit="round"),
        ),
    )

    assert effective.policy.minimum_available_nodes == 2
    assert effective.policy.minimum_train_nodes == 1
    assert effective.report_after.count == 3
    assert effective.strategy.proximal_mu == 0
    assert intermediate_local_work(effective).lower_round_count == 3


def test_effective_contract_rejects_additional_candidate_discovery():
    with pytest.raises(RequirementsError) as error:
        contract(node(node_policy=policy(allowAdditionalCandidates=True)))

    assert error.value.violations[0].parameter == "policy.allowAdditionalCandidates"


def test_effective_contract_detaches_explicit_children_from_mutable_wire_value():
    value = node(children=[child(CHILD_A, 3)])
    effective = contract(value)

    value.children[0].priority = 9

    assert effective.explicit_children[0].priority == 3


def test_leaf_effective_contract_maps_report_after_and_strategy_to_local_work():
    value = FlTopologyNode.model_validate(
        {
            "nfInstanceId": ROOT,
            "policy": policy().model_dump(by_alias=True),
            "strategy": strategy().model_dump(by_alias=True),
            "reportAfter": {"count": 4, "unit": "epoch"},
        }
    )
    effective = resolve_effective_node_contract(
        value,
        role=LocalExecutionRole.LEAF,
        defaults=LocalContractDefaults(),
    )

    work = client_local_work(effective)
    assert work.epochs == 4
    assert work.proximal_mu == 0


@pytest.mark.parametrize(
    ("role", "unit"),
    [
        (LocalExecutionRole.LEAF, "round"),
        (LocalExecutionRole.INTERMEDIATE, "epoch"),
    ],
)
def test_effective_contract_rejects_report_after_unit_for_wrong_local_role(role, unit):
    value = FlTopologyNode.model_validate(
        {
            "nfInstanceId": ROOT,
            "policy": policy().model_dump(by_alias=True),
            "strategy": strategy().model_dump(by_alias=True),
            "reportAfter": {"count": 1, "unit": unit},
        }
    )

    with pytest.raises(RequirementsError) as error:
        resolve_effective_node_contract(
            value,
            role=role,
            defaults=LocalContractDefaults(),
        )

    assert error.value.violations[0].parameter == "reportAfter.unit"


def test_effective_contract_rejects_unknown_executor_and_missing_required_default():
    value = FlTopologyNode.model_validate(
        {
            "nfInstanceId": ROOT,
            "policy": {
                "selectionMethod": "custom",
                "minAvailableNodes": 1,
                "fractionTrain": 1,
                "minTrainNodes": 1,
                "acceptFailures": False,
            },
        }
    )

    with pytest.raises(RequirementsError) as error:
        resolve_effective_node_contract(
            value,
            role=LocalExecutionRole.INTERMEDIATE,
            defaults=LocalContractDefaults(),
        )

    paths = {item.parameter for item in error.value.violations}
    assert paths == {"policy.selectionMethod", "strategy", "reportAfter"}


def test_priority_establishment_is_bounded_and_completes_once():
    times = iter(
        datetime(2026, 9, 4, tzinfo=UTC) + timedelta(seconds=index)
        for index in range(20)
    )
    pool = CandidatePool(
        contract(node(children=[child(CHILD_A, 1), child(CHILD_B, 7)])),
        random_source=random.Random(7),
        clock=lambda: next(times),
    )

    first = pool.next_establishment_intents(1)
    assert first[0].nf_instance_id == CHILD_B
    assert pool.complete_establishment(
        CHILD_B,
        resource_location="http://child-b.example/subscriptions/1",
    )
    assert pool.complete_establishment(CHILD_B) is False
    record = {item.nf_instance_id: item for item in pool.records()}[CHILD_B]
    assert record.status is CandidateRelationshipStatus.ACTIVE
    assert record.status_cause is None


def test_priority_ties_use_canonical_candidate_identity():
    pool = CandidatePool(
        contract(node(children=[child(CHILD_B, 5), child(CHILD_A, 5)])),
        random_source=random.Random(7),
    )

    intents = pool.next_establishment_intents(2)

    assert tuple(item.nf_instance_id for item in intents) == (CHILD_A, CHILD_B)


def test_only_active_candidates_are_round_participants():
    pool = CandidatePool(
        contract(
            node(
                node_policy=policy(
                    minAvailableNodes=1,
                    minTrainNodes=1,
                    fractionTrain=1,
                ),
                children=[child(CHILD_A, 2), child(CHILD_B, 1)],
            )
        )
    )
    assert pool.ready() is False

    establishment = pool.next_establishment_intents(1)[0]
    assert pool.complete_establishment(establishment.nf_instance_id)

    selection = pool.select_round()
    assert selection.participant_nf_instance_ids == (establishment.nf_instance_id,)
    assert any(
        item.status is CandidateRelationshipStatus.UNCONFIRMED
        for item in pool.records()
    )


def test_explicit_subtree_requires_dual_role_candidate_resolution():
    subtree = child(CHILD_A, 4)
    subtree["children"] = [child(CHILD_B, 2)]
    pool = CandidatePool(contract(node(children=[subtree])))
    intent = pool.next_establishment_intents(1)[0]

    assert intent.role is HierarchyNodeRole.BRANCH
    with pytest.raises(ValueError, match="role"):
        pool.set_resolved(resolved(CHILD_A))
    pool.set_resolved(resolved(CHILD_A, HierarchyNodeRole.BRANCH))


def test_readiness_and_selection_formula():
    effective = contract(
        node(
            node_policy=policy(
                minAvailableNodes=3,
                minTrainNodes=2,
                fractionTrain=0.5,
                minCompletionRate=0.5,
            ),
            children=[
                child(CHILD_A, 4),
                child(CHILD_B, 3),
                child(CHILD_C, 2),
                child(CHILD_D, 1),
            ],
        )
    )
    pool = CandidatePool(effective, random_source=random.Random(1))
    intents = pool.next_establishment_intents(4)
    for intent in intents[:2]:
        pool.complete_establishment(intent.nf_instance_id)
    assert pool.ready() is False
    with pytest.raises(RuntimeError, match="not ready"):
        pool.select_round()
    pool.complete_establishment(intents[2].nf_instance_id)
    pool.complete_establishment(intents[3].nf_instance_id)

    selection = pool.select_round()
    assert selection.participant_nf_instance_ids == (CHILD_A, CHILD_B)


@pytest.mark.parametrize(
    ("fraction_train", "minimum_train", "expected_count"),
    [
        (0.25, 1, 1),
        (0.25, 2, 2),
        (1.0, 1, 4),
    ],
)
def test_round_selection_count_uses_fraction_floor_minimum_and_active_cap(
    fraction_train,
    minimum_train,
    expected_count,
):
    pool = CandidatePool(
        contract(
            node(
                node_policy=policy(
                    minAvailableNodes=minimum_train,
                    minTrainNodes=minimum_train,
                    fractionTrain=fraction_train,
                ),
                children=[
                    child(CHILD_A, 4),
                    child(CHILD_B, 3),
                    child(CHILD_C, 2),
                    child(CHILD_D, 1),
                ],
            )
        ),
        random_source=random.Random(1),
    )
    activate(pool, (CHILD_A, CHILD_B, CHILD_C, CHILD_D))

    assert len(pool.select_round().participant_nf_instance_ids) == expected_count


def test_seeded_random_selection_is_reproducible():
    effective = contract(
        node(
            node_policy=policy(
                selectionMethod="random",
                minAvailableNodes=4,
                minTrainNodes=2,
                fractionTrain=0.5,
            ),
            children=[
                child(CHILD_A, 4),
                child(CHILD_B, 3),
                child(CHILD_C, 2),
                child(CHILD_D, 1),
            ],
        )
    )
    pools = [CandidatePool(effective, random_source=random.Random(17)) for _ in range(2)]
    for pool in pools:
        activate(pool, (CHILD_A, CHILD_B, CHILD_C, CHILD_D))

    assert pools[0].select_round().participant_nf_instance_ids == (
        pools[1].select_round().participant_nf_instance_ids
    )


def test_snapshot_is_stable_and_preserves_unknown_descendant_values():
    pool = CandidatePool(contract(node(children=[child(CHILD_B, 2), child(CHILD_A, 3)])))
    intent = pool.next_establishment_intents(1)[0]
    pool.complete_establishment(intent.nf_instance_id)
    pool.attach_child_report(
        CHILD_A,
        FlTopologyReport.model_validate(
            {
                "nfInstanceId": CHILD_A,
                "children": [
                    {
                        "nfInstanceId": CHILD_D,
                        "status": "VENDOR_DRAINING",
                        "statusTimestamp": "2026-09-04T09:00:00Z",
                        "statusCause": "VENDOR_MAINTENANCE",
                    }
                ],
            }
        ),
    )

    first = pool.snapshot().model_dump(by_alias=True, exclude_none=True, mode="json")
    second = pool.snapshot().model_dump(by_alias=True, exclude_none=True, mode="json")

    assert first == second
    assert [item["nfInstanceId"] for item in first["children"]] == [CHILD_A, CHILD_B]
    assert first["children"][0]["children"][0]["status"] == "VENDOR_DRAINING"
    assert first["children"][0]["children"][0]["statusCause"] == (
        "VENDOR_MAINTENANCE"
    )
