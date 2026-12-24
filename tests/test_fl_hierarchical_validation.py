"""The Root's final validation with a Branch among its participants: the gate and the
publication are per Leaf. The Branch is a fake node of fl_server_world.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fl_server_world import CLIENT_A, CLIENT_B, LEAF, World

from py_mtlf.core.accuracy_policy import ScopeReference
from py_mtlf.core.fl.coordinator import TrainingRequest
from py_mtlf.core.fl.final_validation import FinalValidation
from py_mtlf.core.fl.participant import FLProcedureState, RoundPolicy, artifact_metadata

OTHER_LEAF = "eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee"
# CLIENT_A is a Branch over two Leaves; CLIENT_B is a direct Leaf.
BRANCH_TOPOLOGY = {
    "nfInstanceId": CLIENT_A,
    "children": [{"nfInstanceId": LEAF}, {"nfInstanceId": OTHER_LEAF}],
}
# Leaf to scope key; the first one triggered the training.
SCOPES = {LEAF: "scope-1", OTHER_LEAF: "scope-2", CLIENT_B: "scope-3"}


def conclude(tmp_path, errors=None, validated_children=None):
    """One round over the Branch and the direct Leaf, then the Root's final validation.

    Returns the conclusion and the candidate handed to publication, if any.
    """
    gate = {"enforce_performance_gate": True, "max_scope_wape_regression": 0.02}
    world = World(tmp_path, final_validation=gate)
    world.validation_errors.update(errors or {})
    world.validated_children.update(validated_children or {})
    publication = Mock()
    publication.publish.return_value = SimpleNamespace(model_id=2, version_key="v2")
    tail = FinalValidation(
        world.settings, world.server_workspace, Mock(), Mock(), publication, Mock()
    )
    request = TrainingRequest(
        request_id="request-a",
        model_family_id="family",
        trigger_source="degradation",
        required_cutover_scope_keys=tuple(SCOPES.values()),
        triggering_scope_key="scope-1",
        scopes=tuple(
            ScopeReference(
                scope_key=scope_key,
                consumer_id=nf_id,
                model_ids=(1,),
                ml_event="X_IMAGE_CLASSIFICATION",
                ml_event_filter={},
                target_ue=None,
            )
            for nf_id, scope_key in SCOPES.items()
        ),
    )
    try:
        procedure = world.start()
        world.prepared(procedure, {CLIENT_A: BRANCH_TOPOLOGY})
        outcome = procedure.run_round(
            round_indicator=0,
            round_input=artifact_metadata(world.round_input),
            selected=(CLIENT_A, CLIENT_B),
            policy=RoundPolicy.all_required(2),
        )
        conclusion = tail.conclude(
            request,
            procedure,
            SimpleNamespace(model_id=1, artifact=world.base_artifact),
            artifact_metadata(outcome.aggregate),
            lambda _state, _published: None,
        )
    finally:
        world.close()
    calls = publication.publish.call_args_list
    return conclusion, calls[0].args[0] if calls else None


def test_the_publication_records_each_leaf_in_place_of_its_branch(tmp_path):
    conclusion, candidate = conclude(tmp_path)

    assert conclusion.state is FLProcedureState.CUTOVER_PENDING
    assert [
        (item.participant_nf_instance_id, item.sample_count) for item in candidate.participants
    ] == [(CLIENT_B, 3), (LEAF, 2), (OTHER_LEAF, 2)]
    assert [item.participant_nf_instance_id for item in candidate.validation_summaries] == [
        CLIENT_B,
        LEAF,
        OTHER_LEAF,
    ]


def test_a_leaf_regressing_inside_an_improved_branch_is_rejected(tmp_path, caplog):
    # The Branch's sums improve from 1.1 to 0.3 per 20 units, but its second Leaf got worse.
    errors = {LEAF: (9.0, 1.0), OTHER_LEAF: (2.0, 4.0)}

    conclusion, candidate = conclude(tmp_path, errors)

    assert conclusion.state is FLProcedureState.VALIDATION_REJECTED
    assert candidate is None
    assert "reasons=('scope_regression_exceeded:scope-2',)" in caplog.text


@pytest.mark.parametrize(
    "children", [[LEAF], [LEAF, OTHER_LEAF, CLIENT_B]], ids=("one-missing", "one-extra")
)
def test_a_branch_result_over_another_set_of_children_is_refused(tmp_path, children):
    with pytest.raises(RuntimeError, match="subordinate set does not match admission"):
        conclude(tmp_path, validated_children={CLIENT_A: children})
