from pathlib import Path

import pytest
from pydantic import ValidationError

from py_mtlf.core.fl.topology import (
    StaticTopology,
    StaticTopologyBranch,
    TopologyConfigurationError,
)

ROOT_ID = "00000000-0000-4000-8000-000000000001"
BRANCH_A_ID = "00000000-0000-4000-8000-000000000010"
BRANCH_B_ID = "00000000-0000-4000-8000-000000000020"
BRANCH_C_ID = "00000000-0000-4000-8000-000000000030"
LEAF_A_ID = "00000000-0000-4000-8000-000000000101"
LEAF_B_ID = "00000000-0000-4000-8000-000000000102"
LEAF_C_ID = "00000000-0000-4000-8000-000000000201"


def write_topology(path: Path, body: str) -> None:
    path.write_text(body.strip() + "\n", encoding="utf-8")


CANONICAL_TOPOLOGY = f"""
on_branch_failure: replace_branch
policy:
  allow_additional_candidates: false
  additional_candidate_priority: 0
  selection_method: priority
  min_available_nodes: 1
  fraction_train: 1.0
  min_train_nodes: 1
  accept_failures: true
  min_completion_rate: 0.5
strategy:
  method: fedProx
  aggregation: sampleWeighted
  method_parameters:
    proximal_mu: 0.01
branch_groups:
  - branches:
      - nf_instance_id: {BRANCH_C_ID}
        enabled: false
        priority: 50
      - nf_instance_id: {BRANCH_B_ID}
        priority: 100
        report_after: {{count: 1, unit: round}}
    policy:
      allow_additional_candidates: false
      additional_candidate_priority: 0
      selection_method: priority
      min_available_nodes: 1
      fraction_train: 1.0
      min_train_nodes: 1
      accept_failures: false
      min_completion_rate: 1.0
    strategy:
      method: fedProx
      aggregation: sampleWeighted
      method_parameters: {{proximal_mu: 0.02}}
    leaves:
      - nf_instance_id: {LEAF_C_ID}
        priority: 5
        report_after: {{count: 3, unit: epoch}}
  - branches:
      - nf_instance_id: {BRANCH_A_ID}
        priority: 100
        report_after: {{count: 1, unit: round}}
    policy:
      allow_additional_candidates: false
      additional_candidate_priority: 0
      selection_method: priority
      min_available_nodes: 2
      fraction_train: 1.0
      min_train_nodes: 2
      accept_failures: false
      min_completion_rate: 1.0
    strategy:
      method: fedProx
      aggregation: sampleWeighted
      method_parameters: {{proximal_mu: 0.03}}
    leaves:
      - nf_instance_id: {LEAF_B_ID}
        priority: 10
        report_after: {{count: 4, unit: epoch}}
      - nf_instance_id: {LEAF_A_ID}
        priority: 20
        report_after: {{count: 5, unit: epoch}}
"""


def test_static_topology_canonicalizes_and_freezes_snapshot(tmp_path):
    path = tmp_path / "topology.yaml"
    write_topology(path, CANONICAL_TOPOLOGY)
    planner = StaticTopology.load(path)

    assignment = planner.build(root_nf_instance_id=ROOT_ID)

    assert assignment.root_nf_instance_id == ROOT_ID
    assert assignment.policy.minimum_available_nodes == 1
    assert assignment.strategy.method_parameters.proximal_mu == 0.01
    assert tuple(
        candidate.nf_instance_id
        for group in assignment.branch_groups
        for candidate in group.branches
    ) == (
        BRANCH_A_ID,
        BRANCH_B_ID,
        BRANCH_C_ID,
    )
    assert tuple(
        leaf.nf_instance_id for leaf in assignment.branch_groups[0].leaves
    ) == (LEAF_A_ID, LEAF_B_ID)
    assert assignment.branch_groups[0].leaves[0].report_after.count == 5
    assert assignment.branch_groups[1].branches[1].enabled is False
    assert assignment.branch_groups[1].strategy.method_parameters.proximal_mu == 0.02
    assert assignment.on_branch_failure == "replace_branch"

    valid_body = path.read_text(encoding="utf-8")
    for replacement in ("", "on_branch_failure: ignore_failure"):
        write_topology(
            path,
            valid_body.replace("on_branch_failure: replace_branch", replacement),
        )
        with pytest.raises(ValidationError):
            StaticTopology.load(path)
    write_topology(path, valid_body + "\nadmission: {mode: complete_required}")
    with pytest.raises(ValidationError):
        StaticTopology.load(path)

    write_topology(path, "unexpected: true")
    assert planner.build(root_nf_instance_id=ROOT_ID) == assignment


@pytest.mark.parametrize(
    "body",
    [
        "version: 1",
        "admission: {mode: partial_allowed}",
        "admission: {mode: complete_required}\nbranch_groups: []",
        f"""
on_branch_failure: replace_branch
policy: &policy
  {{allow_additional_candidates: false, additional_candidate_priority: 0,
   selection_method: priority, min_available_nodes: 1, fraction_train: 1.0,
   min_train_nodes: 1, accept_failures: false, min_completion_rate: 1.0}}
strategy: &strategy
  {{method: fedProx, aggregation: sampleWeighted,
   method_parameters: {{proximal_mu: 0.01}}}}
branch_groups:
  - branches:
      - {{nf_instance_id: {BRANCH_A_ID}, report_after: {{count: 1, unit: epoch}}}}
    policy: *policy
    strategy: *strategy
    leaves:
      - {{nf_instance_id: {LEAF_A_ID}, report_after: {{count: 1, unit: epoch}}}}
""",
        f"""
on_branch_failure: replace_branch
policy: &policy
  {{allow_additional_candidates: false, additional_candidate_priority: 0,
   selection_method: priority, min_available_nodes: 1, fraction_train: 1.0,
   min_train_nodes: 1, accept_failures: false, min_completion_rate: 1.0}}
strategy: &strategy
  {{method: fedProx, aggregation: sampleWeighted,
   method_parameters: {{proximal_mu: 0.01}}}}
branch_groups:
  - branches:
      - {{nf_instance_id: {BRANCH_A_ID}, priority: 100, report_after: {{count: 1, unit: round}}}}
    policy: *policy
    strategy: *strategy
    leaves:
      - {{nf_instance_id: {LEAF_A_ID}, report_after: {{count: 1, unit: round}}}}
""",
        f"""
on_branch_failure: replace_branch
policy: &policy
  {{allow_additional_candidates: false, additional_candidate_priority: 0,
   selection_method: priority, min_available_nodes: 1, fraction_train: 1.0,
   min_train_nodes: 1, accept_failures: false, min_completion_rate: 1.0}}
strategy: &strategy
  {{method: fedProx, aggregation: sampleWeighted,
   method_parameters: {{proximal_mu: 0.01}}}}
branch_groups:
  - branches:
      - {{nf_instance_id: {BRANCH_A_ID}, enabled: true}}
    policy: *policy
    strategy: *strategy
    leaves:
      - {{nf_instance_id: {LEAF_A_ID}, report_after: {{count: 1, unit: epoch}}}}
""",
    ],
)
def test_static_topology_rejects_invalid_contract(tmp_path, body):
    path = tmp_path / "topology.yaml"
    write_topology(path, body)

    with pytest.raises((ValidationError, TopologyConfigurationError)):
        StaticTopology.load(path)


@pytest.mark.parametrize("missing_priority_role", ["branch", "leaf"])
def test_priority_selection_requires_explicit_enabled_candidate_priority(
    tmp_path,
    missing_priority_role,
):
    branch_priority = "" if missing_priority_role == "branch" else "priority: 100, "
    leaf_priority = "" if missing_priority_role == "leaf" else "priority: 100, "
    path = tmp_path / "topology.yaml"
    write_topology(
        path,
        f"""
on_branch_failure: replace_branch
policy: &policy
  {{allow_additional_candidates: false, additional_candidate_priority: 0,
   selection_method: priority, min_available_nodes: 1, fraction_train: 1.0,
   min_train_nodes: 1, accept_failures: false, min_completion_rate: 1.0}}
strategy: &strategy
  {{method: fedProx, aggregation: sampleWeighted,
   method_parameters: {{proximal_mu: 0.01}}}}
branch_groups:
  - branches:
      - {{nf_instance_id: {BRANCH_A_ID}, {branch_priority}report_after: {{count: 1, unit: round}}}}
    policy: *policy
    strategy: *strategy
    leaves:
      - {{nf_instance_id: {LEAF_A_ID}, {leaf_priority}report_after: {{count: 1, unit: epoch}}}}
""",
    )

    with pytest.raises(ValidationError, match="priority"):
        StaticTopology.load(path)


def test_random_selection_allows_omitted_candidate_priority(tmp_path):
    path = tmp_path / "topology.yaml"
    write_topology(
        path,
        f"""
on_branch_failure: replace_branch
policy: &policy
  {{allow_additional_candidates: false, additional_candidate_priority: 0,
   selection_method: random, min_available_nodes: 1, fraction_train: 1.0,
   min_train_nodes: 1, accept_failures: false, min_completion_rate: 1.0}}
strategy: &strategy
  {{method: fedProx, aggregation: sampleWeighted,
   method_parameters: {{proximal_mu: 0.01}}}}
branch_groups:
  - branches:
      - {{nf_instance_id: {BRANCH_A_ID}, report_after: {{count: 1, unit: round}}}}
    policy: *policy
    strategy: *strategy
    leaves:
      - {{nf_instance_id: {LEAF_A_ID}, report_after: {{count: 1, unit: epoch}}}}
""",
    )

    assignment = StaticTopology.load(path).build(root_nf_instance_id=ROOT_ID)

    assert assignment.branch_groups[0].branches[0].priority == 0
    assert assignment.branch_groups[0].leaves[0].priority == 0


def test_static_topology_rejects_containing_root_collision(tmp_path):
    path = tmp_path / "topology.yaml"
    write_topology(
        path,
        f"""
on_branch_failure: replace_branch
policy: &policy
  {{allow_additional_candidates: false, additional_candidate_priority: 0,
   selection_method: priority, min_available_nodes: 1, fraction_train: 1.0,
   min_train_nodes: 1, accept_failures: false, min_completion_rate: 1.0}}
strategy: &strategy
  {{method: fedProx, aggregation: sampleWeighted,
   method_parameters: {{proximal_mu: 0.01}}}}
branch_groups:
  - branches:
      - {{nf_instance_id: {BRANCH_A_ID}, priority: 100, report_after: {{count: 1, unit: round}}}}
    policy: *policy
    strategy: *strategy
    leaves:
      - {{nf_instance_id: {ROOT_ID}, priority: 100, report_after: {{count: 1, unit: epoch}}}}
""",
    )
    planner = StaticTopology.load(path)

    with pytest.raises(TopologyConfigurationError, match="containing Root"):
        planner.build(root_nf_instance_id=ROOT_ID)


def test_static_topology_reports_missing_and_non_mapping_files(tmp_path):
    with pytest.raises(TopologyConfigurationError, match="read static topology"):
        StaticTopology.load(tmp_path / "missing.yaml")

    path = tmp_path / "topology.yaml"
    write_topology(path, "- version: 1")
    with pytest.raises(TopologyConfigurationError, match="YAML mapping"):
        StaticTopology.load(path)


def test_branch_reporting_after_several_rounds_is_rejected():
    with pytest.raises(ValidationError):
        StaticTopologyBranch.model_validate(
            {"nf_instance_id": BRANCH_A_ID, "report_after": {"count": 2, "unit": "round"}}
        )


SINGLE_LAYER_TOPOLOGY = f"""
policy: &policy
  {{allow_additional_candidates: false, additional_candidate_priority: 0,
   selection_method: priority, min_available_nodes: 2, fraction_train: 1.0,
   min_train_nodes: 2, accept_failures: false, min_completion_rate: 1.0}}
strategy: &strategy
  {{method: fedProx, aggregation: sampleWeighted,
   method_parameters: {{proximal_mu: 0.01}}}}
branch_groups:
  - strategy: *strategy
    leaves:
      - {{nf_instance_id: {LEAF_B_ID}, priority: 10, report_after: {{count: 2, unit: epoch}}}}
      - {{nf_instance_id: {LEAF_A_ID}, priority: 20, report_after: {{count: 2, unit: epoch}}}}
"""


def test_single_layer_topology_has_no_branch_policy_or_failure_handling(tmp_path):
    path = tmp_path / "topology.yaml"
    write_topology(path, SINGLE_LAYER_TOPOLOGY)

    assignment = StaticTopology.load(path).build(root_nf_instance_id=ROOT_ID)

    (group,) = assignment.branch_groups
    assert group.branches == ()
    assert group.policy is None
    assert assignment.on_branch_failure is None
    assert [leaf.nf_instance_id for leaf in group.leaves] == [LEAF_A_ID, LEAF_B_ID]


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        pytest.param(
            lambda body: "on_branch_failure: replace_branch\n" + body,
            "on_branch_failure",
            id="failure handling without a Branch",
        ),
        pytest.param(
            lambda body: body.replace(
                "  - strategy: *strategy\n",
                "  - policy: *policy\n    strategy: *strategy\n",
            ),
            "takes no policy",
            id="group policy without a Branch",
        ),
        pytest.param(
            lambda body: body.replace("min_available_nodes: 2", "min_available_nodes: 3"),
            "exceeds the configured direct children",
            id="Root policy above the direct Leaf count",
        ),
        pytest.param(
            lambda body: body.replace("priority: 10, ", ""),
            "priority",
            id="direct Leaf without the priority the Root's selection needs",
        ),
    ],
)
def test_single_layer_topology_rejects_what_nothing_reads(tmp_path, edit, message):
    path = tmp_path / "topology.yaml"
    write_topology(path, edit(SINGLE_LAYER_TOPOLOGY))

    with pytest.raises(ValidationError, match=message):
        StaticTopology.load(path)


def test_branches_without_failure_handling_are_rejected(tmp_path):
    path = tmp_path / "topology.yaml"
    write_topology(path, CANONICAL_TOPOLOGY.replace("on_branch_failure: replace_branch\n", ""))

    with pytest.raises(ValidationError, match="on_branch_failure"):
        StaticTopology.load(path)
