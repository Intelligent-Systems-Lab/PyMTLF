from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from py_mtlf.config import FittingSettings
from py_mtlf.core.dataset import DatasetRecord, DatasetSnapshot
from py_mtlf.core.training_data import (
    FEATURE_ORDER,
    TrainingDataError,
    TrainingDatasetBuilder,
    dataset_evidence,
)
from py_mtlf.wire.adrf import TimeWindow


def usage_measurement(scale: int, throughput: int, *, volume: int | None = None) -> dict:
    """One userDataUsageMeasurements entry: volumes are 1..6 times scale, or all equal volume."""
    names = ("totalVolume", "ulVolume", "dlVolume", "totalNbOfPackets", "ulNbOfPackets")
    values = [(index + 1) * scale for index in range(6)]
    if volume is not None:
        values = [volume] * 6
    return {
        "volumeMeasurement": dict(zip((*names, "dlNbOfPackets"), values, strict=True)),
        "throughputMeasurement": {
            "ulThroughput": f"{throughput} Mbps",
            "dlThroughput": f"{throughput + 1} Mbps",
            "ulPacketThroughput": f"{throughput + 2} kpps",
            "dlPacketThroughput": f"{throughput + 3} kpps",
        },
    }


def notification_items(count: int, *, ramp: bool = False) -> list[dict]:
    """One UPF notification item per second; with ramp, the first measurement's volumes
    equal the item's index, so total_vol, ul_vol and dl_vol of observation i are i + 2, i + 4
    and i + 6."""
    start = datetime(2026, 7, 25, tzinfo=UTC)
    return [
        {
            "eventType": "USER_DATA_USAGE_MEASURES",
            "ueIpv4Addr": "10.0.0.1",
            "timeStamp": (start + timedelta(seconds=index)).isoformat(),
            "userDataUsageMeasurements": [
                usage_measurement(1, 1, volume=index if ramp else None),
                usage_measurement(2, 3),
            ],
        }
        for index in range(count)
    ]


def upf_record(identity: str, scope_key: str, items: list[dict]) -> DatasetRecord:
    return DatasetRecord(
        identity=identity,
        scope_keys=(scope_key,),
        source="adrf",
        measurement_time=None,
        record={
            "dataSub": [{"smfDataSub": {"supi": f"imsi-{scope_key}"}}],
            "dataNotif": {
                "upfEventNotifs": [
                    {"correlationId": f"corr-{scope_key}", "notificationItems": items}
                ]
            },
        },
    )


def snapshot(
    *, observations: int = 400, second_scope_observations: int = 400, ramp: bool = False
) -> DatasetSnapshot:
    start = datetime(2026, 7, 25, tzinfo=UTC)
    items = notification_items(observations, ramp=ramp)
    return DatasetSnapshot(
        job_id="dataset-a",
        family_key="ue-communication-default",
        triggering_scope_key="scope-a",
        required_scope_keys=("scope-a", "scope-b"),
        time_window=TimeWindow(
            startTime=start,
            stopTime=start + timedelta(seconds=500),
        ),
        source="adrf",
        records=(
            upf_record("record-a", "scope-a", items),
            upf_record("record-b", "scope-b", items[:second_scope_observations]),
        ),
    )


def manifest() -> dict[str, object]:
    return {
        "model": {"input_size": 10, "output_size": 2},
        "inference": {
            "seq_length": 30,
            "out_seq_len": 1,
            "feature_order": list(FEATURE_ORDER),
            "output_fields": ["ul_vol", "dl_vol"],
            "preprocessing": "log1p_standard_scaler",
        },
    }


def test_builder_preserves_feature_aggregation_and_purged_chronological_split():
    dataset = TrainingDatasetBuilder(FittingSettings()).build(snapshot(), manifest())

    scope = dataset.scopes[0]
    assert scope.observation_count == 400
    assert scope.validation_sample_count == 34
    assert scope.training_sample_count == 306
    assert scope.training_inputs is not None
    assert scope.training_inputs[0, 0].tolist() == [
        3,
        6,
        9,
        12,
        15,
        18,
        2_000_000,
        3_000_000,
        4_000,
        5_000,
    ]
    assert scope.training_eligible
    assert scope.evaluation_eligible


def test_non_triggering_scope_can_train_without_reference_validation():
    dataset = TrainingDatasetBuilder(FittingSettings()).build(
        snapshot(second_scope_observations=60),
        manifest(),
    )

    secondary = dataset.scopes[1]
    assert secondary.training_eligible
    assert not secondary.evaluation_eligible
    assert secondary.exclusion_reason == "insufficient_reference_validation_data"
    assert secondary in dataset.training_scopes
    assert secondary not in dataset.evaluation_scopes


def test_window_first_split_keeps_validation_and_training_observations_disjoint():
    # 62 observations give 32 windows; 30 are purged, so one validation and one training
    # window remain, 31 observations apart.
    dataset = TrainingDatasetBuilder(FittingSettings()).build(
        snapshot(observations=62, ramp=True), manifest()
    )

    scope = dataset.scopes[0]
    assert scope.validation_sample_count == 1
    assert scope.training_sample_count == 1
    assert scope.validation_inputs is not None
    assert scope.validation_targets is not None
    assert scope.training_inputs is not None
    assert scope.training_targets is not None
    assert scope.training_observations is not None
    assert scope.validation_inputs[0, :, 0].tolist() == [index + 2 for index in range(30)]
    assert scope.validation_targets[0].tolist() == [30 + 4, 30 + 6]
    assert scope.training_inputs[0, :, 0].tolist() == [index + 2 for index in range(31, 61)]
    assert scope.training_targets[0].tolist() == [61 + 4, 61 + 6]
    assert scope.training_observations[0, 0] == 31 + 2


def test_builder_uses_only_observations_inside_requested_interval():
    value = snapshot()
    bounded = replace(
        value,
        time_window=TimeWindow(
            startTime=value.time_window.start_time + timedelta(seconds=100),
            stopTime=value.time_window.start_time + timedelta(seconds=199),
        ),
    )

    dataset = TrainingDatasetBuilder(FittingSettings()).build(bounded, manifest())

    assert {scope.observation_count for scope in dataset.scopes} == {100}
    assert all(
        bounded.time_window.start_time <= timestamp <= bounded.time_window.stop_time
        for scope in dataset.scopes
        for timestamp in scope.observation_timestamps
    )


def test_triggering_scope_requires_training_and_reference_validation():
    value = snapshot()
    insufficient = DatasetSnapshot(
        **{
            **value.__dict__,
            "records": tuple(
                record for record in value.records if record.scope_keys == ("scope-b",)
            ),
        }
    )

    with pytest.raises(TrainingDataError, match="triggering scope"):
        TrainingDatasetBuilder(FittingSettings()).build(insufficient, manifest())


def test_dataset_evidence_reports_counts_independent_of_scope_order_and_endianness():
    dataset = TrainingDatasetBuilder(FittingSettings()).build(snapshot(), manifest())
    reordered = replace(dataset, scopes=tuple(reversed(dataset.scopes)))
    big_endian = replace(
        dataset,
        scopes=tuple(
            replace(
                scope,
                observations=scope.observations.astype(">f8"),
                training_inputs=(
                    None
                    if scope.training_inputs is None
                    else scope.training_inputs.astype(">f8")
                ),
                training_targets=(
                    None
                    if scope.training_targets is None
                    else scope.training_targets.astype(">f8")
                ),
                validation_inputs=(
                    None
                    if scope.validation_inputs is None
                    else scope.validation_inputs.astype(">f8")
                ),
                validation_targets=(
                    None
                    if scope.validation_targets is None
                    else scope.validation_targets.astype(">f8")
                ),
            )
            for scope in dataset.scopes
        ),
    )

    expected = dataset_evidence(dataset)

    assert dataset_evidence(reordered) == expected
    assert dataset_evidence(big_endian) == expected


def test_dataset_evidence_tracks_explicit_observation_and_split_counts():
    dataset = TrainingDatasetBuilder(FittingSettings()).build(snapshot(), manifest())
    changed_split = TrainingDatasetBuilder(
        FittingSettings(validation_ratio=0.2)
    ).build(snapshot(), manifest())

    assert dataset_evidence(changed_split).observation_count == 800
    assert dataset_evidence(changed_split).validation_sample_count != dataset_evidence(
        dataset
    ).validation_sample_count


def test_dataset_evidence_identifies_the_traffic_workload_and_counts():
    evidence = dataset_evidence(
        TrainingDatasetBuilder(FittingSettings()).build(snapshot(), manifest())
    )
    payload = evidence.as_dict()

    assert set(payload) == {
        "workload_profile",
        "observation_count",
        "training_sample_count",
        "validation_sample_count",
    }


def manifest_of(*features: str) -> dict[str, object]:
    value = manifest()
    value["model"] = {"input_size": len(features), "output_size": 2}
    value["inference"] = {**value["inference"], "feature_order": list(features)}
    return value


def test_a_model_may_take_a_subset_of_the_known_features_in_its_own_order():
    # Observation i of the ramp has ul_vol i + 4 and dl_vol i + 6.
    dataset = TrainingDatasetBuilder(FittingSettings()).build(
        snapshot(observations=62, ramp=True), manifest_of("dl_vol", "ul_vol")
    )

    assert dataset.feature_order == ("dl_vol", "ul_vol")
    assert dataset.output_fields == ("ul_vol", "dl_vol")
    assert dataset.output_indices == (1, 0)
    scope = dataset.scopes[0]
    assert scope.observations.shape == (62, 2)
    assert scope.training_inputs.shape == (1, 30, 2)
    assert scope.training_inputs[0, 0].tolist() == [31 + 6, 31 + 4]
    assert scope.training_targets[0].tolist() == [61 + 4, 61 + 6]


def test_a_scope_without_records_has_empty_rows_of_the_model_features():
    value = snapshot()
    value = replace(value, records=value.records[:1])

    empty = TrainingDatasetBuilder(FittingSettings()).build(
        value, manifest_of("ul_vol", "dl_vol")
    ).scopes[1]

    assert empty.observations.shape == (0, 2)
    assert not empty.training_eligible


@pytest.mark.parametrize(
    "features",
    [
        ("ul_vol", "dl_vol", "latency"),
        ("ul_vol", "dl_vol", "ul_vol"),
        (),
    ],
    ids=("unknown", "duplicate", "empty"),
)
def test_unknown_repeated_or_missing_features_are_refused(features):
    with pytest.raises(TrainingDataError, match="feature order"):
        TrainingDatasetBuilder(FittingSettings()).build(snapshot(), manifest_of(*features))


def ramp_snapshot(rows: int, step_seconds: int) -> DatasetSnapshot:
    """Both scopes' rows step_seconds apart; row i has ul_vol i + 4 and dl_vol i + 6."""
    value = snapshot()
    start = value.time_window.start_time
    items = notification_items(rows, ramp=True)
    for index, item in enumerate(items):
        item["timeStamp"] = (start + timedelta(seconds=index * step_seconds)).isoformat()
    return replace(
        value,
        time_window=TimeWindow(
            startTime=start, stopTime=start + timedelta(seconds=rows * step_seconds)
        ),
        records=(
            upf_record("record-a", "scope-a", items),
            upf_record("record-b", "scope-b", items),
        ),
    )


def short_manifest() -> dict[str, object]:
    """Uplink and downlink volume, twelve rows in."""
    value = manifest_of("ul_vol", "dl_vol")
    value["inference"]["seq_length"] = 12
    return value


def row_numbers(inputs, targets) -> set[int]:
    """The rows that windows of the ramp use; ul_vol of row i is i + 4."""
    return {int(value) - 4 for value in inputs[:, :, 0].ravel()} | {
        int(value) - 4 for value in targets[:, 0]
    }


def split_of(rows: int, **settings):
    builder = TrainingDatasetBuilder(FittingSettings(**settings))
    return builder.build(ramp_snapshot(rows, 5), short_manifest()).scopes[0]


@pytest.mark.parametrize("rows", [39, 62, 600])
def test_validation_from_both_ends_shares_no_row_with_training(rows):
    scope = split_of(rows, validation_split="oldest_and_newest")

    validation = row_numbers(scope.validation_inputs, scope.validation_targets)
    training = row_numbers(scope.training_inputs, scope.training_targets)
    assert not validation & training
    # Both ends are validated on, with half of validation_ratio and at least one window each.
    per_end = max(1, int((rows - 12 - 2 * 12) * 0.10 / 2))
    assert scope.validation_sample_count == 2 * per_end
    assert {0, rows - 1} <= validation
    assert max(row for row in validation if row < min(training)) == 12 + per_end - 1
    assert min(training) == 12 + per_end
    assert max(training) == rows - 1 - 12 - per_end
    assert scope.training_observations[:, 0].tolist() == [row + 4 for row in sorted(training)]


def test_the_recent_period_is_counted_back_from_the_newest_training_row():
    scope = split_of(600, validation_split="oldest_and_newest", training_window_seconds=1200)

    everything = split_of(600, validation_split="oldest_and_newest")
    newest = max(row_numbers(everything.training_inputs, everything.training_targets))
    # 1200 s of 5 s rows: 240 rows, which hold 228 windows of twelve rows and their target.
    assert len(scope.training_observations) == 240
    assert scope.training_sample_count == 228
    assert row_numbers(scope.training_inputs, scope.training_targets) == set(
        range(newest - 239, newest + 1)
    )
    # Validation does not move with the training period.
    assert scope.validation_inputs.tolist() == everything.validation_inputs.tolist()


def test_the_recent_period_ends_at_the_newest_row_without_a_newer_validation_part():
    scope = split_of(600, training_window_seconds=1200)

    assert row_numbers(scope.training_inputs, scope.training_targets) == set(range(360, 600))
    assert scope.validation_sample_count == split_of(600).validation_sample_count


@pytest.mark.parametrize(
    ("rows", "settings"),
    [
        # Three windows are needed around the two purged gaps; 38 rows leave two.
        pytest.param(38, {"validation_split": "oldest_and_newest"}, id="both-ends"),
        # Thirteen rows make one window, so a 60 s period holds none.
        pytest.param(600, {"training_window_seconds": 60}, id="period-shorter-than-a-window"),
    ],
)
def test_too_little_data_for_the_split_fails_the_triggering_scope(rows, settings):
    with pytest.raises(TrainingDataError, match="triggering scope"):
        split_of(rows, **settings)
