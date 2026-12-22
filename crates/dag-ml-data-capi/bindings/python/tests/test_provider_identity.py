"""The provider joins features and targets by ID, never by row position.

The rows below are stored in another order than the relations of the fixture: a join by position
gives other numbers. Expected values are read by hand from ``ROWS`` and ``TARGETS``.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from dag_ml_data_provider import InMemoryProvider, find_capi_library

_FIXTURES = Path(__file__).resolve().parents[5] / "examples/fixtures/oof_campaign"

ROWS = {
    "obs.S002.base": [4.0, 40.0],
    "obs.S001.aug0": [3.0, 30.0],
    "obs.S001.rep1": [2.0, 20.0],
    "obs.S001.base": [1.0, 10.0],
}
TARGETS = {"S002": 7.0, "S001": 42.0}


@pytest.fixture(autouse=True)
def _library() -> None:
    try:
        find_capi_library()
    except FileNotFoundError:
        pytest.skip("dag-ml-data C ABI cdylib not found; build with `cargo build -p dag-ml-data-capi --lib`")


def _envelope() -> dict[str, Any]:
    return json.loads((_FIXTURES / "coordinator_data_plan_envelope_nir.json").read_text(encoding="utf-8"))


def _provider(
    rows: list[tuple[str, list[float]]] | None = None,
    targets: list[tuple[str, float]] | None = None,
    envelope: dict[str, Any] | None = None,
) -> InMemoryProvider:
    rows = list(ROWS.items()) if rows is None else rows
    targets = list(TARGETS.items()) if targets is None else targets
    return InMemoryProvider(
        json.dumps(envelope or _envelope()).encode("utf-8"),
        f64_feature_matrices=[
            {
                "feature_set_id": "x",
                "representation_id": "tabular_numeric",
                "feature_names": ["f0", "f1"],
                "observation_ids": [observation for observation, _ in rows],
                "values": [value for _, values in rows for value in values],
            }
        ],
        target_tables=[
            {"target_id": "y", "values": [{"sample_id": sample, "value": value} for sample, value in targets]}
        ],
    )


def _view(provider: InMemoryProvider, spec: dict[str, Any]) -> int:
    request = _FIXTURES / "materialization_request_model_base_x.json"
    return provider.make_view(provider.materialize_file(request), spec)


@pytest.mark.parametrize("order", [["S001", "S002"], ["S002", "S001"]])
@pytest.mark.parametrize("reverse_storage", [False, True])
def test_rows_follow_the_requested_ids(order: list[str], reverse_storage: bool) -> None:
    rows, targets = list(ROWS.items()), list(TARGETS.items())
    if reverse_storage:
        rows.reverse()
        targets.reverse()
    with _provider(rows, targets) as provider:
        view = _view(provider, {"sample_ids": order})
        features = provider.feature_values(view, "x")
        values = provider.target_values(view, "y")
    assert len(features) == 4
    for row in features:
        assert [row["features"]["f0"], row["features"]["f1"]] == ROWS[row["observation_id"]]
        assert row["observation_id"].split(".")[1] == row["sample_id"]
    # The repetitions and the augmented row of a sample stay together, in the requested order.
    assert list(dict.fromkeys(row["sample_id"] for row in features)) == order
    assert [row["sample_id"] for row in features].count("S001") == 3
    assert [(row["sample_id"], row["value"]) for row in values] == [(sample, TARGETS[sample]) for sample in order]


def test_an_augmented_row_does_not_reach_a_view_without_augmentation() -> None:
    with _provider() as provider:
        view = _view(provider, {"sample_ids": ["S001"], "include_augmented": False})
        features = provider.feature_values(view, "x")
    assert sorted(row["observation_id"] for row in features) == ["obs.S001.base", "obs.S001.rep1"]


def test_duplicate_rows_are_refused_with_their_name() -> None:
    rows = list(ROWS.items())
    with pytest.raises(RuntimeError, match=r"duplicate observation `obs\.S002\.base`"):
        _provider(rows=[rows[0], rows[0], *rows[2:]])
    with pytest.raises(RuntimeError, match="duplicate sample `S001`"):
        _provider(targets=[*TARGETS.items(), ("S001", 41.0)])
    envelope = _envelope()
    records = envelope["coordinator_relations"]["records"]
    records.append(copy.deepcopy(records[1]))
    with pytest.raises(RuntimeError, match=r"duplicate coordinator observation `obs\.S001\.base`"):
        _provider(envelope=envelope)


def test_a_missing_row_is_refused() -> None:
    rows = [(name, values) for name, values in ROWS.items() if name != "obs.S002.base"]
    with _provider(rows=rows) as provider:
        view = _view(provider, {})
        with pytest.raises(RuntimeError):
            provider.feature_values(view, "x")
    with _provider(targets=[("S001", 42.0)]) as provider:
        view = _view(provider, {})
        with pytest.raises(RuntimeError):
            provider.target_values(view, "y")


@pytest.mark.xfail(strict=True, reason="defect: the binding reports a status number and drops the message")
def test_a_missing_row_is_refused_with_its_name() -> None:
    with _provider(targets=[("S001", 42.0)]) as provider:
        view = _view(provider, {})
        with pytest.raises(RuntimeError, match="S002"):
            provider.target_values(view, "y")
