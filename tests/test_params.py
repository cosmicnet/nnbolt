"""Characterize NNBOLT parameter-dictionary emission behavior."""

import re

import pytest

import nnbolt
import nnbolt.params
from nnbolt import bolt_from_params


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({"L1": "o"}, "L[o]"),
        ({"L1": "8", "L2": "o"}, "L[8]L[o]"),
        ({"L1": "8", "L2": "4", "L3": "o"}, "L[8]L[4]L[o]"),
        (
            {
                "L1": "8",
                "B1": "",
                "D1": "p=0.2",
                "A1": "re",
                "L2": "o",
            },
            "L[8]BD[p=0.2]AreL[o]",
        ),
        (
            {"L1": "8", "B1": "a=F", "L2": "4", "A2": "ta", "L3": "o"},
            "L[8]B[a=F]L[4]AtaL[o]",
        ),
        ({"L1": "8", "D1": "p=0.2", "L2": "o"}, "L[8]D[p=0.2]L[o]"),
    ],
)
def test_bolt_from_params_emits_current_order(
    params: dict[str, str | None], expected: str
) -> None:
    assert bolt_from_params(params) == expected


def test_bolt_from_params_requires_output_final_layer() -> None:
    with pytest.raises(ValueError, match="Final layer must go to o"):
        bolt_from_params({"L1": "8"})


@pytest.mark.parametrize(
    ("params", "offending_key"),
    [
        ({"L1": "8", "L3": "o"}, "L3"),
        ({"L1": "o", "D2": "p=0.1"}, "D2"),
        ({"L1": "o", "L0": "8"}, "L0"),
        ({"L1": "o", "B0": ""}, "B0"),
        ({"L1": "o", "D0": "p=0.1"}, "D0"),
        ({"L1": "o", "A0": "re"}, "A0"),
    ],
)
def test_bolt_from_params_rejects_invalid_notation_keys(
    params: dict[str, str | None], offending_key: str
) -> None:
    message = f"Orphaned or out-of-range notation keys: {offending_key}"
    with pytest.raises(ValueError, match=re.escape(message)):
        bolt_from_params(params)


def test_bolt_from_params_treats_none_values_as_absent() -> None:
    params = {
        "L1": "8",
        "B1": None,
        "D1": None,
        "A1": None,
        "L2": "o",
        "B2": None,
        "D2": None,
        "A2": None,
        "L3": None,
    }

    assert bolt_from_params(params) == "L[8]L[o]"


def test_bolt_from_params_ignores_foreign_keys() -> None:
    assert bolt_from_params({"L1": "o", "lr": "0.01"}) == "L[o]"


def test_bolt_from_params_rejects_blocks_over_explicit_cap() -> None:
    with pytest.raises(ValueError, match="max_blocks limit 1"):
        bolt_from_params({"L1": "8", "L2": "o"}, max_blocks=1)


def test_bolt_from_params_accepts_blocks_within_explicit_cap() -> None:
    assert bolt_from_params({"L1": "8", "L2": "o"}, max_blocks=2) == "L[8]L[o]"


def test_bolt_from_params_uses_default_block_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(nnbolt.params, "DEFAULT_MAX_BLOCKS", 1)

    with pytest.raises(ValueError, match="max_blocks limit 1"):
        bolt_from_params({"L1": "8", "L2": "o"})


def test_bolt_from_params_emits_all_blocks_without_default_cap() -> None:
    params: dict[str, str | None] = {
        "L1": "12",
        "L2": "10",
        "L3": "8",
        "L4": "6",
        "L5": "4",
        "L6": "2",
        "L7": "o",
    }

    assert bolt_from_params(params) == "L[12]L[10]L[8]L[6]L[4]L[2]L[o]"


@pytest.mark.parametrize(
    "params",
    [
        {"L1": "o", "D1": "p=0.2"},
        {"L1": "8", "L2": "o", "D2": "p=0.2"},
        {"L1": "8", "L2": "4", "L3": "o", "D3": "p=0.2"},
    ],
)
def test_bolt_from_params_rejects_dropout_on_final_layer(
    params: dict[str, str | None],
) -> None:
    with pytest.raises(ValueError, match="Final layer must not have dropout"):
        bolt_from_params(params)


def test_four_layer_params_reject_dropout_on_final_layer() -> None:
    with pytest.raises(ValueError, match="Final layer must not have dropout"):
        bolt_from_params({"L1": "8", "L2": "6", "L3": "4", "L4": "o", "D4": "p=0.2"})


def test_four_layer_params_allow_dropout_on_penultimate_layer() -> None:
    assert (
        bolt_from_params({"L1": "8", "L2": "6", "L3": "4", "D3": "p=0.2", "L4": "o"})
        == "L[8]L[6]L[4]D[p=0.2]L[o]"
    )


def test_five_layer_params_emit_all_layers() -> None:
    assert (
        bolt_from_params({"L1": "8", "L2": "6", "L3": "4", "L4": "2", "L5": "o"})
        == "L[8]L[6]L[4]L[2]L[o]"
    )
