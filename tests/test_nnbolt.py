"""Characterize the supported NNBOLT module behavior."""

import logging
import re

import pytest
import torch
import torch.nn as nn

import nnbolt
from nnbolt import bolt_from_params, build, describe, parse_arg, parse_component


@pytest.mark.parametrize(
    ("nnstring", "expected"),
    [
        ("", []),
        (
            "L[o]AreD[p=0.5]",
            [
                {"type": "L", "arg": "d,o"},
                {"type": "A", "enum": "re"},
                {"type": "D", "arg": "p=0.5"},
            ],
        ),
        (
            "L[d*2]AreL[o]",
            [
                {"type": "L", "arg": "d,d*2"},
                {"type": "A", "enum": "re"},
                {"type": "L", "arg": "d*2,o"},
            ],
        ),
    ],
)
def test_parse_component_extracts_components(
    nnstring: str, expected: list[dict]
) -> None:
    assert parse_component(nnstring) == expected


@pytest.mark.parametrize(
    ("nnstring", "message"),
    [
        (
            "X[d]",
            "Unrecognized component 'X' at position 1. Valid components are: "
            "['L', 'B', 'A', 'D']. Input so far: 'X'",
        ),
        (
            "l[o]",
            "Invalid character 'l' at position 1. Expected an uppercase component "
            "identifier. Input so far: 'l'",
        ),
        (
            "L",
            "Missing required arguments for component 'L' at position 1. "
            "Input so far: 'L'",
        ),
        (
            "Axx",
            "Unrecognized enum string 'xx' for component 'A' at position 3. Valid "
            "enums are: ['re', 'lr', 'ge', 'el', 'se', 'pr', 'si', 'ta', 'ss', "
            "'hs', 'ts']. Input so far: 'Axx'",
        ),
        (
            "A",
            "Expected a lowercase character for enum after 'A', found '' at "
            "position 1. Input so far: 'A'",
        ),
        ("D[x=0.5]", "Unknown named argument 'x' for 'Dropout' at position 0."),
        (
            "D[p=2.0]",
            "Invalid named argument 'p=2.0' for 'Dropout'. Expected format: "
            "(1|0\\.\\d{1,2})$.",
        ),
        (
            "D[0.5]",
            "Unnamed argument '0.5' at position 0 for 'Dropout'. Expected named "
            "arguments.",
        ),
        (
            "L[d",
            "Opening '[' at position 3 does not have a matching closing ']'. "
            "Input so far: 'L[d'",
        ),
    ],
)
def test_invalid_syntax_raises_current_message(nnstring: str, message: str) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        build(nnstring, 64, 10)


@pytest.mark.parametrize(
    ("code", "layer_type"),
    [
        ("re", nn.ReLU),
        ("lr", nn.LeakyReLU),
        ("ge", nn.GELU),
        ("el", nn.ELU),
        ("se", nn.SELU),
        ("pr", nn.PReLU),
        ("si", nn.Sigmoid),
        ("ta", nn.Tanh),
        ("ts", nn.Tanhshrink),
        ("ss", nn.Softshrink),
        ("hs", nn.Hardshrink),
    ],
)
def test_builds_supported_activation(code: str, layer_type: type[nn.Module]) -> None:
    assert isinstance(build(f"A{code}", 8, 2)[0], layer_type)


@pytest.mark.parametrize(
    ("nnstring", "attribute", "expected"),
    [
        ("Alr[n=0.2,i=T]", "negative_slope", 0.2),
        ("Alr[n=0.2,i=T]", "inplace", True),
        ("Ael[a=2.5]", "alpha", 2.5),
        ("Ase[i=T]", "inplace", True),
        ("Apr[n=3]", "num_parameters", 3),
    ],
)
def test_builds_activation_named_arguments(
    nnstring: str, attribute: str, expected: object
) -> None:
    assert getattr(build(nnstring, 8, 2)[0], attribute) == expected


@pytest.mark.parametrize(
    ("nnstring", "out_features"),
    [
        ("L[o]", 10),
        ("L[128]", 128),
        ("L[d*2]", 128),
        ("L[d*0.5]", 32),
        ("L[d*1.2]", 76),
    ],
)
def test_linear_widths(nnstring: str, out_features: int) -> None:
    layer = build(nnstring, 64, 10)[0]
    assert isinstance(layer, nn.Linear)
    assert layer.in_features == 64
    assert layer.out_features == out_features


@pytest.mark.parametrize(("value", "has_bias"), [("T", True), ("F", False)])
def test_linear_bias(value: str, has_bias: bool) -> None:
    layer = build(f"L[o,b={value}]", 64, 10)[0]
    assert isinstance(layer, nn.Linear)
    assert (layer.bias is not None) is has_bias


@pytest.mark.parametrize(
    ("nnstring", "attributes"),
    [
        ("L[16]B", {"num_features": 16}),
        ("L[16]B[e=0.001,m=0.2]", {"eps": 0.001, "momentum": 0.2}),
        ("L[16]B[a=F]", {"affine": False}),
        ("L[16]B[t=F]", {"track_running_stats": False}),
    ],
)
def test_batch_norm_infers_width(nnstring: str, attributes: dict[str, object]) -> None:
    layer = build(nnstring, 8, 2)[1]
    assert isinstance(layer, nn.BatchNorm1d)
    for attribute, expected in attributes.items():
        assert getattr(layer, attribute) == expected


@pytest.mark.parametrize(
    ("nnstring", "attribute", "expected"),
    [("D[p=0.25]", "p", 0.25), ("D[i=T]", "inplace", True)],
)
def test_dropout_named_arguments(
    nnstring: str, attribute: str, expected: object
) -> None:
    assert getattr(build(nnstring, 8, 2)[0], attribute) == expected


EXAMPLE_STRINGS = [
    "L[o,b=T]",
    "L[d]AreL[o]",
    "L[d]AreL[d]AreL[o]",
    "L[d]D[p=0.5]AreL[o]",
    "L[d]D[p=0.5]AreL[d]D[p=0.5]L[o]",
    "L[d*1.2]D[p=0.5]AreL[d*0.8]D[p=0.5]AreL[o]",
    "L[d]BAreL[o]",
    "L[d]B[a=T]AreL[d]B[a=T]AreL[o]",
    "L[d]BD[p=0.5]AreL[o]",
    "L[d*1.2]BAreL[d*0.8]BAreL[o]",
    "L[d]B[e=0.001,m=0.1]AreL[o]",
]


@pytest.mark.parametrize("nnstring", EXAMPLE_STRINGS)
def test_builds_documented_example(nnstring: str) -> None:
    assert isinstance(build(nnstring, 10, 3), nn.Sequential)


def test_built_model_runs_forward_pass() -> None:
    model = build("L[d*2]AreL[o]", 4, 2)
    result = model(torch.ones((3, 4)))
    assert result.shape == (3, 2)


def test_describe_contains_layers_and_arguments() -> None:
    description = describe("L[16,b=F]B[e=0.001]D[p=0.25]Ael[a=2.0]L[o]", 8, 3)
    for content in (
        "Linear",
        "BatchNorm1d",
        "Dropout",
        "ELU",
        "16",
        "bias=False",
        "eps=0.001",
        "p=0.25",
        "alpha=2.0",
    ):
        assert content in description


def test_describe_rejects_invalid_component() -> None:
    with pytest.raises(ValueError, match="Unrecognized component 'X'"):
        describe("X[o]", 64, 10)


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
    monkeypatch.setattr(nnbolt, "DEFAULT_MAX_BLOCKS", 1)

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


@pytest.mark.parametrize(("code", "approximation"), [("t", "tanh"), ("n", "none")])
def test_gelu_accepts_string_approximation_option(
    code: str, approximation: str
) -> None:
    layer = build(f"Age[a={code}]", 8, 2)[0]
    assert isinstance(layer, nn.GELU)
    assert layer.approximate == approximation


@pytest.mark.parametrize(
    ("code", "layer_type"), [("ss", nn.Softshrink), ("hs", nn.Hardshrink)]
)
def test_shrink_activation_accepts_lambd_argument(
    code: str, layer_type: type[nn.Module]
) -> None:
    layer = build(f"A{code}[l=0.4]", 8, 2)[0]
    assert isinstance(layer, layer_type)
    assert layer.lambd == 0.4


def test_gelu_rejects_raw_approximation_value() -> None:
    message = "Invalid named argument 'a=tanh' for 'GELU'. Expected format: (t|n)$."
    with pytest.raises(ValueError, match=re.escape(message)):
        build("Age[a=tanh]", 8, 2)


def test_parse_arg_rejects_unknown_value_symbol() -> None:
    metadata = {"name": "Example", "arg": {"fixed": [r"[a-z]$"]}}
    with pytest.raises(ValueError, match="Unknown argument value 'x'"):
        parse_arg("x", metadata, 8, 2)


def test_build_logs_debug_records_without_console_output(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with caplog.at_level(logging.DEBUG, logger="nnbolt"):
        build("L[o]", 8, 2)

    assert [record.levelno for record in caplog.records] == [
        logging.DEBUG,
        logging.DEBUG,
    ]
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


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
