"""Characterize NNBOLT PyTorch builder behavior."""

import logging
import re

import pytest
import torch
import torch.nn as nn

from nnbolt import BuildError, bolt_meta, build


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


def test_build_rejects_unavailable_torch_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(bolt_meta["L"], "torch", "UnavailableLayer")

    with pytest.raises(
        BuildError, match=r"PyTorch layer 'UnavailableLayer' is unavailable\."
    ):
        build("L[o]", 8, 2)
