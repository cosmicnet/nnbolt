"""Characterize NNBOLT PyTorch builder behavior."""

import logging
import re
from typing import cast

import pytest
import torch
import torch.nn as nn

from nnbolt import ArgumentError, BuildError, ParseError, bolt_meta, build, describe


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
        ("sw", nn.SiLU),
        ("mi", nn.Mish),
        ("sp", nn.Softplus),
        ("sn", nn.Softsign),
        ("ht", nn.Hardtanh),
        ("hw", nn.Hardswish),
        ("hg", nn.Hardsigmoid),
        ("lg", nn.LogSigmoid),
        ("ce", nn.CELU),
        ("rr", nn.RReLU),
        ("rs", nn.ReLU6),
        ("sm", nn.Softmax),
        ("lm", nn.LogSoftmax),
    ],
)
def test_builds_supported_activation(code: str, layer_type: type[nn.Module]) -> None:
    assert isinstance(build(f"A{code}", input_dim=8, output_dim=2)[0], layer_type)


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
    assert getattr(build(nnstring, input_dim=8, output_dim=2)[0], attribute) == expected


def test_leaky_relu_accepts_slope_above_one() -> None:
    layer = build("Alr[n=2.5]", input_dim=8, output_dim=2)[0]

    assert isinstance(layer, nn.LeakyReLU)
    assert layer.negative_slope == 2.5


@pytest.mark.parametrize(
    ("nnstring", "attributes"),
    [
        ("Asw[i=T]", {"inplace": True}),
        ("Ami[i=T]", {"inplace": True}),
        ("Asp[b=2.5,t=5.5]", {"beta": 2.5, "threshold": 5.5}),
        ("Aht[n=-1,x=1,i=T]", {"min_val": -1, "max_val": 1, "inplace": True}),
        ("Aht[n=-1.5]", {"min_val": -1.5}),
        ("Ahw[i=T]", {"inplace": True}),
        ("Ahg[i=T]", {"inplace": True}),
        ("Ace[a=2.5,i=T]", {"alpha": 2.5, "inplace": True}),
        ("Arr[l=0.1,u=0.9,i=T]", {"lower": 0.1, "upper": 0.9, "inplace": True}),
        ("Ars[i=T]", {"inplace": True}),
        ("Asm[d=-1]", {"dim": -1}),
        ("Alm[d=-1]", {"dim": -1}),
    ],
)
def test_builds_new_activation_named_arguments(
    nnstring: str,
    attributes: dict[str, object],
) -> None:
    layer = build(nnstring, input_dim=8, output_dim=2)[0]

    for attribute, expected in attributes.items():
        actual = getattr(layer, attribute)
        assert actual == expected
        assert type(actual) is type(expected)


@pytest.mark.parametrize(
    ("nnstring", "argument"),
    [
        ("Asw[i=1]", "i=1"),
        ("Asp[b=0]", "b=0"),
        ("Aht[n=negative]", "n=negative"),
        ("Arr[u=1.1]", "u=1.1"),
        ("Asm[d=-1.5]", "d=-1.5"),
    ],
)
def test_activation_regexes_reject_invalid_values(
    nnstring: str,
    argument: str,
) -> None:
    with pytest.raises(
        ArgumentError,
        match=rf"Invalid named argument '{re.escape(argument)}'",
    ):
        build(nnstring, input_dim=8, output_dim=2)


def test_activation_metadata_has_no_minimum_torch_version() -> None:
    assert all(
        "min_torch" not in metadata for metadata in bolt_meta["A"]["enum"].values()
    )


@pytest.mark.parametrize(
    ("nnstring", "out_features"),
    [
        ("L[o]", 10),
        ("L[128]", 128),
        ("L[d*2]", 128),
        ("L[d*0.5]", 32),
        ("L[d*1.2]", 76),
        ("L[d/o]", 6),
        ("L[o*o]", 100),
        ("L[d*10]", 640),
        ("L[d*0.125]", 8),
    ],
)
def test_linear_widths(nnstring: str, out_features: int) -> None:
    layer = build(nnstring, input_dim=64, output_dim=10)[0]
    assert isinstance(layer, nn.Linear)
    assert layer.in_features == 64
    assert layer.out_features == out_features


def test_linear_division_uses_exact_floor_semantics() -> None:
    layer = build("L[d/3]", input_dim=9, output_dim=2)[0]

    assert isinstance(layer, nn.Linear)
    assert layer.out_features == 3


@pytest.mark.parametrize(("value", "has_bias"), [("T", True), ("F", False)])
def test_linear_bias(value: str, has_bias: bool) -> None:
    layer = build(f"L[o,b={value}]", input_dim=64, output_dim=10)[0]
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
    layer = build(nnstring, input_dim=8, output_dim=2)[1]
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
    assert getattr(build(nnstring, input_dim=8, output_dim=2)[0], attribute) == expected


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
    assert isinstance(build(nnstring, input_dim=10, output_dim=3), nn.Sequential)


def test_built_model_runs_forward_pass() -> None:
    model = build("L[d*2]AreL[o]", input_dim=4, output_dim=2)
    result = model(torch.ones((3, 4)))
    assert result.shape == (3, 2)


@pytest.mark.parametrize(("code", "approximation"), [("t", "tanh"), ("n", "none")])
def test_gelu_accepts_string_approximation_option(
    code: str, approximation: str
) -> None:
    layer = build(f"Age[a={code}]", input_dim=8, output_dim=2)[0]
    assert isinstance(layer, nn.GELU)
    assert layer.approximate == approximation


@pytest.mark.parametrize(
    ("code", "layer_type"), [("ss", nn.Softshrink), ("hs", nn.Hardshrink)]
)
def test_shrink_activation_accepts_lambd_argument(
    code: str, layer_type: type[nn.Module]
) -> None:
    layer = build(f"A{code}[l=0.4]", input_dim=8, output_dim=2)[0]
    assert isinstance(layer, layer_type)
    assert layer.lambd == 0.4


def test_gelu_rejects_raw_approximation_value() -> None:
    message = "Invalid named argument 'a=tanh' for 'GELU'. Expected format: (t|n)$."
    with pytest.raises(ValueError, match=re.escape(message)):
        build("Age[a=tanh]", input_dim=8, output_dim=2)


def test_build_logs_debug_records_without_console_output(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with caplog.at_level(logging.DEBUG, logger="nnbolt"):
        build("L[o]", input_dim=8, output_dim=2)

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
        build("L[o]", input_dim=8, output_dim=2)


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        (
            {"name": "Unavailable", "torch": "UnavailableLayer"},
            "PyTorch layer 'UnavailableLayer' is unavailable.",
        ),
        (
            {
                "name": "VersionedUnavailable",
                "torch": "UnavailableLayer",
                "min_torch": "2.1",
            },
            "PyTorch layer 'UnavailableLayer' is unavailable. "
            "It requires PyTorch 2.1 or later.",
        ),
    ],
)
def test_build_reports_synthetic_activation_availability(
    monkeypatch: pytest.MonkeyPatch,
    metadata: dict[str, str],
    message: str,
) -> None:
    monkeypatch.setitem(bolt_meta["A"]["enum"], "zz", metadata)

    with pytest.raises(BuildError, match=re.escape(message)):
        build("Azz", input_dim=8, output_dim=2)


def test_describe_includes_new_activation_name_and_arguments() -> None:
    description = describe("Aht[n=-1,x=1]", input_dim=8, output_dim=2)

    assert description == "Hardtanh [min_val=-1, max_val=1]"


@pytest.mark.parametrize(
    ("shape", "layer_type"),
    [
        ((3, 16), nn.Conv1d),
        ((3, 16, 16), nn.Conv2d),
        ((3, 8, 8, 8), nn.Conv3d),
    ],
)
def test_convolution_family_follows_rank(
    shape: tuple[int, ...], layer_type: type[nn.Module]
) -> None:
    assert isinstance(
        build("C[6,k=3,p=1]", input_shape=shape, output_dim=2)[0],
        layer_type,
    )


@pytest.mark.parametrize(
    ("nnstring", "shape", "layer_type"),
    [
        ("Pm[k=2]", (3, 16), nn.MaxPool1d),
        ("Pm[k=2]", (3, 16, 16), nn.MaxPool2d),
        ("Pm[k=2]", (3, 8, 8, 8), nn.MaxPool3d),
        ("Pa[k=2]", (3, 16), nn.AvgPool1d),
        ("Pa[k=2]", (3, 16, 16), nn.AvgPool2d),
        ("Pa[k=2]", (3, 8, 8, 8), nn.AvgPool3d),
        ("Pqa[2]", (3, 16), nn.AdaptiveAvgPool1d),
        ("Pqa[2]", (3, 16, 16), nn.AdaptiveAvgPool2d),
        ("Pqa[2]", (3, 8, 8, 8), nn.AdaptiveAvgPool3d),
    ],
)
def test_pooling_family_follows_rank(
    nnstring: str,
    shape: tuple[int, ...],
    layer_type: type[nn.Module],
) -> None:
    assert isinstance(build(nnstring, input_shape=shape, output_dim=2)[0], layer_type)


@pytest.mark.parametrize(
    ("shape", "layer_type"),
    [
        ((8,), nn.BatchNorm1d),
        ((8, 16), nn.BatchNorm1d),
        ((8, 16, 16), nn.BatchNorm2d),
        ((8, 8, 8, 8), nn.BatchNorm3d),
    ],
)
def test_batch_norm_family_follows_rank(
    shape: tuple[int, ...], layer_type: type[nn.Module]
) -> None:
    assert isinstance(build("B", input_shape=shape, output_dim=2)[0], layer_type)


@pytest.mark.parametrize(
    ("shape", "layer_type"),
    [
        ((8, 16), nn.Dropout1d),
        ((8, 16, 16), nn.Dropout2d),
        ((8, 8, 8, 8), nn.Dropout3d),
    ],
)
def test_spatial_dropout_family_follows_rank(
    shape: tuple[int, ...], layer_type: type[nn.Module]
) -> None:
    layer = build("Ds[p=0.25,i=T]", input_shape=shape, output_dim=2)[0]

    assert isinstance(layer, layer_type)
    assert layer.p == 0.25
    assert cast(bool, layer.inplace) is True


def test_convolution_uses_declared_defaults() -> None:
    layer = build("C[6,k=3]", input_shape=(4, 12), output_dim=2)[0]

    assert isinstance(layer, nn.Conv1d)
    assert layer.stride == (1,)
    assert layer.padding == (0,)
    assert layer.groups == 1


def test_convolution_new_arguments_land_on_backend_module() -> None:
    layer = build(
        "C[6,k=3:5,s=2:1,p=1:2,d=2:1,g=2,b=F,m=e]",
        input_shape=(4, 20, 20),
        output_dim=2,
    )[0]

    assert isinstance(layer, nn.Conv2d)
    assert layer.kernel_size == (3, 5)
    assert layer.stride == (2, 1)
    assert layer.padding == (1, 2)
    assert layer.dilation == (2, 1)
    assert layer.groups == 2
    assert layer.bias is None
    assert layer.padding_mode == "replicate"


@pytest.mark.parametrize(
    ("code", "padding_mode"),
    [("z", "zeros"), ("r", "reflect"), ("e", "replicate"), ("c", "circular")],
)
def test_convolution_padding_mode_codes_land_on_backend_module(
    code: str,
    padding_mode: str,
) -> None:
    layer = build(
        f"C[4,k=3,p=1,m={code}]",
        input_shape=(3, 8, 8),
        output_dim=2,
    )[0]

    assert isinstance(layer, nn.Conv2d)
    assert layer.padding_mode == padding_mode


@pytest.mark.parametrize(
    ("padding", "expected"),
    [("0", (0, 0)), ("s", "same"), ("v", "valid")],
)
def test_convolution_padding_values_land_on_backend_module(
    padding: str,
    expected: tuple[int, int] | str,
) -> None:
    layer = build(
        f"C[4,k=3,p={padding}]",
        input_shape=(3, 8, 8),
        output_dim=2,
    )[0]

    assert isinstance(layer, nn.Conv2d)
    assert layer.padding == expected


def test_max_pool_new_arguments_land_on_backend_module() -> None:
    layer = build(
        "Pm[k=3:2,s=2:1,p=1:0,d=2:1,c=T]",
        input_shape=(3, 12, 14),
        output_dim=2,
    )[0]

    assert isinstance(layer, nn.MaxPool2d)
    assert layer.kernel_size == (3, 2)
    assert layer.stride == (2, 1)
    assert layer.padding == (1, 0)
    assert layer.dilation == (2, 1)
    assert layer.ceil_mode is True


@pytest.mark.parametrize(
    ("shape", "layer_type"),
    [
        ((3, 8, 8), nn.AvgPool2d),
        ((3, 8, 8, 8), nn.AvgPool3d),
    ],
)
def test_average_pool_divisor_override_lands_on_supported_families(
    shape: tuple[int, ...],
    layer_type: type[nn.Module],
) -> None:
    layer = build(
        "Pa[k=2,c=T,u=F,v=3]",
        input_shape=shape,
        output_dim=2,
    )[0]

    assert isinstance(layer, layer_type)
    assert cast(bool, layer.ceil_mode) is True
    assert cast(bool, layer.count_include_pad) is False
    assert layer.divisor_override == 3


def test_average_pool_divisor_override_rejects_avg_pool_1d() -> None:
    message = (
        "Argument 'v' for 'AvgPool1d' does not support rank 2; "
        "supported ranks are [3, 4]"
    )

    with pytest.raises(ArgumentError, match=re.escape(message)):
        build("Pa[k=2,v=3]", input_shape=(3, 8), output_dim=2)


@pytest.mark.parametrize(
    ("nnstring", "expected_stride"),
    [("Pm[k=3]", 3), ("Pa[k=3]", (3,))],
)
def test_pooling_stride_defaults_to_kernel_size(
    nnstring: str, expected_stride: int | tuple[int, ...]
) -> None:
    layer = build(nnstring, input_shape=(4, 12), output_dim=2)[0]

    assert layer.stride == expected_stride


def test_convolution_resolves_output_symbol() -> None:
    layer = build("C[o,k=3]", input_shape=(4, 12), output_dim=6)[0]

    assert isinstance(layer, nn.Conv1d)
    assert layer.out_channels == 6


@pytest.mark.parametrize(("input_channels", "output_channels"), [(3, 6), (5, 10)])
def test_convolution_scales_original_input_channels(
    input_channels: int,
    output_channels: int,
) -> None:
    layer = build(
        "C[c*2,k=3]",
        input_shape=(input_channels, 12),
        output_dim=2,
    )[0]

    assert isinstance(layer, nn.Conv1d)
    assert layer.in_channels == input_channels
    assert layer.out_channels == output_channels


def test_adaptive_pool_requires_positional_target() -> None:
    with pytest.raises(ParseError, match="Missing required arguments"):
        build("Pqa", input_shape=(4, 12), output_dim=2)


def test_d_symbol_builds_after_flattening_shaped_input() -> None:
    layer = build("FL[d]", input_shape=(4, 12), output_dim=2)[1]

    assert isinstance(layer, nn.Linear)
    assert layer.in_features == 48
    assert layer.out_features == 48


@pytest.mark.parametrize("key", ["k", "s", "p", "d", "g"])
def test_convolution_geometry_rejects_expressions(key: str) -> None:
    with pytest.raises(ArgumentError, match=rf"Invalid named argument '{key}=c\*2'"):
        build(
            f"C[4,k=3,{key}=c*2]",
            input_shape=(4, 12),
            output_dim=2,
        )


@pytest.mark.parametrize(
    ("nnstring", "argument"),
    [
        ("C[4,k=3,p=s:1]", "p=s:1"),
        ("C[4,k=3,p=1:v]", "p=1:v"),
        ("C[4,k=3,p=x]", "p=x"),
        ("C[4,k=3,m=x]", "m=x"),
    ],
)
def test_convolution_padding_codes_reject_invalid_forms(
    nnstring: str,
    argument: str,
) -> None:
    with pytest.raises(
        ArgumentError,
        match=rf"Invalid named argument '{re.escape(argument)}'",
    ):
        build(nnstring, input_shape=(3, 8, 8), output_dim=2)


def test_describe_uses_rank_resolved_family_names() -> None:
    description = describe(
        "C[4,k=3,p=1]BPm[k=2]DsPqa[1]F",
        input_shape=(2, 8, 8),
        output_dim=2,
    )

    assert description.splitlines() == [
        "Conv2d(2, 4) [kernel_size=3, padding=1]",
        "BatchNorm2d(4)",
        "MaxPool2d [kernel_size=2]",
        "Dropout2d",
        "AdaptiveAvgPool2d(1)",
        "Flatten",
    ]
