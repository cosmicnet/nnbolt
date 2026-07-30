"""Verify canonical NNBOLT models against hand-written PyTorch equivalents."""

from collections.abc import Callable

import pytest
import torch
import torch.nn as nn

from nnbolt import build


def _linear_output_model() -> nn.Sequential:
    return nn.Sequential(nn.Linear(10, 1))


def _linear_hidden_model() -> nn.Sequential:
    return nn.Sequential(nn.Linear(10, 64), nn.ReLU(), nn.Linear(64, 1))


def _image_model() -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(64, 128),
        nn.ReLU(),
        nn.Dropout(p=0.5),
        nn.Linear(128, 10),
    )


def _sequence_model() -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(8, 16, kernel_size=3),
        nn.BatchNorm1d(16),
        nn.ReLU(),
        nn.MaxPool1d(kernel_size=2),
        nn.Flatten(),
        nn.Linear(16 * 31, 4),
    )


def _volumetric_model() -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(2, 8, kernel_size=3, padding=1),
        nn.BatchNorm3d(8),
        nn.ReLU(),
        nn.AdaptiveAvgPool3d(2),
        nn.Flatten(),
        nn.Linear(8 * 2 * 2 * 2, 3),
    )


def _rectangular_convolution_model() -> nn.Sequential:
    """Build the hand-written rectangular-convolution reference.

    Returns
    -------
    nn.Sequential
        Reference model using tuple-valued convolution geometry.
    """
    return nn.Sequential(
        nn.Conv2d(3, 4, kernel_size=(3, 5), padding=(1, 2)),
    )


def _convolution_bias_pair_model() -> nn.Sequential:
    """Build the hand-written convolution-bias reference.

    Returns
    -------
    nn.Sequential
        Reference model containing biased and unbiased convolutions.
    """
    return nn.Sequential(
        nn.Conv2d(3, 4, kernel_size=1, bias=True),
        nn.Conv2d(4, 5, kernel_size=1, bias=False),
    )


def _reflect_convolution_model() -> nn.Sequential:
    """Build the hand-written reflect-padded convolution reference.

    Returns
    -------
    nn.Sequential
        Reference model using reflect padding.
    """
    return nn.Sequential(
        nn.Conv2d(3, 4, kernel_size=3, padding=1, padding_mode="reflect"),
    )


def _max_pool_options_model() -> nn.Sequential:
    """Build the hand-written max-pooling options reference.

    Returns
    -------
    nn.Sequential
        Reference model using dilation, ceil mode, and tuple geometry.
    """
    return nn.Sequential(
        nn.MaxPool2d(
            kernel_size=(3, 2),
            stride=(2, 2),
            padding=(1, 0),
            dilation=(2, 1),
            ceil_mode=True,
        ),
    )


def _average_pool_options_model() -> nn.Sequential:
    """Build the hand-written average-pooling options reference.

    Returns
    -------
    nn.Sequential
        Reference model using every average-pooling option.
    """
    return nn.Sequential(
        nn.AvgPool2d(
            kernel_size=(2, 3),
            stride=(2, 2),
            padding=(0, 1),
            ceil_mode=True,
            count_include_pad=False,
            divisor_override=3,
        ),
    )


@pytest.mark.parametrize(
    (
        "nnstring",
        "input_dimensions",
        "output_width",
        "expected_factory",
        "sample_shape",
        "expected_output_shape",
    ),
    [
        ("L[o]", 10, 1, _linear_output_model, (10,), (2, 1)),
        ("L[64]AreL[o]", 10, 1, _linear_hidden_model, (10,), (2, 1)),
        (
            "C[32,k=3,p=1]BAreC[32,k=3,p=1]BArePm[k=2]"
            "C[64,k=3,p=1]BArePqa[1]FL[128]AreD[p=0.5]L[o]",
            (3, 32, 32),
            10,
            _image_model,
            (3, 32, 32),
            (2, 10),
        ),
        (
            "C[16,k=3]BArePm[k=2]FL[o]",
            (8, 64),
            4,
            _sequence_model,
            (8, 64),
            (2, 4),
        ),
        (
            "C[8,k=3,p=1]BArePqa[2]FL[o]",
            (2, 8, 8, 8),
            3,
            _volumetric_model,
            (2, 8, 8, 8),
            (2, 3),
        ),
        (
            "C[4,k=3:5,p=1:2]",
            (3, 8, 10),
            2,
            _rectangular_convolution_model,
            (3, 8, 10),
            (2, 4, 8, 10),
        ),
        (
            "C[4,k=1,b=T]C[5,k=1,b=F]",
            (3, 8, 10),
            2,
            _convolution_bias_pair_model,
            (3, 8, 10),
            (2, 5, 8, 10),
        ),
        (
            "C[4,k=3,p=1,m=r]",
            (3, 8, 10),
            2,
            _reflect_convolution_model,
            (3, 8, 10),
            (2, 4, 8, 10),
        ),
        (
            "Pm[k=3:2,s=2:2,p=1:0,d=2:1,c=T]",
            (3, 9, 10),
            2,
            _max_pool_options_model,
            (3, 9, 10),
            (2, 3, 4, 5),
        ),
        (
            "Pa[k=2:3,s=2:2,p=0:1,c=T,u=F,v=3]",
            (3, 5, 8),
            2,
            _average_pool_options_model,
            (3, 5, 8),
            (2, 3, 3, 5),
        ),
    ],
)
def test_canonical_model_matches_hand_written_pytorch(
    nnstring: str,
    input_dimensions: int | tuple[int, ...],
    output_width: int,
    expected_factory: Callable[[], nn.Sequential],
    sample_shape: tuple[int, ...],
    expected_output_shape: tuple[int, ...],
) -> None:
    torch.manual_seed(0)
    if isinstance(input_dimensions, int):
        model = build(
            nnstring,
            input_dim=input_dimensions,
            output_dim=output_width,
        )
    else:
        model = build(
            nnstring,
            input_shape=input_dimensions,
            output_dim=output_width,
        )
    torch.manual_seed(0)
    expected_model = expected_factory()

    assert [type(layer) for layer in model] == [type(layer) for layer in expected_model]
    assert sum(parameter.numel() for parameter in model.parameters()) == sum(
        parameter.numel() for parameter in expected_model.parameters()
    )

    dummy_input = torch.ones((2, *sample_shape))
    assert model(dummy_input).shape == expected_output_shape
