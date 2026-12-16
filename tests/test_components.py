"""Verify complete single-tensor component construction and validation."""

from collections.abc import Callable

import pytest
import torch
import torch.nn as nn
from conftest import require_norm_bias, require_rms_norm

from nnbolt import ArgumentError, BuildError, bolt_meta, build


@pytest.fixture(autouse=True)
def _seed_torch() -> None:
    """Seed torch before each component test."""
    torch.manual_seed(0)


@pytest.mark.parametrize(
    ("nnstring", "shape", "layer_type"),
    [
        ("T[4,k=3]", (2, 8), nn.ConvTranspose1d),
        ("T[4,k=3]", (2, 8, 9), nn.ConvTranspose2d),
        ("T[4,k=3]", (2, 6, 7, 8), nn.ConvTranspose3d),
        ("Nin", (4, 8), nn.InstanceNorm1d),
        ("Nin", (4, 8, 9), nn.InstanceNorm2d),
        ("Nin", (4, 6, 7, 8), nn.InstanceNorm3d),
        ("Pqm[2]", (3, 8), nn.AdaptiveMaxPool1d),
        ("Pqm[2]", (3, 8, 9), nn.AdaptiveMaxPool2d),
        ("Pqm[2]", (3, 6, 7, 8), nn.AdaptiveMaxPool3d),
        ("Pp[2.0,k=2]", (3, 8), nn.LPPool1d),
        ("Pp[2.0,k=2]", (3, 8, 9), nn.LPPool2d),
        ("Pp[2.0,k=2]", (3, 6, 7, 8), nn.LPPool3d),
        ("Pf[k=2,t=3:4]", (3, 6, 7), nn.FractionalMaxPool2d),
        ("Pf[k=2,t=3:4:5]", (3, 6, 7, 8), nn.FractionalMaxPool3d),
    ],
)
def test_rank_selected_component_families_build(
    nnstring: str,
    shape: tuple[int, ...],
    layer_type: type[nn.Module],
) -> None:
    assert isinstance(build(nnstring, input_shape=shape, output_dim=2)[0], layer_type)


@pytest.mark.parametrize(
    ("code", "spatial_rank", "layer_type"),
    [
        (code, spatial_rank, layer_type)
        for code, layer_types in (
            ("z", (nn.ZeroPad1d, nn.ZeroPad2d, nn.ZeroPad3d)),
            ("r", (nn.ReflectionPad1d, nn.ReflectionPad2d, nn.ReflectionPad3d)),
            ("e", (nn.ReplicationPad1d, nn.ReplicationPad2d, nn.ReplicationPad3d)),
            ("c", (nn.CircularPad1d, nn.CircularPad2d, nn.CircularPad3d)),
            ("f", (nn.ConstantPad1d, nn.ConstantPad2d, nn.ConstantPad3d)),
        )
        for spatial_rank, layer_type in enumerate(layer_types, start=1)
    ],
)
def test_padding_families_build_for_every_spatial_rank(
    code: str,
    spatial_rank: int,
    layer_type: type[nn.Module],
) -> None:
    nnstring = f"Z{code}[1" + (",v=-0.5" if code == "f" else "") + "]"
    shape = (3, *((6,) * spatial_rank))
    assert isinstance(build(nnstring, input_shape=shape, output_dim=2)[0], layer_type)


def _transposed_convolution_model() -> nn.Sequential:
    """Build the hand-written transposed-convolution reference.

    Returns
    -------
    nn.Sequential
        Reference model containing complete transposed-convolution geometry.
    """
    return nn.Sequential(
        nn.ConvTranspose2d(
            2,
            4,
            kernel_size=(3, 5),
            stride=(2, 1),
            padding=(1, 2),
            output_padding=(1, 0),
            groups=2,
            bias=False,
            dilation=(1, 2),
        )
    )


def _normalization_model() -> nn.Sequential:
    """Build the hand-written normalization-family reference.

    Returns
    -------
    nn.Sequential
        Reference model covering the added normalization classes.
    """
    return nn.Sequential(
        nn.LayerNorm((4, 5), eps=0.001, elementwise_affine=True, bias=False),
        nn.GroupNorm(1, 3, eps=0.002, affine=True, bias=False),
        nn.InstanceNorm2d(
            3,
            eps=0.003,
            momentum=0.2,
            affine=True,
            track_running_stats=True,
            bias=False,
        ),
        nn.LocalResponseNorm(3, alpha=0.0002, beta=0.5, k=2.0),
        nn.RMSNorm((5,), eps=0.004, elementwise_affine=False),
    )


@pytest.mark.parametrize(
    (
        "nnstring",
        "input_dimensions",
        "expected_factory",
        "sample_shape",
        "expected_output_shape",
    ),
    [
        (
            "T[4,k=3:5,s=2:1,p=1:2,u=1:0,d=1:2,g=2,b=F]",
            (2, 5, 8),
            _transposed_convolution_model,
            (2, 5, 8),
            (2, 4, 10, 12),
        ),
        (
            "Nla[2,e=0.001,a=T,b=F]Ngr[1,e=0.002,a=T,b=F]"
            "Nin[e=0.003,m=0.2,a=T,t=T,b=F]"
            "Nlo[3,a=0.0002,b=0.5,k=2.0]Nrm[e=0.004,a=F]",
            (3, 4, 5),
            _normalization_model,
            (3, 4, 5),
            (2, 3, 4, 5),
        ),
    ],
)
def test_parameterized_families_match_hand_written_pytorch(
    nnstring: str,
    input_dimensions: tuple[int, ...],
    expected_factory: Callable[[], nn.Sequential],
    sample_shape: tuple[int, ...],
    expected_output_shape: tuple[int, ...],
) -> None:
    """Compare the built model with a hand-written PyTorch reference.

    Parameters
    ----------
    nnstring : str
        Architecture to build.
    input_dimensions : tuple of int
        Sample dimensions used for shape propagation.
    expected_factory : callable
        Construct the reference model.
    sample_shape : tuple of int
        Shape of each sample in the forward pass.
    expected_output_shape : tuple of int
        Expected output dimensions including the batch axis.
    """
    require_rms_norm(nnstring)
    require_norm_bias(nnstring)
    model = build(nnstring, input_shape=input_dimensions, output_dim=2)
    expected_model = expected_factory()

    assert [type(layer) for layer in model] == [type(layer) for layer in expected_model]
    assert sum(parameter.numel() for parameter in model.parameters()) == sum(
        parameter.numel() for parameter in expected_model.parameters()
    )
    assert model(torch.ones((2, *sample_shape))).shape == expected_output_shape


@pytest.mark.parametrize(
    ("nnstring", "shape", "expected_shape", "expected_factory"),
    [
        ("U[2.0]", (3, 4, 5), (2, 3, 8, 10), lambda: nn.Upsample(scale_factor=2.0)),
        (
            "U[z=6:7,m=b,a=F]",
            (3, 4, 5),
            (2, 3, 6, 7),
            lambda: nn.Upsample(size=(6, 7), mode="bilinear", align_corners=False),
        ),
        (
            "U[2.0,m=l,a=F]",
            (3, 4),
            (2, 3, 8),
            lambda: nn.Upsample(
                scale_factor=2.0,
                mode="linear",
                align_corners=False,
            ),
        ),
        (
            "U[2.0,m=c,a=F]",
            (3, 4, 5),
            (2, 3, 8, 10),
            lambda: nn.Upsample(
                scale_factor=2.0,
                mode="bicubic",
                align_corners=False,
            ),
        ),
        (
            "U[2.0,m=t,a=F]",
            (3, 4, 5, 6),
            (2, 3, 8, 10, 12),
            lambda: nn.Upsample(
                scale_factor=2.0,
                mode="trilinear",
                align_corners=False,
            ),
        ),
        ("Up[2]", (8, 4, 5), (2, 2, 8, 10), lambda: nn.PixelShuffle(2)),
        ("Uu[2]", (2, 8, 10), (2, 8, 4, 5), lambda: nn.PixelUnshuffle(2)),
        ("Agl[d=1]", (4, 6), (2, 4, 3), lambda: nn.GLU(dim=2)),
        (
            "Ath[t=0.0,v=-1.0,i=F]",
            (4, 6),
            (2, 4, 6),
            lambda: nn.Threshold(0.0, -1.0, inplace=False),
        ),
        ("Asmi[d=0]", (4, 6), (2, 4, 6), lambda: nn.Softmin(dim=1)),
        ("Asx", (4, 6, 7), (2, 4, 6, 7), nn.Softmax2d),
        (
            "Da[p=0.2,i=F]",
            (4, 6),
            (2, 4, 6),
            lambda: nn.AlphaDropout(p=0.2, inplace=False),
        ),
        (
            "Das[p=0.2,i=F]",
            (4, 6),
            (2, 4, 6),
            lambda: nn.FeatureAlphaDropout(p=0.2, inplace=False),
        ),
        ("Pqm[2:3]", (3, 6, 7), (2, 3, 2, 3), lambda: nn.AdaptiveMaxPool2d((2, 3))),
        (
            "Pp[2.0,k=2,s=2,c=T]",
            (3, 6, 7),
            (2, 3, 3, 4),
            lambda: nn.LPPool2d(2.0, 2, stride=2, ceil_mode=True),
        ),
        (
            "Pf[k=2,r=0.5:0.5]",
            (3, 6, 8),
            (2, 3, 3, 4),
            lambda: nn.FractionalMaxPool2d(2, output_ratio=(0.5, 0.5)),
        ),
        ("Zz[1:2]", (3, 6, 7), (2, 3, 8, 11), lambda: nn.ZeroPad2d((2, 2, 1, 1))),
        (
            "Zr[1:1:2:2]",
            (3, 6, 7),
            (2, 3, 8, 11),
            lambda: nn.ReflectionPad2d((2, 2, 1, 1)),
        ),
        ("Ze[1]", (3, 6, 7), (2, 3, 8, 9), lambda: nn.ReplicationPad2d((1, 1, 1, 1))),
        ("Zc[1]", (3, 6, 7), (2, 3, 8, 9), lambda: nn.CircularPad2d((1, 1, 1, 1))),
        (
            "Zf[1,v=-0.5]",
            (3, 6, 7),
            (2, 3, 8, 9),
            lambda: nn.ConstantPad2d((1, 1, 1, 1), -0.5),
        ),
        ("S[3]", (6, 4), (2, 6, 4), lambda: nn.ChannelShuffle(3)),
        (
            "Ku[k=2,d=2,p=1,s=2]",
            (3, 5, 5),
            (2, 12, 9),
            lambda: nn.Unfold(2, dilation=2, padding=1, stride=2),
        ),
        (
            "Kf[z=5:5,k=2,d=2,p=1,s=2]",
            (12, 9),
            (2, 3, 5, 5),
            lambda: nn.Fold((5, 5), 2, dilation=2, padding=1, stride=2),
        ),
        ("I", (3, 4), (2, 3, 4), nn.Identity),
        ("F[1]", (2, 3, 4), (2, 2, 12), lambda: nn.Flatten(start_dim=2)),
        ("F[1,2]", (2, 3, 4), (2, 2, 12), lambda: nn.Flatten(2, 3)),
        ("Fu[1,2:2]", (3, 4), (2, 3, 2, 2), lambda: nn.Unflatten(2, (2, 2))),
        ("Pqa[n]", (3, 8), (2, 3, 8), lambda: nn.AdaptiveAvgPool1d(8)),
        ("Pqm[n]", (3, 8), (2, 3, 8), lambda: nn.AdaptiveMaxPool1d(8)),
        ("Pqa[3:n]", (2, 6, 7), (2, 2, 3, 7), lambda: nn.AdaptiveAvgPool2d((3, 7))),
        (
            "Fu[0,2:2:2:2]",
            (16,),
            (2, 2, 2, 2, 2),
            lambda: nn.Unflatten(1, (2, 2, 2, 2)),
        ),
        (
            "Pf[k=2,t=4]",
            (1, 6, 6, 6),
            (2, 1, 4, 4, 4),
            lambda: nn.FractionalMaxPool3d(2, output_size=(4, 4, 4)),
        ),
        ("Pm[k=2,p=1]", (3, 8, 8), (2, 3, 5, 5), lambda: nn.MaxPool2d(2, padding=1)),
        ("Zc[6]", (2, 6, 6), (2, 2, 18, 18), lambda: nn.CircularPad2d((6, 6, 6, 6))),
        (
            "C[8,k=3,g=2]",
            (4, 8, 8),
            (2, 8, 6, 6),
            lambda: nn.Conv2d(4, 8, 3, groups=2),
        ),
        (
            "U[2]",
            (2, 2, 2, 2),
            (2, 2, 4, 4, 4),
            lambda: nn.Upsample(scale_factor=2),
        ),
        (
            "U[2.:3.]",
            (3, 4, 5),
            (2, 3, 8, 15),
            lambda: nn.Upsample(scale_factor=(2.0, 3.0)),
        ),
        ("U[2]", (3, 4, 5), (2, 3, 8, 10), lambda: nn.Upsample(scale_factor=2)),
        ("Pp[2,k=2]", (3, 6, 7), (2, 3, 3, 3), lambda: nn.LPPool2d(2, 2)),
    ],
)
def test_shape_changing_families_forward(
    nnstring: str,
    shape: tuple[int, ...],
    expected_shape: tuple[int, ...],
    expected_factory: Callable[[], nn.Module],
) -> None:
    model = build(nnstring, input_shape=shape, output_dim=2)
    expected = expected_factory()

    assert type(model[0]) is type(expected)
    assert sum(parameter.numel() for parameter in model.parameters()) == sum(
        parameter.numel() for parameter in expected.parameters()
    )
    assert model(torch.ones((2, *shape))).shape == expected_shape
    assert expected(torch.ones((2, *shape))).shape == expected_shape


def test_embedding_matches_hand_written_module_and_integer_forward() -> None:
    model = build(
        "E[d,v=20,i=0,x=3.0,n=1.0,q=T,s=F]",
        input_shape=(5,),
        output_dim=2,
    )
    expected = nn.Embedding(
        20,
        5,
        padding_idx=0,
        max_norm=3.0,
        norm_type=1.0,
        scale_grad_by_freq=True,
        sparse=False,
    )

    assert isinstance(model[0], nn.Embedding)
    assert sum(parameter.numel() for parameter in model.parameters()) == sum(
        parameter.numel() for parameter in expected.parameters()
    )
    assert model(torch.ones((2, 5), dtype=torch.long)).shape == (2, 5, 5)


@pytest.mark.parametrize("padding_index", ["10", "12", "-11"])
def test_embedding_rejects_out_of_vocabulary_padding_index(
    padding_index: str,
) -> None:
    with pytest.raises(ArgumentError, match="outside the vocabulary bounds"):
        build(
            f"E[8,v=10,i={padding_index}]",
            input_shape=(5,),
            output_dim=2,
        )


def test_embedding_accepts_boundary_negative_padding_index() -> None:
    model = build("E[8,v=10,i=-10]", input_shape=(5,), output_dim=2)

    assert model(torch.ones((2, 5), dtype=torch.long)).shape == (2, 5, 8)


def test_sync_batch_norm_forwards_without_distributed_setup() -> None:
    model = build(
        "Bs[e=0.001,m=0.2,a=T,t=T]",
        input_shape=(4, 3, 3),
        output_dim=2,
    )
    expected = nn.SyncBatchNorm(
        4,
        eps=0.001,
        momentum=0.2,
        affine=True,
        track_running_stats=True,
    )

    assert type(model[0]) is type(expected)
    assert sum(parameter.numel() for parameter in model.parameters()) == sum(
        parameter.numel() for parameter in expected.parameters()
    )
    assert model(torch.ones((2, 4, 3, 3))).shape == (2, 4, 3, 3)


def test_group_norm_accepts_rank_one_samples() -> None:
    model = build("Ngr[2]", input_shape=(4,), output_dim=2)

    assert model(torch.ones((2, 4))).shape == (2, 4)


@pytest.mark.parametrize("nnstring", ["Asm[d=0]", "Alm[d=0]", "Asmi[d=0]"])
def test_sample_dimension_zero_skips_the_batch_axis(nnstring: str) -> None:
    assert build(nnstring, input_shape=(4, 5), output_dim=2)[0].dim == 1


@pytest.mark.parametrize(
    ("nnstring", "shape", "attributes"),
    [
        (
            "T[4,k=3:5,s=2:1,p=1:2,u=1:0,d=1:2,g=2,b=F]",
            (2, 5, 8),
            {
                "kernel_size": (3, 5),
                "stride": (2, 1),
                "padding": (1, 2),
                "output_padding": (1, 0),
                "dilation": (1, 2),
                "groups": 2,
                "bias": None,
            },
        ),
        ("U[2.0]", (3, 4, 5), {"scale_factor": 2.0, "mode": "nearest"}),
        (
            "U[z=6:7,m=b,a=F]",
            (3, 4, 5),
            {"size": (6, 7), "mode": "bilinear", "align_corners": False},
        ),
        (
            "Nla[2,e=0.001,a=F,b=F]",
            (3, 4, 5),
            {
                "normalized_shape": (4, 5),
                "eps": 0.001,
                "elementwise_affine": False,
                "bias": None,
            },
        ),
        (
            "Ngr[3,e=0.002,a=F,b=F]",
            (6, 4, 5),
            {
                "num_groups": 3,
                "num_channels": 6,
                "eps": 0.002,
                "affine": False,
                "bias": None,
            },
        ),
        (
            "Nin[e=0.003,m=0.2,a=T,t=T,b=F]",
            (6, 4, 5),
            {
                "num_features": 6,
                "eps": 0.003,
                "momentum": 0.2,
                "affine": True,
                "track_running_stats": True,
                "bias": None,
            },
        ),
        (
            "Nlo[3,a=0.0002,b=0.5,k=2.0]",
            (6, 4),
            {"size": 3, "alpha": 0.0002, "beta": 0.5, "k": 2.0},
        ),
        (
            "Nrm[2,e=0.004,a=F]",
            (3, 4, 5),
            {
                "normalized_shape": (4, 5),
                "eps": 0.004,
                "elementwise_affine": False,
            },
        ),
        (
            "E[5,v=20,i=0,x=3.0,n=1.0,q=T,s=F]",
            (5,),
            {
                "num_embeddings": 20,
                "embedding_dim": 5,
                "padding_idx": 0,
                "max_norm": 3.0,
                "norm_type": 1.0,
                "scale_grad_by_freq": True,
                "sparse": False,
            },
        ),
        ("Agl[d=1]", (4, 6), {"dim": 2}),
        (
            "Ath[t=0.5,v=-1.0,i=T]",
            (4, 6),
            {"threshold": 0.5, "value": -1.0, "inplace": True},
        ),
        ("Asmi[d=0]", (4, 6), {"dim": 1}),
        ("Da[p=0.2,i=T]", (4, 6), {"p": 0.2, "inplace": True}),
        ("Das[p=0.3,i=F]", (4, 6), {"p": 0.3, "inplace": False}),
        ("Pqm[2:3]", (3, 6, 7), {"output_size": (2, 3)}),
        (
            "Pp[2.0,k=2:3,s=2:1,c=T]",
            (3, 6, 7),
            {
                "norm_type": 2.0,
                "kernel_size": (2, 3),
                "stride": (2, 1),
                "ceil_mode": True,
            },
        ),
        (
            "Pf[k=2,t=3:4]",
            (3, 6, 7),
            {"kernel_size": (2, 2), "output_size": (3, 4)},
        ),
        (
            "Zf[1:1:2:2,v=-0.5]",
            (3, 6, 7),
            {"padding": (2, 2, 1, 1), "value": -0.5},
        ),
        ("S[3]", (6, 4), {"groups": 3}),
        (
            "Ku[k=2,d=2,p=1,s=2]",
            (3, 5, 5),
            {"kernel_size": 2, "dilation": 2, "padding": 1, "stride": 2},
        ),
        (
            "Kf[z=5:5,k=2,d=2,p=1,s=2]",
            (12, 9),
            {
                "output_size": (5, 5),
                "kernel_size": 2,
                "dilation": 2,
                "padding": 1,
                "stride": 2,
            },
        ),
        ("F[1,2]", (2, 3, 4), {"start_dim": 2, "end_dim": 3}),
        ("Fu[1,2:2]", (3, 4), {"dim": 2, "unflattened_size": (2, 2)}),
    ],
)
def test_arguments_land_on_backend_modules(
    nnstring: str,
    shape: tuple[int, ...],
    attributes: dict[str, object],
) -> None:
    """Check that the backend layer receives the specified arguments.

    Parameters
    ----------
    nnstring : str
        Architecture to build.
    shape : tuple of int
        Input dimensions of one sample.
    attributes : dict of str to object
        Expected layer attributes and their values.
    """
    require_rms_norm(nnstring)
    require_norm_bias(nnstring)
    layer = build(nnstring, input_shape=shape, output_dim=2)[0]

    for attribute, expected in attributes.items():
        assert getattr(layer, attribute) == expected


@pytest.mark.parametrize(
    ("nnstring", "shape", "message"),
    [
        ("L[d*c]", 8, "requires input rank 2"),
        ("T[4,k=3,s=1,u=1]", (2, 5), "output_padding"),
        ("T[4,k=1,p=3]", (2, 2), "collapses spatial dimension"),
        ("U", (3, 4), "exactly one"),
        ("U[2.0]", (3,), "requires a spatial shape"),
        ("U[2.0,z=4]", (3, 4), "exactly one"),
        ("U[0.0]", (3, 4), "at least 1"),
        ("U[2.0,m=b]", (3, 4), "requires sample rank 3"),
        ("U[2.0,a=T]", (3, 4), "invalid with mode='nearest'"),
        ("Up[2]", (6, 4, 5), "channels divisible"),
        ("Up[2]", (8, 4), "does not support rank 2"),
        ("Uu[3]", (2, 8, 9), "spatial dimensions divisible"),
        ("Nla[0]", (3, 4), "between 1 and sample rank"),
        ("Nla[3]", (3, 4), "between 1 and sample rank"),
        ("Nrm[-1]", (3, 4), "between 1 and sample rank"),
        ("Nrm[3]", (3, 4), "between 1 and sample rank"),
        ("Ngr[4]", (6, 5), "channels divisible"),
        ("Nlo[3]", (4,), "requires a spatial shape"),
        ("E[4,v=10]", (5,), "only as the first"),
        ("Agl[d=0]", (5, 4), "even size"),
        ("Agl[d=2]", (4, 6), "outside the sample-rank bounds"),
        ("Agl[d=-3]", (4, 6), "outside the sample-rank bounds"),
        ("Asm[d=2]", (4, 6), "outside the sample-rank bounds"),
        ("Alm[d=-3]", (4, 6), "outside the sample-rank bounds"),
        ("Asmi[d=2]", (4, 6), "outside the sample-rank bounds"),
        ("Asx", (4, 6), "does not support rank 2"),
        ("Das", (4,), "requires a spatial shape"),
        ("Pf[k=2]", (3, 6, 7), "exactly one"),
        ("Pf[k=2,t=3:4,r=0.5]", (3, 6, 7), "exactly one"),
        ("Pf[k=4,t=4:4]", (3, 6, 7), "does not fit"),
        ("Pf[k=1,r=0.5]", (3, 1, 2), "targets must be at least 1"),
        ("Pf[k=2,t=2]", (3, 6), "does not support rank 2"),
        ("Zr[6]", (3, 6, 7), "must be smaller"),
        ("Zz[1:2:3]", (3, 6, 7), "requires 1, 2, or 4"),
        ("Zz[1]", (3,), "does not support rank 1"),
        ("S[4]", (6, 5), "channels divisible"),
        ("S[2]", (6,), "requires a spatial shape"),
        ("Ku[k=2]", (3, 5), "does not support rank 2"),
        ("Kf[z=4:5,k=2]", (11, 12), "not divisible by kernel product"),
        ("Kf[z=4:5,k=2]", (12, 11), "expects 12 blocks"),
        ("Kf[z=4:5,k=2]", (12, 3, 4), "does not support rank 3"),
        ("F[3]", (2, 3, 4), "outside the sample-rank bounds"),
        ("F[-4]", (2, 3, 4), "outside the sample-rank bounds"),
        ("F[2,0]", (2, 3, 4), "must not follow"),
        ("Fu[2,2:2]", (3, 4), "outside the sample-rank bounds"),
        ("Fu[-3,2:2]", (3, 4), "outside the sample-rank bounds"),
        ("Fu[1,3]", (3, 4), "target product"),
        ("C[9,k=3,g=2]", (4, 8, 8), "output channels divisible"),
        ("C[8,k=3,g=3]", (4, 8, 8), "input channels divisible"),
        ("T[8,k=2,g=3]", (3, 8), "output channels divisible"),
        ("T[6,k=2,g=2]", (3, 8), "input channels divisible"),
        ("C[4,k=3:3:3:3]", (3, 8, 9), "at most 3"),
        ("Zz[1:2:3]", (3, 6), "requires 1 or 2"),
        ("Pm[k=2,p=2]", (3, 8, 8), "at most half"),
        ("Pa[k=1,s=1,p=1]", (1, 4), "at most half"),
        ("Pa[k=1:1:3,p=0:0:1]", (1, 4, 4, 2), "at least the kernel size"),
        ("Pp[2.0,k=1:1:3,c=T]", (1, 4, 4, 2), "at least the kernel size"),
        ("Pf[k=2,t=5]", (1, 6, 6, 6), "does not fit"),
        ("Zc[7]", (2, 6, 6), "must not exceed"),
        ("Zc[1:1:2:7]", (2, 6, 6), "must not exceed"),
        ("Zz[1:2:3:4:5:6:7]", (3, 6, 6), "at most 6"),
        ("U[2]", (2, 2, 2, 2, 2), "supports sample ranks 2 through 4"),
        ("Nin", (3, 1), "more than one spatial element"),
        ("Nin", (2, 1, 1), "more than one spatial element"),
        ("L[d/100]", (64,), "sizes must be at least 1"),
        ("C[s1/9,k=2]", (3, 8, 8), "sizes must be at least 1"),
        ("Pqa[s1/8:n]", (3, 6, 7), "sizes must be at least 1"),
    ],
)
def test_component_validations_raise_argument_error(
    nnstring: str,
    shape: int | tuple[int, ...],
    message: str,
) -> None:
    architecture = f"I{nnstring}" if nnstring.startswith("E") else nnstring
    with pytest.raises(ArgumentError, match=message):
        if isinstance(shape, int):
            build(architecture, input_dim=shape, output_dim=2)
        else:
            build(architecture, input_shape=shape, output_dim=2)


def test_backend_keyword_version_fallback_wraps_only_unexpected_keywords(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class UnexpectedKeyword(nn.Module):
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            super().__init__()
            raise TypeError("got an unexpected keyword argument 'bias'")

    monkeypatch.setattr(nn, "LayerNorm", UnexpectedKeyword)
    with pytest.raises(BuildError, match="argument requires a newer torch"):
        build("Nla[b=F]", input_shape=(3, 4), output_dim=2)


def test_backend_non_keyword_type_error_is_not_reclassified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class OtherTypeError(nn.Module):
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            super().__init__()
            raise TypeError("different constructor failure")

    monkeypatch.setattr(nn, "LayerNorm", OtherTypeError)
    with pytest.raises(TypeError, match="different constructor failure"):
        build("Nla", input_shape=(3, 4), output_dim=2)


def test_rms_norm_declares_its_backend_floor() -> None:
    assert bolt_meta["N"]["enum"]["rm"]["min_torch"] == "2.4"
