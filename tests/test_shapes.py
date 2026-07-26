"""Verify metadata-driven constructor and shape resolution."""

import pytest

from nnbolt import ArgumentError, bolt_meta, parse_component
from nnbolt.shapes import resolve_components


def test_resolves_rank_one_linear_chain() -> None:
    components = list(resolve_components(parse_component("L[d*2]AreL[o]"), (4,), 2))

    assert [component.args for component in components] == [(4, 8), (), (8, 2)]
    assert [component.input_shape for component in components] == [(4,), (8,), (8,)]
    assert [component.output_shape for component in components] == [(8,), (8,), (2,)]


def test_size_and_preserving_rules_keep_running_shape() -> None:
    components = list(
        resolve_components(parse_component("B[e=0.001]D[p=0.2]Are"), (3, 5), 2)
    )

    assert components[0].args == (3,)
    assert components[0].kwargs == {"eps": 0.001}
    assert [component.output_shape for component in components] == [
        (3, 5),
        (3, 5),
        (3, 5),
    ]


@pytest.mark.parametrize("shape", [(3, 5), (3, 5, 7)])
def test_preserving_rules_carry_higher_rank_shapes(shape: tuple[int, ...]) -> None:
    components = list(resolve_components(parse_component("DAta"), shape, 2))

    assert all(component.input_shape == shape for component in components)
    assert all(component.output_shape == shape for component in components)


@pytest.mark.parametrize("shape", [(3, 5), (3, 5, 7)])
def test_linear_rejects_higher_rank_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(
        ArgumentError,
        match=(
            rf"Component 'L' requires a rank-1 running shape; "
            rf"received rank {len(shape)}"
        ),
    ):
        list(resolve_components(parse_component("L[4]"), shape, 2))


def test_shaped_input_d_expression_resolves_after_flatten() -> None:
    components = list(resolve_components(parse_component("FL[d*2]"), (3, 5), 2))

    assert components[1].args == (15, 30)
    assert components[1].output_shape == (30,)


def test_resolver_rejects_empty_input_shape() -> None:
    with pytest.raises(ArgumentError, match="Input shape must contain"):
        list(resolve_components(parse_component("D"), (), 2))


@pytest.mark.parametrize("input_shape", [(0,), (-5,), (3, 0, 8)])
def test_resolver_rejects_nonpositive_input_dimensions(
    input_shape: tuple[int, ...],
) -> None:
    with pytest.raises(ArgumentError, match="only positive sizes"):
        list(resolve_components(parse_component("D"), input_shape, 2))


@pytest.mark.parametrize("output_width", [0, -3])
def test_resolver_rejects_nonpositive_output_width(output_width: int) -> None:
    with pytest.raises(ArgumentError, match="Output width must be at least 1"):
        list(resolve_components(parse_component("D"), (4,), output_width))


def test_resolver_rejects_unknown_metadata_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(bolt_meta["D"], "shape_rule", "unknown")

    with pytest.raises(ArgumentError, match="Unknown shape rule 'unknown'"):
        list(resolve_components(parse_component("D"), (3,), 2))


@pytest.mark.parametrize(
    ("nnstring", "shape", "expected_shape"),
    [
        ("C[5,k=3,s=2,p=1]", (3, 11, 13), (5, 6, 7)),
        ("Pm[k=3,s=2,p=1]", (4, 11, 13), (4, 6, 7)),
        ("Pa[k=3,s=2,p=1]", (4, 11, 13), (4, 6, 7)),
        ("Pm[k=3]", (4, 10, 11), (4, 3, 3)),
        ("Pqa[2]", (4, 10, 11), (4, 2, 2)),
    ],
)
def test_spatial_rules_propagate_shapes(
    nnstring: str,
    shape: tuple[int, ...],
    expected_shape: tuple[int, ...],
) -> None:
    component = next(resolve_components(parse_component(nnstring), shape, 2))

    assert component.output_shape == expected_shape


@pytest.mark.parametrize(
    ("nnstring", "expected_shape"),
    [
        ("C[5,k=3,d=2]", (5, 7, 9)),
        ("C[5,k=3:5,s=2:1,p=1:0,d=2:1]", (5, 5, 9)),
    ],
)
def test_convolution_dilation_propagates_spatial_shape(
    nnstring: str,
    expected_shape: tuple[int, ...],
) -> None:
    component = next(resolve_components(parse_component(nnstring), (3, 11, 13), 2))

    assert component.output_shape == expected_shape


@pytest.mark.parametrize(
    ("ceil_mode", "expected_size"),
    [("F", 2), ("T", 3)],
)
def test_pool_ceil_mode_selects_floor_or_ceiling(
    ceil_mode: str,
    expected_size: int,
) -> None:
    component = next(
        resolve_components(
            parse_component(f"Pm[k=2,s=2,c={ceil_mode}]"),
            (3, 5),
            2,
        )
    )

    assert component.output_shape == (3, expected_size)


@pytest.mark.parametrize("pool", ["Pm", "Pa"])
def test_pool_ceil_mode_drops_window_starting_in_right_padding(pool: str) -> None:
    component = next(
        resolve_components(
            parse_component(f"{pool}[k=2,s=2,p=1,c=T]"),
            (3, 5),
            2,
        )
    )

    assert component.output_shape == (3, 3)


def test_dilated_max_pool_ceil_mode_propagates_shape() -> None:
    component = next(
        resolve_components(
            parse_component("Pm[k=3,s=2,d=2,c=T]"),
            (3, 8),
            2,
        )
    )

    assert component.output_shape == (3, 3)


def test_same_padding_preserves_every_spatial_dimension() -> None:
    component = next(
        resolve_components(
            parse_component("C[4,k=3:5,d=2:1,p=s]"),
            (3, 11, 13),
            2,
        )
    )

    assert component.output_shape == (4, 11, 13)


def test_valid_padding_matches_explicit_zero_padding() -> None:
    components = [
        next(
            resolve_components(
                parse_component(nnstring),
                (3, 11, 13),
                2,
            )
        )
        for nnstring in ("C[4,k=3,p=v]", "C[4,k=3,p=0]")
    ]

    assert components[0].output_shape == components[1].output_shape == (4, 9, 11)


def test_convolution_resolves_constructor_arguments() -> None:
    component = next(
        resolve_components(
            parse_component("C[6,k=3,s=2,p=1,g=2]"),
            (4, 12),
            2,
        )
    )

    assert component.args == (4, 6)
    assert component.kwargs == {
        "kernel_size": 3,
        "stride": 2,
        "padding": 1,
        "groups": 2,
    }
    assert component.output_shape == (6, 6)


@pytest.mark.parametrize(
    ("shape", "expected_shape"),
    [
        ((7,), (7,)),
        ((2, 3), (6,)),
        ((2, 3, 4), (24,)),
        ((2, 3, 4, 5), (120,)),
    ],
)
def test_flatten_collapses_every_rank(
    shape: tuple[int, ...], expected_shape: tuple[int, ...]
) -> None:
    component = next(resolve_components(parse_component("F"), shape, 2))

    assert component.args == ()
    assert component.kwargs == {}
    assert component.output_shape == expected_shape


def test_spatial_arithmetic_rejects_dimension_collapse() -> None:
    message = (
        "Convolution' collapses spatial dimension 1: input=2, kernel_size=3, "
        "stride=1, padding=0 gives output=0"
    )
    with pytest.raises(ArgumentError, match=message):
        list(resolve_components(parse_component("C[4,k=3]"), (3, 2, 5), 2))


def test_dilation_contribution_can_collapse_spatial_dimension() -> None:
    message = (
        "Convolution' collapses spatial dimension 1: input=4, kernel_size=3, "
        "stride=1, padding=0, dilation=2 gives output=0"
    )

    with pytest.raises(ArgumentError, match=message):
        list(resolve_components(parse_component("C[4,k=3,d=2]"), (3, 4), 2))


@pytest.mark.parametrize(
    ("nnstring", "argument_name"),
    [
        ("C[4,k=3:3:3]", "kernel_size"),
        ("C[4,k=3,s=1:1:1]", "stride"),
        ("C[4,k=3,p=0:0:0]", "padding"),
        ("C[4,k=3,d=1:1:1]", "dilation"),
        ("Pm[k=2:2:2]", "kernel_size"),
        ("Pm[k=2,s=1:1:1]", "stride"),
        ("Pm[k=2,p=0:0:0]", "padding"),
        ("Pm[k=2,d=1:1:1]", "dilation"),
        ("Pa[k=2:2:2]", "kernel_size"),
        ("Pa[k=2,s=1:1:1]", "stride"),
        ("Pa[k=2,p=0:0:0]", "padding"),
    ],
)
def test_geometry_value_count_matches_spatial_rank(
    nnstring: str,
    argument_name: str,
) -> None:
    message = rf"argument '{argument_name}' has 3 values; spatial rank is 2"

    with pytest.raises(ArgumentError, match=message):
        list(resolve_components(parse_component(nnstring), (3, 8, 9), 2))


@pytest.mark.parametrize("stride", ["2", "1:2"])
def test_same_padding_requires_unit_stride(stride: str) -> None:
    with pytest.raises(ArgumentError, match="padding='same' requires stride 1"):
        list(
            resolve_components(
                parse_component(f"C[4,k=3,p=s,s={stride}]"),
                (3, 8, 9),
                2,
            )
        )


@pytest.mark.parametrize("nnstring", ["C[4]", "Pm", "Pa"])
def test_spatial_components_require_kernel_size(nnstring: str) -> None:
    with pytest.raises(ArgumentError, match="required named argument 'k'"):
        list(resolve_components(parse_component(nnstring), (3, 8), 2))


@pytest.mark.parametrize(
    "nnstring",
    ["C[4,k=3]", "Pm[k=2]", "Pa[k=2]", "Pqa[2]", "Ds"],
)
def test_spatial_components_reject_rank_one(nnstring: str) -> None:
    with pytest.raises(ArgumentError, match="requires a spatial shape"):
        list(resolve_components(parse_component(nnstring), (8,), 2))


def test_rank_keyed_family_rejects_unsupported_high_rank() -> None:
    with pytest.raises(ArgumentError, match=r"does not support rank 5"):
        list(resolve_components(parse_component("B"), (2, 3, 4, 5, 6), 2))


@pytest.mark.parametrize(
    ("nnstring", "expected_width"),
    [("FL[d]", 12), ("FL[d*2]", 24)],
)
def test_d_symbol_uses_original_shaped_input_after_flattening(
    nnstring: str,
    expected_width: int,
) -> None:
    components = list(resolve_components(parse_component(nnstring), (3, 4), 2))

    assert components[1].args == (12, expected_width)
    assert components[1].output_shape == (expected_width,)


@pytest.mark.parametrize(
    ("nnstring", "shape", "symbol", "minimum_rank"),
    [
        ("L[c]", (8,), "c", 2),
        ("L[s1]", (8,), "s1", 2),
        ("FL[s2]", (3, 8), "s2", 3),
        ("FL[s3]", (3, 8, 9), "s3", 4),
    ],
)
def test_unavailable_input_symbols_report_required_rank(
    nnstring: str,
    shape: tuple[int, ...],
    symbol: str,
    minimum_rank: int,
) -> None:
    message = f"Symbol '{symbol}' requires input rank {minimum_rank} or greater"

    with pytest.raises(ArgumentError, match=message):
        list(resolve_components(parse_component(nnstring), shape, 2))


@pytest.mark.parametrize(
    ("nnstring", "shape", "value_count", "spatial_rank"),
    [
        ("Pqa[4:2]", (3, 8), 2, 1),
        ("Pqa[4:2:1]", (3, 8, 9), 3, 2),
        ("Pqa[4:2]", (3, 8, 9, 10), 2, 3),
    ],
)
def test_per_dimension_target_count_matches_spatial_rank(
    nnstring: str,
    shape: tuple[int, ...],
    value_count: int,
    spatial_rank: int,
) -> None:
    message = rf"has {value_count} values; spatial rank is {spatial_rank}"

    with pytest.raises(ArgumentError, match=message):
        list(resolve_components(parse_component(nnstring), shape, 2))


@pytest.mark.parametrize(
    ("nnstring", "expected_args", "expected_shape"),
    [
        ("Pqa[4:2]", ((4, 2),), (3, 4, 2)),
        # Keep-code targets resolve to their concrete running sizes because
        # the 1d adaptive backends reject None markers.
        ("Pqa[4:n]", ((4, 20),), (3, 4, 20)),
        ("Pqa[s1/2:n]", ((8, 20),), (3, 8, 20)),
        ("Pqa[n]", ((16, 20),), (3, 16, 20)),
    ],
)
def test_adaptive_pool_resolves_per_dimension_targets(
    nnstring: str,
    expected_args: tuple[object, ...],
    expected_shape: tuple[int, ...],
) -> None:
    component = next(resolve_components(parse_component(nnstring), (3, 16, 20), 2))

    assert component.args == expected_args
    assert component.output_shape == expected_shape
