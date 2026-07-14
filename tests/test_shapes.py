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


def test_scale_expression_rejects_non_rank_one_shape() -> None:
    with pytest.raises(
        ArgumentError,
        match="Scale expressions require a rank-1 running shape",
    ):
        list(resolve_components(parse_component("L[d*2]"), (3, 5), 2))


def test_resolver_rejects_empty_input_shape() -> None:
    with pytest.raises(ArgumentError, match="Input shape must contain"):
        list(resolve_components(parse_component("D"), (), 2))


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
        ("Pq[2]", (4, 10, 11), (4, 2, 2)),
    ],
)
def test_spatial_rules_propagate_shapes(
    nnstring: str,
    shape: tuple[int, ...],
    expected_shape: tuple[int, ...],
) -> None:
    component = next(resolve_components(parse_component(nnstring), shape, 2))

    assert component.output_shape == expected_shape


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


@pytest.mark.parametrize("nnstring", ["C[4]", "Pm", "Pa"])
def test_spatial_components_require_kernel_size(nnstring: str) -> None:
    with pytest.raises(ArgumentError, match="required named argument 'k'"):
        list(resolve_components(parse_component(nnstring), (3, 8), 2))


@pytest.mark.parametrize(
    "nnstring",
    ["C[4,k=3]", "Pm[k=2]", "Pa[k=2]", "Pq[2]", "Ds"],
)
def test_spatial_components_reject_rank_one(nnstring: str) -> None:
    with pytest.raises(ArgumentError, match="requires a spatial shape"):
        list(resolve_components(parse_component(nnstring), (8,), 2))


def test_rank_keyed_family_rejects_unsupported_high_rank() -> None:
    with pytest.raises(ArgumentError, match=r"does not support rank 5"):
        list(resolve_components(parse_component("B"), (2, 3, 4, 5, 6), 2))


@pytest.mark.parametrize("nnstring", ["FL[d]", "FL[d*2]"])
def test_d_symbol_remains_unavailable_after_flattening_shaped_input(
    nnstring: str,
) -> None:
    with pytest.raises(ArgumentError, match="symbol requires a rank-1 input"):
        list(resolve_components(parse_component(nnstring), (3, 4), 2))
