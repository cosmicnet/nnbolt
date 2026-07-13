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
