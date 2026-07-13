"""Resolve constructor arguments and shapes for parsed NNBOLT components.

ResolvedComponent
    Store one component's metadata, constructor arguments, and shape transition.
resolve_components
    Resolve constructor arguments while propagating a running shape.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, TypeAlias, cast

from .errors import ArgumentError
from .metadata import bolt_meta
from .parser import _parse_arg

__all__ = ["ResolvedComponent", "resolve_components"]

ArgumentValue: TypeAlias = bool | int | float | str
ParsedComponent: TypeAlias = dict[str, str | dict[str, str]]
Shape: TypeAlias = tuple[int, ...]
ComponentMetadata: TypeAlias = dict[str, Any]
ResolvedArguments: TypeAlias = tuple[
    tuple[ArgumentValue, ...],
    dict[str, ArgumentValue],
    Shape,
]


@dataclass(frozen=True)
class ResolvedComponent:
    """Store resolved constructor arguments and a component's shape transition."""

    metadata: ComponentMetadata
    args: tuple[ArgumentValue, ...]
    kwargs: dict[str, ArgumentValue]
    input_shape: Shape
    output_shape: Shape


def _component_arguments(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    input_width: int,
    output_width: int,
    *,
    position_offset: int,
) -> tuple[tuple[ArgumentValue, ...], dict[str, ArgumentValue]]:
    if "arg" not in component:
        return (), {}

    arg_string = cast(str, component["arg"])
    # Square brackets only delimit arguments written in NNBOLT; they do not set
    # their PyTorch positions. `L[128]` becomes `Linear(current_width, 128)`, so
    # 128 is PyTorch argument 1 when counting from zero. The offset makes
    # validation errors use that numbering.
    args, kwargs = _parse_arg(
        arg_string,
        metadata,
        input_width,
        output_width,
        position_offset=position_offset,
    )
    return tuple(args), kwargs


def _resolve_linear(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    input_width: int,
    output_width: int,
) -> ResolvedArguments:
    arg_string = cast(str, component["arg"])
    component_type = cast(str, component["type"])
    # `d*2` scales one width, so it is valid for `(64,)` but not for a shape such
    # as `(32, 28, 28)`. Check this first so the error identifies the scale
    # expression instead of reporting only that Linear requires one dimension.
    if len(shape) != 1 and "*" in arg_string.split(",", 1)[0]:
        raise ArgumentError(
            "Scale expressions require a rank-1 running shape; "
            f"received rank {len(shape)} for component '{component_type}'."
        )
    if len(shape) != 1:
        raise ArgumentError(
            f"Component '{component_type}' requires a rank-1 running shape; "
            f"received rank {len(shape)}."
        )

    args, kwargs = _component_arguments(
        component,
        metadata,
        input_width,
        output_width,
        position_offset=1,
    )
    out_features = cast(int, args[0])
    return (shape[0], *args), kwargs, (out_features,)


def _resolve_size_from_shape(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    input_width: int,
    output_width: int,
) -> ResolvedArguments:
    args, kwargs = _component_arguments(
        component,
        metadata,
        input_width,
        output_width,
        position_offset=1,
    )
    # The first number in a sample shape is its feature or channel count.
    # BatchNorm needs that number as `num_features` but leaves the shape unchanged.
    return (shape[0], *args), kwargs, shape


def _resolve_preserve(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    input_width: int,
    output_width: int,
) -> ResolvedArguments:
    args, kwargs = _component_arguments(
        component,
        metadata,
        input_width,
        output_width,
        position_offset=0,
    )
    return args, kwargs, shape


ShapeRule: TypeAlias = Callable[
    [ParsedComponent, ComponentMetadata, Shape, int, int], ResolvedArguments
]

# Each component names its shape behavior in metadata. This table connects that
# name to the code that applies it; Dropout and activations therefore share the
# same `preserve` implementation.
_SHAPE_RULES: dict[str, ShapeRule] = {
    "linear": _resolve_linear,
    "size_from_shape": _resolve_size_from_shape,
    "preserve": _resolve_preserve,
}


def resolve_components(
    components: list[ParsedComponent],
    input_shape: Shape,
    output_width: int,
) -> Iterator[ResolvedComponent]:
    """Resolve constructor arguments while propagating a running shape.

    Parameters
    ----------
    components : list[dict[str, str or dict[str, str]]]
        Components returned by :func:`nnbolt.parse_component`.
    input_shape : tuple[int, ...]
        Shape of one input sample, excluding its batch dimension.
    output_width : int
        Width bound to the ``o`` notation symbol.

    Yields
    ------
    ResolvedComponent
        Component metadata, resolved arguments, and input and output shapes.

    Raises
    ------
    ArgumentError
        If the input shape is empty, a shape rule is unknown, or a component
        cannot operate on the running shape.
    """
    if not input_shape:
        raise ArgumentError("Input shape must contain at least one dimension.")

    shape = input_shape
    # `d` always means the model's original input width. Keep it separate from
    # `shape`, which changes whenever a component changes the running dimensions.
    input_width = input_shape[0]
    for component in components:
        component_metadata = cast(
            ComponentMetadata, bolt_meta[cast(str, component["type"])]
        )
        # In `Are`, the top-level `A` metadata says how activations affect shape,
        # while the `re` metadata selects the concrete ReLU constructor.
        metadata = component_metadata
        if "enum" in component:
            metadata = component_metadata["enum"][cast(str, component["enum"])]

        rule_name = cast(str, component_metadata["shape_rule"])
        try:
            rule = _SHAPE_RULES[rule_name]
        except KeyError as error:
            raise ArgumentError(f"Unknown shape rule '{rule_name}'.") from error

        component_input_shape = shape
        args, kwargs, shape = rule(
            component,
            metadata,
            shape,
            input_width,
            output_width,
        )
        yield ResolvedComponent(
            metadata=metadata,
            args=args,
            kwargs=kwargs,
            input_shape=component_input_shape,
            output_shape=shape,
        )
