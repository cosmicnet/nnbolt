"""Resolve constructor arguments and shapes for parsed NNBOLT components.

ResolvedComponent
    Store one component's metadata, constructor arguments, and shape transition.
resolve_components
    Resolve constructor arguments while propagating a running shape.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from math import prod
from typing import Any, TypeAlias, cast

from .errors import ArgumentError
from .parser import _component_metadata, _parse_arg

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
    # Resolve these once so model building and description cannot select
    # different rank-specific layer families.
    torch_name: str
    display_name: str
    args: tuple[ArgumentValue, ...]
    kwargs: dict[str, ArgumentValue]
    input_shape: Shape
    output_shape: Shape


def _component_arguments(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    input_width: int | None,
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
    input_width: int | None,
    output_width: int,
) -> ResolvedArguments:
    arg_string = cast(str, component["arg"])
    component_type = cast(str, component["type"])
    # `d*2` scales one width, so it is valid for `(64,)` but not for a shape such
    # as `(32, 28, 28)`. Check this first so the error identifies the scale
    # expression instead of reporting only that Linear requires one dimension.
    first_argument = arg_string.split(",", 1)[0]
    if len(shape) != 1 and input_width is None and first_argument.startswith("d*"):
        raise ArgumentError(
            "Scale expressions require a rank-1 running shape; "
            "the 'd' symbol requires a rank-1 input shape; "
            f"received rank {len(shape)} for component '{component_type}'."
        )
    if len(shape) != 1 and input_width is None and first_argument == "d":
        raise ArgumentError("The 'd' symbol requires a rank-1 input shape.")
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
    input_width: int | None,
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
    input_width: int | None,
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


def _require_spatial_rank(metadata: ComponentMetadata, shape: Shape) -> None:
    # Sample shapes exclude the batch dimension, so rank 1 has only a feature or
    # channel axis. Spatial operations need at least one axis beyond channels.
    if len(shape) < 2:
        raise ArgumentError(
            f"Component '{metadata['name']}' requires a spatial shape of rank 2 "
            f"or greater; received rank {len(shape)}."
        )


def _named_argument_value(
    metadata: ComponentMetadata,
    kwargs: dict[str, ArgumentValue],
    constructor_name: str,
) -> int:
    if constructor_name in kwargs:
        return cast(int, kwargs[constructor_name])

    # Omitted values stay out of constructor kwargs so PyTorch applies its own
    # defaults. Shape arithmetic still resolves the matching metadata defaults.
    argument_metadata = next(
        item
        for item in metadata["arg"]["named"].values()
        if item["key"] == constructor_name
    )
    if "default_from" in argument_metadata:
        # Pooling declares stride in terms of kernel size. Following that link
        # here avoids any pooling-specific condition in the resolver.
        return _named_argument_value(
            metadata,
            kwargs,
            cast(str, argument_metadata["default_from"]),
        )
    return cast(int, argument_metadata["default"])


def _spatial_shape(
    metadata: ComponentMetadata,
    shape: Shape,
    kwargs: dict[str, ArgumentValue],
) -> Shape:
    kernel_size = _named_argument_value(metadata, kwargs, "kernel_size")
    stride = _named_argument_value(metadata, kwargs, "stride")
    padding = _named_argument_value(metadata, kwargs, "padding")
    spatial_dimensions = []
    # NNBOLT accepts scalar spatial arguments, so the same arithmetic applies to
    # every axis after the leading channel dimension. Integer division supplies
    # PyTorch's floor behavior for these dilation-free components.
    for dimension, size in enumerate(shape[1:], start=1):
        output_size = (size + 2 * padding - kernel_size) // stride + 1
        if output_size < 1:
            raise ArgumentError(
                f"Component '{metadata['name']}' collapses spatial dimension "
                f"{dimension}: input={size}, kernel_size={kernel_size}, "
                f"stride={stride}, padding={padding} gives output={output_size}."
            )
        spatial_dimensions.append(output_size)
    return tuple(spatial_dimensions)


def _resolve_convolution(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    input_width: int | None,
    output_width: int,
) -> ResolvedArguments:
    _require_spatial_rank(metadata, shape)
    args, kwargs = _component_arguments(
        component,
        metadata,
        input_width,
        output_width,
        position_offset=1,
    )
    spatial_shape = _spatial_shape(metadata, shape, kwargs)
    output_channels = cast(int, args[0])
    # The notation declares only output channels. The propagated leading
    # dimension supplies PyTorch's required input-channel constructor argument.
    return (shape[0], *args), kwargs, (output_channels, *spatial_shape)


def _resolve_pool(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    input_width: int | None,
    output_width: int,
) -> ResolvedArguments:
    _require_spatial_rank(metadata, shape)
    args, kwargs = _component_arguments(
        component,
        metadata,
        input_width,
        output_width,
        position_offset=0,
    )
    # Pooling transforms only spatial axes; the leading channel count passes
    # through unchanged.
    return args, kwargs, (shape[0], *_spatial_shape(metadata, shape, kwargs))


def _resolve_adaptive_pool(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    input_width: int | None,
    output_width: int,
) -> ResolvedArguments:
    _require_spatial_rank(metadata, shape)
    args, kwargs = _component_arguments(
        component,
        metadata,
        input_width,
        output_width,
        position_offset=0,
    )
    output_size = cast(int, args[0])
    # A scalar adaptive target applies to every spatial axis, while channels are
    # not part of the target shape.
    return args, kwargs, (shape[0], *((output_size,) * (len(shape) - 1)))


def _resolve_flatten(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    input_width: int | None,
    output_width: int,
) -> ResolvedArguments:
    args, kwargs = _component_arguments(
        component,
        metadata,
        input_width,
        output_width,
        position_offset=0,
    )
    # Running shapes describe one sample and already omit the batch dimension,
    # so their full product matches Flatten(start_dim=1).
    return args, kwargs, (prod(shape),)


def _resolve_spatial_preserve(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    input_width: int | None,
    output_width: int,
) -> ResolvedArguments:
    # Spatial dropout preserves dimensions like ordinary dropout, but its
    # separate rule enforces the spatial-rank contract before sharing that logic.
    _require_spatial_rank(metadata, shape)
    return _resolve_preserve(component, metadata, shape, input_width, output_width)


ShapeRule: TypeAlias = Callable[
    [ParsedComponent, ComponentMetadata, Shape, int | None, int], ResolvedArguments
]

# Metadata names a shape behavior rather than making the engine branch on
# component letters. Components with the same dimensional contract can therefore
# share one implementation, while enum metadata can select a different rule.
_SHAPE_RULES: dict[str, ShapeRule] = {
    "linear": _resolve_linear,
    "size_from_shape": _resolve_size_from_shape,
    "preserve": _resolve_preserve,
    "convolution": _resolve_convolution,
    "pool": _resolve_pool,
    "adaptive_pool": _resolve_adaptive_pool,
    "flatten": _resolve_flatten,
    "spatial_preserve": _resolve_spatial_preserve,
}


def _resolved_names(metadata: ComponentMetadata, rank: int) -> tuple[str, str]:
    torch_metadata = metadata["torch"]
    # A string names a rank-independent layer. A mapping deliberately limits a
    # family to its declared ranks instead of guessing a nearby torch class.
    if isinstance(torch_metadata, str):
        return torch_metadata, cast(str, metadata["name"])
    try:
        torch_name = cast(dict[int, str], torch_metadata)[rank]
    except KeyError as error:
        supported_ranks = sorted(cast(dict[int, str], torch_metadata))
        raise ArgumentError(
            f"Component '{metadata['name']}' does not support rank {rank}; "
            f"supported ranks are {supported_ranks}."
        ) from error
    # Rank-specific torch class names are also the clearest display names for
    # families such as Conv2d and BatchNorm3d.
    return torch_name, torch_name


def _normalize_input_shape(input_dimensions: int | Shape) -> Shape:
    """Normalize a scalar width or shaped input to a sample-shape tuple.

    Parameters
    ----------
    input_dimensions : int or tuple[int, ...]
        Scalar input width or shape excluding the batch dimension.

    Returns
    -------
    tuple[int, ...]
        Normalized sample shape.
    """
    if isinstance(input_dimensions, int):
        return (input_dimensions,)
    return input_dimensions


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
    # `d` means the original input width only for rank-1 model inputs. Keep that
    # binding separate from the shape changed by each component.
    input_width = input_shape[0] if len(input_shape) == 1 else None
    for component in components:
        # Enum metadata overrides letter-level fields while inheriting everything
        # it does not replace, keeping the resolution loop component-agnostic.
        metadata = cast(ComponentMetadata, _component_metadata(component))
        rule_name = cast(str, metadata["shape_rule"])
        try:
            rule = _SHAPE_RULES[rule_name]
        except KeyError as error:
            raise ArgumentError(f"Unknown shape rule '{rule_name}'.") from error

        # Rank-driven families are selected from the shape entering the layer,
        # before its rule updates the running shape for the next component.
        component_input_shape = shape
        args, kwargs, shape = rule(
            component,
            metadata,
            shape,
            input_width,
            output_width,
        )
        torch_name, display_name = _resolved_names(
            metadata,
            len(component_input_shape),
        )
        yield ResolvedComponent(
            metadata=metadata,
            torch_name=torch_name,
            display_name=display_name,
            args=args,
            kwargs=kwargs,
            input_shape=component_input_shape,
            output_shape=shape,
        )
