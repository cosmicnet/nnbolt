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

PerDimensionValue: TypeAlias = tuple[int | None, ...]
ArgumentValue: TypeAlias = bool | int | float | str | None | PerDimensionValue
ParsedComponent: TypeAlias = dict[str, str | dict[str, str]]
Shape: TypeAlias = tuple[int, ...]
SymbolBindings: TypeAlias = dict[str, int]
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
    symbols: SymbolBindings,
    input_rank: int,
    *,
    position_offset: int,
) -> tuple[tuple[ArgumentValue, ...], dict[str, ArgumentValue]]:
    """Parse one component's argument string into constructor arguments.

    Parameters
    ----------
    component : dict
        Parsed component, optionally carrying an argument string.
    metadata : dict
        Effective metadata for the component.
    symbols : dict[str, int]
        Original-input and requested-output symbol bindings.
    input_rank : int
        Rank of the original model input.
    position_offset : int
        Constructor position of the first written argument, for error text.

    Returns
    -------
    tuple[tuple, dict]
        Positional and named constructor arguments.
    """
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
        symbols,
        input_rank=input_rank,
        position_offset=position_offset,
    )
    return tuple(args), kwargs


def _resolve_linear(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    symbols: SymbolBindings,
    input_rank: int,
) -> ResolvedArguments:
    """Resolve a linear transition on a rank-1 running shape.

    Parameters
    ----------
    component : dict
        Parsed component supplying the declared output width.
    metadata : dict
        Effective metadata for the component.
    shape : tuple[int, ...]
        Running sample shape entering the component.
    symbols : dict[str, int]
        Original-input and requested-output symbol bindings.
    input_rank : int
        Rank of the original model input.

    Returns
    -------
    tuple
        Constructor arguments and the new rank-1 running shape.

    Raises
    ------
    ArgumentError
        If the running shape is not rank 1.
    """
    component_type = cast(str, component["type"])
    if len(shape) != 1:
        raise ArgumentError(
            f"Component '{component_type}' requires a rank-1 running shape; "
            f"received rank {len(shape)}."
        )

    args, kwargs = _component_arguments(
        component,
        metadata,
        symbols,
        input_rank,
        position_offset=1,
    )
    out_features = cast(int, args[0])
    return (shape[0], *args), kwargs, (out_features,)


def _resolve_size_from_shape(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    symbols: SymbolBindings,
    input_rank: int,
) -> ResolvedArguments:
    """Resolve a component that reads its size from the running shape.

    Parameters
    ----------
    component : dict
        Parsed component, optionally carrying named arguments.
    metadata : dict
        Effective metadata for the component.
    shape : tuple[int, ...]
        Running sample shape entering the component.
    symbols : dict[str, int]
        Original-input and requested-output symbol bindings.
    input_rank : int
        Rank of the original model input.

    Returns
    -------
    tuple
        Constructor arguments and the unchanged running shape.
    """
    args, kwargs = _component_arguments(
        component,
        metadata,
        symbols,
        input_rank,
        position_offset=1,
    )
    # The first number in a sample shape is its feature or channel count.
    # BatchNorm needs that number as `num_features` but leaves the shape unchanged.
    return (shape[0], *args), kwargs, shape


def _resolve_preserve(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    symbols: SymbolBindings,
    input_rank: int,
) -> ResolvedArguments:
    """Resolve a shape-preserving component.

    Parameters
    ----------
    component : dict
        Parsed component, optionally carrying named arguments.
    metadata : dict
        Effective metadata for the component.
    shape : tuple[int, ...]
        Running sample shape entering the component.
    symbols : dict[str, int]
        Original-input and requested-output symbol bindings.
    input_rank : int
        Rank of the original model input.

    Returns
    -------
    tuple
        Constructor arguments and the unchanged running shape.
    """
    args, kwargs = _component_arguments(
        component,
        metadata,
        symbols,
        input_rank,
        position_offset=0,
    )
    return args, kwargs, shape


def _require_spatial_rank(metadata: ComponentMetadata, shape: Shape) -> None:
    """Require a running shape with at least one spatial dimension.

    Parameters
    ----------
    metadata : dict
        Effective metadata for the component, used in the error message.
    shape : tuple[int, ...]
        Running sample shape entering the component.

    Raises
    ------
    ArgumentError
        If the running shape has no dimension beyond channels.
    """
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
) -> ArgumentValue:
    """Return a named argument's written value or its metadata default.

    Parameters
    ----------
    metadata : dict
        Effective metadata for the component.
    kwargs : dict
        Named constructor arguments written in the string.
    constructor_name : str
        Backend constructor keyword to resolve.

    Returns
    -------
    bool, int, float, str, None, or tuple[int or None, ...]
        Written value, declared default, or linked default.
    """
    if constructor_name in kwargs:
        return kwargs[constructor_name]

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
    return cast(ArgumentValue, argument_metadata["default"])


def _broadcast_spatial_value(
    value: ArgumentValue,
    metadata: ComponentMetadata,
    argument_name: str,
    spatial_rank: int,
) -> tuple[int | None, ...]:
    """Broadcast a scalar spatial value or validate a per-dimension tuple.

    Parameters
    ----------
    value : bool, int, float, str, None, or tuple[int or None, ...]
        Resolved scalar or per-dimension constructor value.
    metadata : dict
        Effective metadata for the component, used in the error message.
    argument_name : str
        Backend constructor keyword identifying the value.
    spatial_rank : int
        Number of spatial dimensions entering the component.

    Returns
    -------
    tuple[int or None, ...]
        One resolved value per spatial dimension.

    Raises
    ------
    ArgumentError
        If a per-dimension value count differs from the spatial rank.
    """
    if isinstance(value, tuple):
        if len(value) != spatial_rank:
            raise ArgumentError(
                f"Per-dimension value for '{metadata['name']}' argument "
                f"'{argument_name}' has {len(value)} values; spatial rank is "
                f"{spatial_rank}."
            )
        return value
    return (cast(int | None, value),) * spatial_rank


def _spatial_argument_values(
    metadata: ComponentMetadata,
    kwargs: dict[str, ArgumentValue],
    constructor_name: str,
    spatial_rank: int,
) -> tuple[int, ...]:
    """Resolve one numeric spatial argument to a value for every dimension.

    Parameters
    ----------
    metadata : dict
        Effective metadata carrying written-value defaults.
    kwargs : dict
        Named constructor arguments written in the architecture string.
    constructor_name : str
        Backend constructor keyword to resolve.
    spatial_rank : int
        Number of spatial dimensions entering the component.

    Returns
    -------
    tuple[int, ...]
        Integer value for every spatial dimension.

    Raises
    ------
    ArgumentError
        If a per-dimension value count differs from the spatial rank.
    """
    value = _named_argument_value(metadata, kwargs, constructor_name)
    return cast(
        tuple[int, ...],
        _broadcast_spatial_value(value, metadata, constructor_name, spatial_rank),
    )


def _spatial_shape(
    metadata: ComponentMetadata,
    shape: Shape,
    kwargs: dict[str, ArgumentValue],
) -> Shape:
    """Apply the sliding-window arithmetic to every spatial dimension.

    Parameters
    ----------
    metadata : dict
        Effective metadata for the component, supplying argument defaults.
    shape : tuple[int, ...]
        Running sample shape entering the component.
    kwargs : dict
        Named constructor arguments written in the string.

    Returns
    -------
    tuple[int, ...]
        New spatial dimensions, excluding the channel dimension.

    Raises
    ------
    ArgumentError
        If any computed spatial dimension falls below 1.
    """
    spatial_rank = len(shape) - 1
    # Scalar geometry values apply to every axis after the leading channel
    # dimension; per-dimension values were already validated against the
    # spatial rank, so from here each axis has exactly one value of each kind.
    kernel_sizes = _spatial_argument_values(
        metadata, kwargs, "kernel_size", spatial_rank
    )
    strides = _spatial_argument_values(metadata, kwargs, "stride", spatial_rank)
    # Not every sliding-window component declares dilation (average pooling has
    # none in the backend), so resolve it only where the metadata defines it.
    has_dilation = any(
        argument_metadata["key"] == "dilation"
        for argument_metadata in metadata["arg"]["named"].values()
    )
    dilations = (
        _spatial_argument_values(metadata, kwargs, "dilation", spatial_rank)
        if has_dilation
        else (1,) * spatial_rank
    )
    padding_value = _named_argument_value(metadata, kwargs, "padding")
    if isinstance(padding_value, str):
        # String paddings are whole-argument strategies, not amounts: "same"
        # means the backend derives padding so output equals input (only
        # defined for stride 1), and "valid" means no padding at all.
        if padding_value == "same":
            if any(stride != 1 for stride in strides):
                raise ArgumentError(
                    f"Component '{metadata['name']}' padding='same' requires "
                    f"stride 1 in every spatial dimension; received {strides}."
                )
            return shape[1:]
        paddings = (0,) * spatial_rank
    else:
        paddings = cast(
            tuple[int, ...],
            _broadcast_spatial_value(
                padding_value,
                metadata,
                "padding",
                spatial_rank,
            ),
        )
    ceil_mode = cast(bool, kwargs.get("ceil_mode", False))
    spatial_dimensions = []
    for dimension, (size, kernel_size, stride, padding, dilation) in enumerate(
        zip(
            shape[1:],
            kernel_sizes,
            strides,
            paddings,
            dilations,
            strict=True,
        ),
        start=1,
    ):
        # A dilated kernel spans dilation * (kernel_size - 1) + 1 input
        # positions, so the numerator counts the window start positions on the
        # padded axis. Dividing by stride keeps every stride-th start.
        numerator = size + 2 * padding - dilation * (kernel_size - 1) - 1
        if ceil_mode:
            # -(-n // s) is ceiling division in integers. The backend then
            # drops a final window that would start entirely inside the right
            # padding — without this adjustment the count is one too high at
            # exact boundaries (see the grammar's ceil-mode example).
            output_size = -(-numerator // stride) + 1
            if (output_size - 1) * stride >= size + padding:
                output_size -= 1
        else:
            # Floor division matches the backend for all floor-mode components.
            output_size = numerator // stride + 1
        if output_size < 1:
            dilation_detail = f", dilation={dilation}" if dilation != 1 else ""
            ceil_mode_detail = ", ceil_mode=True" if ceil_mode else ""
            raise ArgumentError(
                f"Component '{metadata['name']}' collapses spatial dimension "
                f"{dimension}: input={size}, kernel_size={kernel_size}, "
                f"stride={stride}, padding={padding}{dilation_detail}"
                f"{ceil_mode_detail} gives output={output_size}."
            )
        spatial_dimensions.append(output_size)
    return tuple(spatial_dimensions)


def _resolve_convolution(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    symbols: SymbolBindings,
    input_rank: int,
) -> ResolvedArguments:
    """Resolve a convolution: new channel count, sliding-window spatial dims.

    Parameters
    ----------
    component : dict
        Parsed component supplying the declared output channels.
    metadata : dict
        Effective metadata for the component.
    shape : tuple[int, ...]
        Running sample shape entering the component.
    symbols : dict[str, int]
        Original-input and requested-output symbol bindings.
    input_rank : int
        Rank of the original model input.

    Returns
    -------
    tuple
        Constructor arguments and the new running shape.

    Raises
    ------
    ArgumentError
        If the running shape has no spatial dimension or one collapses.
    """
    _require_spatial_rank(metadata, shape)
    args, kwargs = _component_arguments(
        component,
        metadata,
        symbols,
        input_rank,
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
    symbols: SymbolBindings,
    input_rank: int,
) -> ResolvedArguments:
    """Resolve ordinary pooling: sliding-window spatial dims, channels kept.

    Parameters
    ----------
    component : dict
        Parsed component, optionally carrying named arguments.
    metadata : dict
        Effective metadata for the component.
    shape : tuple[int, ...]
        Running sample shape entering the component.
    symbols : dict[str, int]
        Original-input and requested-output symbol bindings.
    input_rank : int
        Rank of the original model input.

    Returns
    -------
    tuple
        Constructor arguments and the new running shape.

    Raises
    ------
    ArgumentError
        If the running shape has no spatial dimension or one collapses.
    """
    _require_spatial_rank(metadata, shape)
    args, kwargs = _component_arguments(
        component,
        metadata,
        symbols,
        input_rank,
        position_offset=0,
    )
    # Pooling transforms only spatial axes; the leading channel count passes
    # through unchanged.
    return args, kwargs, (shape[0], *_spatial_shape(metadata, shape, kwargs))


def _resolve_adaptive_pool(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    symbols: SymbolBindings,
    input_rank: int,
) -> ResolvedArguments:
    """Resolve adaptive pooling to scalar or per-dimension targets.

    Parameters
    ----------
    component : dict
        Parsed component supplying the target size value.
    metadata : dict
        Effective metadata for the component.
    shape : tuple[int, ...]
        Running sample shape entering the component.
    symbols : dict[str, int]
        Original-input and requested-output symbol bindings.
    input_rank : int
        Rank of the original model input.

    Returns
    -------
    tuple
        Constructor arguments and the new running shape, with kept
        dimensions carried over from the running shape.

    Raises
    ------
    ArgumentError
        If the running shape has no spatial dimension or a per-dimension
        target count differs from the spatial rank.
    """
    _require_spatial_rank(metadata, shape)
    args, kwargs = _component_arguments(
        component,
        metadata,
        symbols,
        input_rank,
        position_offset=0,
    )
    output_size = args[0]
    spatial_rank = len(shape) - 1
    output_sizes = _broadcast_spatial_value(
        output_size,
        metadata,
        "output_size",
        spatial_rank,
    )
    if output_size is None:
        args = (output_sizes, *args[1:])

    spatial_shape = tuple(
        current_size if target_size is None else target_size
        for current_size, target_size in zip(shape[1:], output_sizes, strict=True)
    )
    return args, kwargs, (shape[0], *spatial_shape)


def _resolve_flatten(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    symbols: SymbolBindings,
    input_rank: int,
) -> ResolvedArguments:
    """Resolve a flatten: the running shape becomes its own product.

    Parameters
    ----------
    component : dict
        Parsed component; flatten takes no arguments.
    metadata : dict
        Effective metadata for the component.
    shape : tuple[int, ...]
        Running sample shape entering the component.
    symbols : dict[str, int]
        Original-input and requested-output symbol bindings.
    input_rank : int
        Rank of the original model input.

    Returns
    -------
    tuple
        Constructor arguments and the rank-1 running shape.
    """
    args, kwargs = _component_arguments(
        component,
        metadata,
        symbols,
        input_rank,
        position_offset=0,
    )
    # Running shapes describe one sample and already omit the batch dimension,
    # so their full product matches Flatten(start_dim=1).
    return args, kwargs, (prod(shape),)


def _resolve_spatial_preserve(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    symbols: SymbolBindings,
    input_rank: int,
) -> ResolvedArguments:
    """Resolve a shape-preserving component that requires spatial rank.

    Parameters
    ----------
    component : dict
        Parsed component, optionally carrying named arguments.
    metadata : dict
        Effective metadata for the component.
    shape : tuple[int, ...]
        Running sample shape entering the component.
    symbols : dict[str, int]
        Original-input and requested-output symbol bindings.
    input_rank : int
        Rank of the original model input.

    Returns
    -------
    tuple
        Constructor arguments and the unchanged running shape.

    Raises
    ------
    ArgumentError
        If the running shape has no spatial dimension.
    """
    # Spatial dropout preserves dimensions like ordinary dropout, but its
    # separate rule enforces the spatial-rank contract before sharing that logic.
    _require_spatial_rank(metadata, shape)
    return _resolve_preserve(component, metadata, shape, symbols, input_rank)


ShapeRule: TypeAlias = Callable[
    [ParsedComponent, ComponentMetadata, Shape, SymbolBindings, int],
    ResolvedArguments,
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
    """Resolve a component's torch attribute and display names for a rank.

    Parameters
    ----------
    metadata : dict
        Effective metadata carrying a torch name or a rank-keyed mapping.
    rank : int
        Rank of the running shape entering the component.

    Returns
    -------
    tuple[str, str]
        Torch attribute name and human-facing display name.

    Raises
    ------
    ArgumentError
        If a rank-keyed family does not support the entering rank.
    """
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


def _validate_argument_ranks(
    metadata: ComponentMetadata,
    kwargs: dict[str, ArgumentValue],
    rank: int,
    display_name: str,
) -> None:
    """Require written named arguments to support the resolved family rank.

    Parameters
    ----------
    metadata : dict
        Effective metadata carrying named-argument rank availability.
    kwargs : dict
        Named constructor arguments written in the architecture string.
    rank : int
        Rank of the running shape entering the component.
    display_name : str
        Resolved backend family name used in the error message.

    Raises
    ------
    ArgumentError
        If a written argument does not support the resolved family rank.
    """
    for notation_name, argument_metadata in (
        metadata.get("arg", {}).get("named", {}).items()
    ):
        supported_ranks = argument_metadata.get("supported_ranks")
        backend_name = argument_metadata["key"]
        if (
            supported_ranks is not None
            and backend_name in kwargs
            and rank not in supported_ranks
        ):
            raise ArgumentError(
                f"Argument '{notation_name}' for '{display_name}' does not "
                f"support rank {rank}; supported ranks are "
                f"{list(supported_ranks)}."
            )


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


def _input_symbols(input_shape: Shape, output_width: int) -> SymbolBindings:
    """Bind notation symbols to the original input and requested output.

    Parameters
    ----------
    input_shape : tuple[int, ...]
        Shape of one input sample, excluding its batch dimension.
    output_width : int
        Width bound to the ``o`` notation symbol.

    Returns
    -------
    dict[str, int]
        Bindings for ``d``, ``o``, and — when the rank provides them —
        ``c`` and ``s1`` through ``s3``.
    """
    symbols = {"d": prod(input_shape), "o": output_width}
    if len(input_shape) >= 2:
        symbols["c"] = input_shape[0]
    for dimension, size in enumerate(input_shape[1:4], start=1):
        symbols[f"s{dimension}"] = size
    return symbols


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
    input_rank = len(input_shape)
    # Symbols remain bound to the original sample shape while each component
    # updates the independent running shape.
    symbols = _input_symbols(input_shape, output_width)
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
            symbols,
            input_rank,
        )
        torch_name, display_name = _resolved_names(
            metadata,
            len(component_input_shape),
        )
        _validate_argument_ranks(
            metadata,
            kwargs,
            len(component_input_shape),
            display_name,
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
