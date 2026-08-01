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
from .parser import (
    ParsedComponent,
    _ArgumentValue,
    _component_metadata,
    _parse_arg,
    _ParsedComponents,
)

__all__ = ["ResolvedComponent", "resolve_components"]

PerDimensionValue: TypeAlias = tuple[bool | int | float | str | None, ...]
ArgumentValue: TypeAlias = _ArgumentValue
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
    """Store resolved constructor arguments and a component's shape transition.

    Attributes
    ----------
    metadata : dict[str, Any]
        Effective metadata for the parsed component.
    torch_name : str
        Rank-resolved PyTorch class name.
    display_name : str
        Rank-resolved name used in descriptions and errors.
    args : tuple[ArgumentValue, ...]
        Positional backend constructor arguments.
    kwargs : dict[str, ArgumentValue]
        Named backend constructor arguments.
    input_shape : tuple[int, ...]
        Sample shape entering the component.
    output_shape : tuple[int, ...]
        Sample shape leaving the component.
    """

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
    # Per-sample instance statistics need more than one spatial element; the
    # backend rejects a single element whenever it computes them, which every
    # freshly built (training-mode) model does. Rank-1 shapes fall through to
    # the rank check for the clearer error.
    if (
        metadata.get("requires_multiple_spatial")
        and len(shape) >= 2
        and prod(shape[1:]) <= 1
    ):
        raise ArgumentError(
            f"Component '{metadata['name']}' requires more than one spatial "
            f"element; received shape {shape}."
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


def _require_supported_rank(
    metadata: ComponentMetadata,
    shape: Shape,
    supported_ranks: tuple[int, ...],
) -> None:
    """Require a running shape rank from an explicit supported set.

    Parameters
    ----------
    metadata : dict
        Effective component metadata used in the error message.
    shape : tuple[int, ...]
        Running sample shape entering the component.
    supported_ranks : tuple[int, ...]
        Accepted sample ranks.

    Raises
    ------
    ArgumentError
        If the running sample rank is not supported.
    """
    if len(shape) not in supported_ranks:
        raise ArgumentError(
            f"Component '{metadata['name']}' does not support rank {len(shape)}; "
            f"supported ranks are {list(supported_ranks)}."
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
) -> PerDimensionValue:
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
    tuple[int, float, or None, ...]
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
    return (cast(int | float | None, value),) * spatial_rank


def _has_named_argument(metadata: ComponentMetadata, constructor_name: str) -> bool:
    """Return whether component metadata declares a constructor keyword.

    Parameters
    ----------
    metadata : dict
        Effective component metadata.
    constructor_name : str
        Backend constructor keyword to find.

    Returns
    -------
    bool
        Whether the keyword is declared by a named argument.
    """
    return any(
        argument_metadata["key"] == constructor_name
        for argument_metadata in metadata.get("arg", {}).get("named", {}).values()
    )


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
    has_dilation = _has_named_argument(metadata, "dilation")
    dilations = (
        _spatial_argument_values(metadata, kwargs, "dilation", spatial_rank)
        if has_dilation
        else (1,) * spatial_rank
    )
    padding_value = (
        _named_argument_value(metadata, kwargs, "padding")
        if _has_named_argument(metadata, "padding")
        else 0
    )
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
        # Torch's max and average pooling refuse padding beyond half the
        # literal kernel size; dilation does not relax the limit.
        if metadata.get("padding_half_kernel") and 2 * padding > kernel_size:
            raise ArgumentError(
                f"Component '{metadata['name']}' padding={padding} on spatial "
                f"dimension {dimension} must be at most half of "
                f"kernel_size={kernel_size}."
            )
        # The rank-4 average and LP pooling backends additionally require the
        # unpadded input to be at least the kernel size in every dimension.
        if len(shape) in metadata.get("input_covers_kernel_ranks", ()) and (
            size < kernel_size
        ):
            raise ArgumentError(
                f"Component '{metadata['name']}' kernel_size={kernel_size} "
                f"exceeds spatial dimension {dimension} of size {size}; the "
                f"rank-{len(shape)} backend requires input at least the "
                "kernel size."
            )
        # A dilated kernel spans dilation * (kernel_size - 1) + 1 input
        # positions, so the numerator counts the window start positions on the
        # padded axis. Dividing by stride keeps every stride-th start.
        numerator = size + 2 * padding - dilation * (kernel_size - 1) - 1
        if ceil_mode:
            # -(-n // s) is ceiling division in integers. The backend then
            # drops a final window that would start entirely inside the right
            # padding; without this adjustment the count is one too high at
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


def _require_channels_divisible_by_groups(
    metadata: ComponentMetadata,
    kwargs: dict[str, ArgumentValue],
    input_channels: int,
    output_channels: int,
) -> None:
    """Require both channel counts to divide by the written group count.

    Parameters
    ----------
    metadata : dict
        Effective metadata for the component, used in the error message.
    kwargs : dict
        Named constructor arguments written in the string.
    input_channels : int
        Channel count entering the component.
    output_channels : int
        Declared output channel count.

    Raises
    ------
    ArgumentError
        If either channel count is not divisible by the group count.
    """
    groups = cast(int, _named_argument_value(metadata, kwargs, "groups"))
    if input_channels % groups:
        raise ArgumentError(
            f"Component '{metadata['name']}' requires input channels "
            f"divisible by groups={groups}; received {input_channels} channels."
        )
    if output_channels % groups:
        raise ArgumentError(
            f"Component '{metadata['name']}' requires output channels "
            f"divisible by groups={groups}; received {output_channels} channels."
        )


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
    _require_channels_divisible_by_groups(metadata, kwargs, shape[0], output_channels)
    # The notation declares only output channels. The propagated leading
    # dimension supplies PyTorch's required input-channel constructor argument.
    return (shape[0], *args), kwargs, (output_channels, *spatial_shape)


def _resolve_transposed_convolution(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    symbols: SymbolBindings,
    input_rank: int,
) -> ResolvedArguments:
    """Resolve a transposed convolution and its expanded spatial shape.

    Parameters
    ----------
    component : dict
        Parsed component supplying output channels and geometry.
    metadata : dict
        Effective transposed-convolution metadata.
    shape : tuple[int, ...]
        Running sample shape entering the component.
    symbols : dict[str, int]
        Original-input and requested-output symbol bindings.
    input_rank : int
        Rank of the original model input.

    Returns
    -------
    tuple
        Constructor arguments and the transposed-convolution output shape.

    Raises
    ------
    ArgumentError
        If output padding violates the backend's stride/dilation constraint.
    """
    _require_spatial_rank(metadata, shape)
    args, kwargs = _component_arguments(
        component, metadata, symbols, input_rank, position_offset=1
    )
    spatial_rank = len(shape) - 1
    kernel_sizes = _spatial_argument_values(
        metadata, kwargs, "kernel_size", spatial_rank
    )
    strides = _spatial_argument_values(metadata, kwargs, "stride", spatial_rank)
    paddings = _spatial_argument_values(metadata, kwargs, "padding", spatial_rank)
    output_paddings = _spatial_argument_values(
        metadata, kwargs, "output_padding", spatial_rank
    )
    dilations = _spatial_argument_values(metadata, kwargs, "dilation", spatial_rank)
    output_spatial = []
    for dimension, values in enumerate(
        zip(
            shape[1:],
            kernel_sizes,
            strides,
            paddings,
            output_paddings,
            dilations,
            strict=True,
        ),
        start=1,
    ):
        size, kernel_size, stride, padding, output_padding, dilation = values
        if output_padding >= max(stride, dilation):
            raise ArgumentError(
                f"Component '{metadata['name']}' output_padding="
                f"{output_padding} on spatial dimension {dimension} must be "
                f"smaller than max(stride={stride}, dilation={dilation})."
            )
        output_size = (
            (size - 1) * stride
            - 2 * padding
            + dilation * (kernel_size - 1)
            + output_padding
            + 1
        )
        if output_size < 1:
            raise ArgumentError(
                f"Component '{metadata['name']}' collapses spatial dimension "
                f"{dimension} to {output_size}."
            )
        output_spatial.append(output_size)
    output_channels = cast(int, args[0])
    _require_channels_divisible_by_groups(metadata, kwargs, shape[0], output_channels)
    return (shape[0], *args), kwargs, (output_channels, *output_spatial)


def _resolve_upsample(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    symbols: SymbolBindings,
    input_rank: int,
) -> ResolvedArguments:
    """Resolve interpolation by exactly one of scale factor or target size.

    Parameters
    ----------
    component : dict
        Parsed upsample component.
    metadata : dict
        Effective upsample metadata.
    shape : tuple[int, ...]
        Running sample shape entering the component.
    symbols : dict[str, int]
        Original-input and requested-output symbol bindings.
    input_rank : int
        Rank of the original model input.

    Returns
    -------
    tuple
        Constructor arguments and the interpolated running shape.

    Raises
    ------
    ArgumentError
        If scale/size selection, rank/mode coupling, alignment, or output size
        is invalid.
    """
    _require_spatial_rank(metadata, shape)
    args, kwargs = _component_arguments(
        component, metadata, symbols, input_rank, position_offset=0
    )
    has_scale = bool(args)
    has_size = "size" in kwargs
    if has_scale == has_size:
        raise ArgumentError(
            f"Component '{metadata['name']}' requires exactly one of a scale "
            "factor or 'z' target size."
        )

    spatial_rank = len(shape) - 1
    mode = cast(str, kwargs.get("mode", "nearest"))
    required_ranks = {"linear": 2, "bilinear": 3, "bicubic": 3, "trilinear": 4}
    required_rank = required_ranks.get(mode)
    if required_rank is not None and len(shape) != required_rank:
        raise ArgumentError(
            f"Component '{metadata['name']}' mode='{mode}' requires sample "
            f"rank {required_rank}; received rank {len(shape)}."
        )
    if mode == "nearest" and "align_corners" in kwargs:
        raise ArgumentError(
            f"Component '{metadata['name']}' align_corners is invalid with "
            "mode='nearest'."
        )
    # Nearest mode is rank-flexible only up to the backend's 5D input limit,
    # which is sample rank 4 once the batch dimension is added.
    if mode == "nearest" and len(shape) > 4:
        raise ArgumentError(
            f"Component '{metadata['name']}' mode='nearest' supports sample "
            f"ranks 2 through 4; received rank {len(shape)}."
        )

    constructor_kwargs = dict(kwargs)
    if has_scale:
        scale_factor = args[0]
        factors = _broadcast_spatial_value(
            scale_factor, metadata, "scale_factor", spatial_rank
        )
        output_spatial = tuple(
            int(size * cast(float, factor))
            for size, factor in zip(shape[1:], factors, strict=True)
        )
        constructor_kwargs["scale_factor"] = scale_factor
    else:
        output_size = kwargs["size"]
        targets = _broadcast_spatial_value(output_size, metadata, "size", spatial_rank)
        output_spatial = cast(tuple[int, ...], targets)

    if any(size < 1 for size in output_spatial):
        raise ArgumentError(
            f"Component '{metadata['name']}' produces invalid spatial shape "
            f"{output_spatial}; every dimension must be at least 1."
        )
    return (), constructor_kwargs, (shape[0], *output_spatial)


def _resolve_pixel_shuffle(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    symbols: SymbolBindings,
    input_rank: int,
) -> ResolvedArguments:
    """Resolve a 2D pixel shuffle.

    Parameters
    ----------
    component : dict
        Parsed pixel-shuffle component.
    metadata : dict
        Effective pixel-shuffle metadata.
    shape : tuple[int, ...]
        Rank-3 running sample shape.
    symbols : dict[str, int]
        Original-input and requested-output symbol bindings.
    input_rank : int
        Rank of the original model input.

    Returns
    -------
    tuple
        Constructor arguments and shuffled running shape.

    Raises
    ------
    ArgumentError
        If channels are not divisible by the squared factor.
    """
    _require_supported_rank(metadata, shape, (3,))
    args, kwargs = _component_arguments(
        component, metadata, symbols, input_rank, position_offset=0
    )
    factor = cast(int, args[0])
    divisor = factor * factor
    if shape[0] % divisor:
        raise ArgumentError(
            f"Component '{metadata['name']}' requires channels divisible by "
            f"{divisor}; received {shape[0]}."
        )
    return args, kwargs, (shape[0] // divisor, shape[1] * factor, shape[2] * factor)


def _resolve_pixel_unshuffle(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    symbols: SymbolBindings,
    input_rank: int,
) -> ResolvedArguments:
    """Resolve a 2D pixel unshuffle.

    Parameters
    ----------
    component : dict
        Parsed pixel-unshuffle component.
    metadata : dict
        Effective pixel-unshuffle metadata.
    shape : tuple[int, ...]
        Rank-3 running sample shape.
    symbols : dict[str, int]
        Original-input and requested-output symbol bindings.
    input_rank : int
        Rank of the original model input.

    Returns
    -------
    tuple
        Constructor arguments and unshuffled running shape.

    Raises
    ------
    ArgumentError
        If either spatial dimension is not divisible by the factor.
    """
    _require_supported_rank(metadata, shape, (3,))
    args, kwargs = _component_arguments(
        component, metadata, symbols, input_rank, position_offset=0
    )
    factor = cast(int, args[0])
    if any(size % factor for size in shape[1:]):
        raise ArgumentError(
            f"Component '{metadata['name']}' requires spatial dimensions "
            f"divisible by {factor}; received {shape[1:]}."
        )
    return (
        args,
        kwargs,
        (shape[0] * factor * factor, shape[1] // factor, shape[2] // factor),
    )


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
    spatial_shape = tuple(
        current_size if target_size is None else cast(int, target_size)
        for current_size, target_size in zip(shape[1:], output_sizes, strict=True)
    )
    if None in output_sizes:
        # The 1d adaptive backends reject None keep-targets, so every keep
        # code is replaced by its resolved concrete size before construction.
        args = (spatial_shape, *args[1:])
    return args, kwargs, (shape[0], *spatial_shape)


def _resolve_fractional_pool(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    symbols: SymbolBindings,
    input_rank: int,
) -> ResolvedArguments:
    """Resolve fractional max pooling from a target size or ratio.

    Parameters
    ----------
    component : dict
        Parsed fractional-pooling component.
    metadata : dict
        Effective fractional-pooling metadata.
    shape : tuple[int, ...]
        Running sample shape entering the component.
    symbols : dict[str, int]
        Original-input and requested-output symbol bindings.
    input_rank : int
        Rank of the original model input.

    Returns
    -------
    tuple
        Constructor arguments and the pooled running shape.

    Raises
    ------
    ArgumentError
        If target selection is not exclusive or a pooling target cannot fit.
    """
    _require_supported_rank(metadata, shape, (3, 4))
    args, kwargs = _component_arguments(
        component, metadata, symbols, input_rank, position_offset=0
    )
    has_size = "output_size" in kwargs
    has_ratio = "output_ratio" in kwargs
    if has_size == has_ratio:
        raise ArgumentError(
            f"Component '{metadata['name']}' requires exactly one of 't' "
            "output size or 'r' output ratio."
        )
    spatial_rank = len(shape) - 1
    kernel_sizes = _spatial_argument_values(
        metadata, kwargs, "kernel_size", spatial_rank
    )
    if has_size:
        output_sizes = cast(
            tuple[int, ...],
            _broadcast_spatial_value(
                kwargs["output_size"], metadata, "output_size", spatial_rank
            ),
        )
    else:
        ratios = _broadcast_spatial_value(
            kwargs["output_ratio"], metadata, "output_ratio", spatial_rank
        )
        output_sizes = tuple(
            int(size * cast(float, ratio))
            for size, ratio in zip(shape[1:], ratios, strict=True)
        )
    # The 2d backend accepts target + kernel == input + 1, but the 3d backend
    # requires strictly target + kernel <= input; mirror each rule exactly.
    fit_margin = 1 if len(shape) == 3 else 0
    for dimension, (input_size, target_size, kernel_size) in enumerate(
        zip(shape[1:], output_sizes, kernel_sizes, strict=True), start=1
    ):
        if target_size < 1:
            raise ArgumentError(
                f"Component '{metadata['name']}' produces target {target_size} "
                f"on spatial dimension {dimension}; targets must be at least 1."
            )
        if target_size + kernel_size > input_size + fit_margin:
            raise ArgumentError(
                f"Component '{metadata['name']}' target {target_size} plus "
                f"kernel {kernel_size} does not fit spatial dimension "
                f"{dimension} of size {input_size}."
            )
    return args, kwargs, (shape[0], *output_sizes)


def _padding_pairs(
    padding: ArgumentValue,
    spatial_rank: int,
    metadata: ComponentMetadata,
) -> tuple[tuple[int, int], ...]:
    """Expand notation padding into natural-order before/after pairs.

    Parameters
    ----------
    padding : bool, int, float, str, None, or tuple
        Parsed scalar, per-dimension, or per-side padding.
    spatial_rank : int
        Number of spatial dimensions in the running sample shape.
    metadata : dict
        Effective padding metadata used in errors.

    Returns
    -------
    tuple[tuple[int, int], ...]
        One before/after pair per spatial dimension in natural order.

    Raises
    ------
    ArgumentError
        If the number of padding values is not scalar, per-dimension, or
        per-side for the running rank.
    """
    if not isinstance(padding, tuple):
        amount = cast(int, padding)
        return ((amount, amount),) * spatial_rank
    values = cast(tuple[int, ...], padding)
    if len(values) == spatial_rank:
        return tuple((value, value) for value in values)
    if len(values) == 2 * spatial_rank:
        return tuple(
            (values[index], values[index + 1]) for index in range(0, len(values), 2)
        )
    # At spatial rank 1 the per-dimension count equals the scalar count, so
    # deduplicate before listing the accepted counts.
    counts = sorted({1, spatial_rank, 2 * spatial_rank})
    if len(counts) == 2:
        allowed = f"{counts[0]} or {counts[1]}"
    else:
        allowed = f"{counts[0]}, {counts[1]}, or {counts[2]}"
    raise ArgumentError(
        f"Padding for '{metadata['name']}' has {len(values)} values; sample "
        f"rank {spatial_rank + 1} requires {allowed}."
    )


def _resolve_padding(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    symbols: SymbolBindings,
    input_rank: int,
) -> ResolvedArguments:
    """Resolve explicit padding and convert natural to backend side order.

    Parameters
    ----------
    component : dict
        Parsed padding component.
    metadata : dict
        Effective padding metadata.
    shape : tuple[int, ...]
        Running sample shape entering the component.
    symbols : dict[str, int]
        Original-input and requested-output symbol bindings.
    input_rank : int
        Rank of the original model input.

    Returns
    -------
    tuple
        Constructor arguments and the padded running shape.

    Raises
    ------
    ArgumentError
        If the padding count is invalid or reflection padding is too large.
    """
    _require_supported_rank(metadata, shape, (2, 3, 4))
    args, kwargs = _component_arguments(
        component, metadata, symbols, input_rank, position_offset=0
    )
    spatial_rank = len(shape) - 1
    pairs = _padding_pairs(args[0], spatial_rank, metadata)
    if metadata.get("reflection"):
        for dimension, (size, pair) in enumerate(
            zip(shape[1:], pairs, strict=True), start=1
        ):
            if any(amount >= size for amount in pair):
                raise ArgumentError(
                    f"Component '{metadata['name']}' reflection padding "
                    f"{pair} must be smaller than spatial dimension "
                    f"{dimension} size {size}."
                )
    if metadata.get("circular"):
        # Circular padding wraps input content; the backend refuses to wrap
        # any side around more than once.
        for dimension, (size, pair) in enumerate(
            zip(shape[1:], pairs, strict=True), start=1
        ):
            if any(amount > size for amount in pair):
                raise ArgumentError(
                    f"Component '{metadata['name']}' circular padding "
                    f"{pair} must not exceed spatial dimension "
                    f"{dimension} size {size}."
                )
    backend_padding = tuple(amount for pair in reversed(pairs) for amount in pair)
    output_spatial = tuple(
        size + before + after
        for size, (before, after) in zip(shape[1:], pairs, strict=True)
    )
    return (backend_padding, *args[1:]), kwargs, (shape[0], *output_spatial)


def _resolve_unfold(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    symbols: SymbolBindings,
    input_rank: int,
) -> ResolvedArguments:
    """Resolve a 2D unfolding operation into channel-window blocks.

    Parameters
    ----------
    component : dict
        Parsed unfold component.
    metadata : dict
        Effective unfold metadata.
    shape : tuple[int, ...]
        Rank-3 running sample shape.
    symbols : dict[str, int]
        Original-input and requested-output symbol bindings.
    input_rank : int
        Rank of the original model input.

    Returns
    -------
    tuple
        Constructor arguments and ``(channels * kernel product, blocks)``.
    """
    _require_supported_rank(metadata, shape, (3,))
    args, kwargs = _component_arguments(
        component, metadata, symbols, input_rank, position_offset=0
    )
    spatial_shape = _spatial_shape(metadata, shape, kwargs)
    kernel_sizes = _spatial_argument_values(metadata, kwargs, "kernel_size", 2)
    return args, kwargs, (shape[0] * prod(kernel_sizes), prod(spatial_shape))


def _resolve_fold(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    symbols: SymbolBindings,
    input_rank: int,
) -> ResolvedArguments:
    """Resolve 2D block folding and validate its inverse window arithmetic.

    Parameters
    ----------
    component : dict
        Parsed fold component.
    metadata : dict
        Effective fold metadata.
    shape : tuple[int, ...]
        Rank-2 block shape entering the component.
    symbols : dict[str, int]
        Original-input and requested-output symbol bindings.
    input_rank : int
        Rank of the original model input.

    Returns
    -------
    tuple
        Constructor arguments and folded ``(channels, height, width)`` shape.

    Raises
    ------
    ArgumentError
        If channels do not contain whole kernels or the block count disagrees
        with the sliding-window arithmetic.
    """
    _require_supported_rank(metadata, shape, (2,))
    args, kwargs = _component_arguments(
        component, metadata, symbols, input_rank, position_offset=0
    )
    output_sizes = cast(
        tuple[int, ...],
        _broadcast_spatial_value(kwargs["output_size"], metadata, "output_size", 2),
    )
    kernel_sizes = _spatial_argument_values(metadata, kwargs, "kernel_size", 2)
    kernel_product = prod(kernel_sizes)
    if shape[0] % kernel_product:
        raise ArgumentError(
            f"Component '{metadata['name']}' input channels {shape[0]} are not "
            f"divisible by kernel product {kernel_product}."
        )
    synthetic_shape = (shape[0] // kernel_product, *output_sizes)
    block_shape = _spatial_shape(metadata, synthetic_shape, kwargs)
    if prod(block_shape) != shape[1]:
        raise ArgumentError(
            f"Component '{metadata['name']}' expects {prod(block_shape)} blocks "
            f"for output size {output_sizes}; received {shape[1]}."
        )
    kwargs["output_size"] = output_sizes
    return args, kwargs, synthetic_shape


def _normalize_sample_dimension(
    dimension: int,
    rank: int,
    metadata: ComponentMetadata,
) -> int:
    """Normalize a signed sample-dimension index.

    Parameters
    ----------
    dimension : int
        Zero-based sample-dimension index, possibly negative.
    rank : int
        Number of dimensions in the running sample shape.
    metadata : dict
        Effective metadata used to identify the component in errors.

    Returns
    -------
    int
        Equivalent nonnegative sample-dimension index.

    Raises
    ------
    ArgumentError
        If the index lies outside the running sample shape.
    """
    if dimension < -rank or dimension >= rank:
        raise ArgumentError(
            f"Component '{metadata['name']}' dimension {dimension} is outside "
            f"the sample-rank bounds {-rank}..{rank - 1}."
        )
    return dimension % rank


def _backend_dimension(dimension: int) -> int:
    """Translate a sample-dimension index to a batched backend index.

    Parameters
    ----------
    dimension : int
        Valid signed sample-dimension index.

    Returns
    -------
    int
        Backend index with the batch offset applied where needed.
    """
    return dimension if dimension < 0 else dimension + 1


def _resolve_dim_preserve(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    symbols: SymbolBindings,
    input_rank: int,
) -> ResolvedArguments:
    """Resolve a preserving component with a sample-dimension argument.

    Parameters
    ----------
    component : dict
        Parsed component, optionally carrying a dimension argument.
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
        If the written dimension is outside the sample rank.
    """
    args, kwargs = _component_arguments(
        component, metadata, symbols, input_rank, position_offset=0
    )
    if "dim" in kwargs:
        dimension = cast(int, kwargs["dim"])
        _normalize_sample_dimension(dimension, len(shape), metadata)
        kwargs["dim"] = _backend_dimension(dimension)
    return args, kwargs, shape


def _resolve_glu(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    symbols: SymbolBindings,
    input_rank: int,
) -> ResolvedArguments:
    """Resolve a gated linear unit along one sample dimension.

    Parameters
    ----------
    component : dict
        Parsed GLU component.
    metadata : dict
        Effective GLU metadata.
    shape : tuple[int, ...]
        Running sample shape entering the component.
    symbols : dict[str, int]
        Original-input and requested-output symbol bindings.
    input_rank : int
        Rank of the original model input.

    Returns
    -------
    tuple
        Constructor arguments and the shape with one dimension halved.

    Raises
    ------
    ArgumentError
        If the dimension is out of bounds or has odd size.
    """
    args, kwargs = _component_arguments(
        component, metadata, symbols, input_rank, position_offset=0
    )
    written_dimension = cast(int, _named_argument_value(metadata, kwargs, "dim"))
    dimension = _normalize_sample_dimension(written_dimension, len(shape), metadata)
    if shape[dimension] % 2:
        raise ArgumentError(
            f"Component '{metadata['name']}' requires an even size on sample "
            f"dimension {written_dimension}; received {shape[dimension]}."
        )
    if "dim" in kwargs:
        kwargs["dim"] = _backend_dimension(written_dimension)
    output_shape = list(shape)
    output_shape[dimension] //= 2
    return args, kwargs, tuple(output_shape)


def _resolve_flatten(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    symbols: SymbolBindings,
    input_rank: int,
) -> ResolvedArguments:
    """Resolve full or partial flattening over sample dimensions.

    Parameters
    ----------
    component : dict
        Parsed component with optional start and end dimensions.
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
        Constructor arguments and the partially flattened running shape.

    Raises
    ------
    ArgumentError
        If either dimension is out of bounds or start follows end.
    """
    args, kwargs = _component_arguments(
        component,
        metadata,
        symbols,
        input_rank,
        position_offset=0,
    )
    if not args:
        # Bare F emits no constructor arguments: the backend defaults
        # (start_dim=1, end_dim=-1) already skip the batch dimension and
        # flatten the entire sample.
        return args, kwargs, (prod(shape),)

    start_dimension = cast(int, args[0])
    end_dimension = cast(int, args[1]) if len(args) > 1 else -1
    start = _normalize_sample_dimension(start_dimension, len(shape), metadata)
    end = _normalize_sample_dimension(end_dimension, len(shape), metadata)
    if start > end:
        raise ArgumentError(
            f"Component '{metadata['name']}' start dimension {start_dimension} "
            f"must not follow end dimension {end_dimension}."
        )
    backend_args: tuple[int, ...] = (_backend_dimension(start_dimension),)
    if len(args) > 1:
        backend_args += (_backend_dimension(end_dimension),)
    output_shape = (*shape[:start], prod(shape[start : end + 1]), *shape[end + 1 :])
    return backend_args, kwargs, output_shape


def _resolve_unflatten(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    symbols: SymbolBindings,
    input_rank: int,
) -> ResolvedArguments:
    """Resolve one sample dimension into a declared shape.

    Parameters
    ----------
    component : dict
        Parsed unflatten component with a dimension and target sizes.
    metadata : dict
        Effective unflatten metadata.
    shape : tuple[int, ...]
        Running sample shape entering the component.
    symbols : dict[str, int]
        Original-input and requested-output symbol bindings.
    input_rank : int
        Rank of the original model input.

    Returns
    -------
    tuple
        Constructor arguments and the expanded running shape.

    Raises
    ------
    ArgumentError
        If the dimension is out of bounds or the target product differs from
        the original dimension size.
    """
    args, kwargs = _component_arguments(
        component, metadata, symbols, input_rank, position_offset=0
    )
    written_dimension = cast(int, args[0])
    dimension = _normalize_sample_dimension(written_dimension, len(shape), metadata)
    raw_sizes = args[1]
    sizes = (
        cast(tuple[int, ...], raw_sizes)
        if isinstance(raw_sizes, tuple)
        else (cast(int, raw_sizes),)
    )
    if prod(sizes) != shape[dimension]:
        raise ArgumentError(
            f"Component '{metadata['name']}' target product {prod(sizes)} does "
            f"not match sample dimension {written_dimension} size "
            f"{shape[dimension]}."
        )
    backend_args = (_backend_dimension(written_dimension), sizes)
    return backend_args, kwargs, (*shape[:dimension], *sizes, *shape[dimension + 1 :])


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


def _resolve_trailing_norm(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    symbols: SymbolBindings,
    input_rank: int,
) -> ResolvedArguments:
    """Resolve normalization over trailing sample dimensions.

    Parameters
    ----------
    component : dict
        Parsed normalization component with an optional dimension count.
    metadata : dict
        Effective normalization metadata.
    shape : tuple[int, ...]
        Running sample shape entering the component.
    symbols : dict[str, int]
        Original-input and requested-output symbol bindings.
    input_rank : int
        Rank of the original model input.

    Returns
    -------
    tuple
        Constructor arguments containing the normalized trailing shape and the
        unchanged running shape.

    Raises
    ------
    ArgumentError
        If the dimension count is outside 1 through the sample rank.
    """
    args, kwargs = _component_arguments(
        component, metadata, symbols, input_rank, position_offset=0
    )
    dimension_count = cast(int, args[0]) if args else 1
    if not 1 <= dimension_count <= len(shape):
        raise ArgumentError(
            f"Component '{metadata['name']}' trailing dimension count must be "
            f"between 1 and sample rank {len(shape)}; received {dimension_count}."
        )
    return (shape[-dimension_count:],), kwargs, shape


def _resolve_group_norm(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    symbols: SymbolBindings,
    input_rank: int,
) -> ResolvedArguments:
    """Resolve group normalization from groups and running channels.

    Parameters
    ----------
    component : dict
        Parsed group-normalization component.
    metadata : dict
        Effective group-normalization metadata.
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
        If the channel count is not divisible by the group count.
    """
    args, kwargs = _component_arguments(
        component, metadata, symbols, input_rank, position_offset=0
    )
    groups = cast(int, args[0])
    if shape[0] % groups:
        raise ArgumentError(
            f"Component '{metadata['name']}' requires channels divisible by "
            f"groups={groups}; received {shape[0]} channels."
        )
    return (groups, shape[0]), kwargs, shape


def _resolve_embedding(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    symbols: SymbolBindings,
    input_rank: int,
) -> ResolvedArguments:
    """Resolve an embedding width and append it to the running shape.

    Parameters
    ----------
    component : dict
        Parsed embedding component.
    metadata : dict
        Effective embedding metadata.
    shape : tuple[int, ...]
        Token-index sample shape entering the component.
    symbols : dict[str, int]
        Original-input and requested-output symbol bindings.
    input_rank : int
        Rank of the original model input.

    Returns
    -------
    tuple
        Constructor arguments and the channels-last embedding output shape.
    """
    args, kwargs = _component_arguments(
        component, metadata, symbols, input_rank, position_offset=1
    )
    embedding_width = cast(int, args[0])
    num_embeddings = cast(int, kwargs.pop("num_embeddings"))
    if "padding_idx" in kwargs:
        padding_index = cast(int, kwargs["padding_idx"])
        if not -num_embeddings <= padding_index < num_embeddings:
            raise ArgumentError(
                f"Component '{metadata['name']}' padding index "
                f"{padding_index} is outside the vocabulary bounds "
                f"{-num_embeddings}..{num_embeddings - 1}."
            )
    return (num_embeddings, embedding_width), kwargs, (*shape, embedding_width)


def _resolve_channel_shuffle(
    component: ParsedComponent,
    metadata: ComponentMetadata,
    shape: Shape,
    symbols: SymbolBindings,
    input_rank: int,
) -> ResolvedArguments:
    """Resolve channel shuffling while preserving shape.

    Parameters
    ----------
    component : dict
        Parsed channel-shuffle component.
    metadata : dict
        Effective channel-shuffle metadata.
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
        If the shape lacks a spatial dimension or channels do not divide by
        the group count.
    """
    _require_spatial_rank(metadata, shape)
    args, kwargs = _component_arguments(
        component, metadata, symbols, input_rank, position_offset=0
    )
    groups = cast(int, args[0])
    if shape[0] % groups:
        raise ArgumentError(
            f"Component '{metadata['name']}' requires channels divisible by "
            f"groups={groups}; received {shape[0]} channels."
        )
    return args, kwargs, shape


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
    "dim_preserve": _resolve_dim_preserve,
    "glu": _resolve_glu,
    "convolution": _resolve_convolution,
    "transposed_convolution": _resolve_transposed_convolution,
    "upsample": _resolve_upsample,
    "pixel_shuffle": _resolve_pixel_shuffle,
    "pixel_unshuffle": _resolve_pixel_unshuffle,
    "pool": _resolve_pool,
    "adaptive_pool": _resolve_adaptive_pool,
    "fractional_pool": _resolve_fractional_pool,
    "padding": _resolve_padding,
    "unfold": _resolve_unfold,
    "fold": _resolve_fold,
    "flatten": _resolve_flatten,
    "unflatten": _resolve_unflatten,
    "spatial_preserve": _resolve_spatial_preserve,
    "trailing_norm": _resolve_trailing_norm,
    "group_norm": _resolve_group_norm,
    "embedding": _resolve_embedding,
    "channel_shuffle": _resolve_channel_shuffle,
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
        Bindings for ``d``, ``o``, and, when the rank provides them,
        ``c`` and ``s1`` through ``s3``.
    """
    symbols = {"d": prod(input_shape), "o": output_width}
    if len(input_shape) >= 2:
        symbols["c"] = input_shape[0]
    for dimension, size in enumerate(input_shape[1:4], start=1):
        symbols[f"s{dimension}"] = size
    return symbols


def _located_argument_error(
    error: ArgumentError,
    components: list[ParsedComponent],
    position: int,
) -> ArgumentError:
    """Add a parsed component's character location to an argument error.

    Parameters
    ----------
    error : ArgumentError
        Error raised while resolving the component.
    components : list[dict]
        Parsed architecture components carrying private source spans.
    position : int
        Zero-based component position in the parsed list.

    Returns
    -------
    ArgumentError
        Error with the component start and scanned input prefix.
    """
    parsed_components = cast(_ParsedComponents, components)
    span = parsed_components.spans[position]
    return ArgumentError(
        f"{error} Component starts at position {span.start}. "
        f"Input so far: '{parsed_components.nnstring[: span.end]}'"
    )


def resolve_components(
    components: list[ParsedComponent],
    input_shape: Shape,
    output_width: int,
) -> Iterator[ResolvedComponent]:
    """Resolve constructor arguments while propagating a running shape.

    Parameters
    ----------
    components : list[dict[str, str or dict[str, str]]]
        Components returned by :func:`nnbolt.parse`.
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
    if any(size < 1 for size in input_shape):
        raise ArgumentError(
            f"Input shape {input_shape} must contain only positive sizes."
        )
    if output_width < 1:
        raise ArgumentError(
            f"Output width must be at least 1; received {output_width}."
        )

    shape = input_shape
    input_rank = len(input_shape)
    # Symbols remain bound to the original sample shape while each component
    # updates the independent running shape.
    symbols = _input_symbols(input_shape, output_width)
    for position, component in enumerate(components):
        try:
            # Enum metadata overrides letter-level fields while inheriting everything
            # it does not replace, keeping the resolution loop component-agnostic.
            metadata = _component_metadata(component)
            if metadata.get("first_only") and position != 0:
                raise ArgumentError(
                    f"Component '{metadata['name']}' is valid only as the first "
                    "component in an architecture."
                )
            rule_name = cast(str, metadata["shape_rule"])
            try:
                rule = _SHAPE_RULES[rule_name]
            except KeyError as error:
                raise ArgumentError(f"Unknown shape rule '{rule_name}'.") from error

            # Save the entering shape before the rule replaces the running shape;
            # resolved components report both sides of the transition.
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
        except ArgumentError as error:
            raise _located_argument_error(error, components, position) from error
        yield ResolvedComponent(
            metadata=metadata,
            torch_name=torch_name,
            display_name=display_name,
            args=args,
            kwargs=kwargs,
            input_shape=component_input_shape,
            output_shape=shape,
        )
