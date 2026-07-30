"""Validate NNBOLT architecture strings without importing PyTorch.

validate
    Validate syntax, arguments, and shape propagation.
"""

from collections.abc import Iterator

from .errors import ArgumentError
from .parser import ParsedComponent, parse
from .shapes import ResolvedComponent, resolve_components

__all__ = ["validate"]


def _select_input_shape(
    input_dim: int | None,
    input_shape: tuple[int, ...] | None,
) -> tuple[int, ...]:
    """Select and normalize the caller's input shape.

    Parameters
    ----------
    input_dim : int or None
        Rank-1 input width.
    input_shape : tuple[int, ...] or None
        Input sample shape excluding the batch dimension.

    Returns
    -------
    tuple[int, ...]
        Normalized input sample shape.

    Raises
    ------
    ArgumentError
        If both input arguments or neither input argument are provided.
    """
    if (input_dim is None) == (input_shape is None):
        raise ArgumentError(
            "Exactly one of 'input_dim' or 'input_shape' must be provided."
        )
    if input_dim is not None:
        return (input_dim,)
    assert input_shape is not None
    return input_shape


def _resolve_architecture(
    nnstring: str,
    *,
    input_dim: int | None,
    input_shape: tuple[int, ...] | None,
    output_dim: int,
) -> tuple[list[ParsedComponent], Iterator[ResolvedComponent]]:
    """Prepare the shared argument and shape resolution path.

    Parameters
    ----------
    nnstring : str
        NNBOLT neural-network architecture string.
    input_dim : int or None
        Rank-1 input width.
    input_shape : tuple[int, ...] or None
        Input sample shape excluding the batch dimension.
    output_dim : int
        Output width bound to the ``o`` notation symbol.

    Returns
    -------
    components, resolved_components : tuple[list[dict], Iterator]
        Parsed component dictionaries and their lazy resolved forms.

    Raises
    ------
    ParseError
        If component syntax is invalid, incomplete, or reserved.
    ArgumentError
        If the input keyword combination is invalid.
    """
    normalized_input_shape = _select_input_shape(input_dim, input_shape)
    components = parse(nnstring)
    return (
        components,
        resolve_components(components, normalized_input_shape, output_dim),
    )


def validate(
    nnstring: str,
    *,
    input_dim: int | None = None,
    input_shape: tuple[int, ...] | None = None,
    output_dim: int,
) -> None:
    """Validate an architecture string without constructing backend layers.

    Parameters
    ----------
    nnstring : str
        NNBOLT neural-network architecture string.
    input_dim : int or None, optional
        Rank-1 input width. Exactly one input argument must be provided.
    input_shape : tuple[int, ...] or None, optional
        Input sample shape. Exactly one input argument must be provided.
    output_dim : int
        Output width bound to the ``o`` notation symbol.

    Raises
    ------
    ParseError
        If component syntax is invalid, incomplete, or reserved.
    ArgumentError
        If an input keyword, component argument, or shape transition is invalid.
    """
    _, resolved_components = _resolve_architecture(
        nnstring,
        input_dim=input_dim,
        input_shape=input_shape,
        output_dim=output_dim,
    )
    for _component in resolved_components:
        pass
