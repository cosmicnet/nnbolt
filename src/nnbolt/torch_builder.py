"""Build PyTorch models from NNBOLT architecture strings.

build
    Build a sequential PyTorch model from an architecture string.
"""

import logging

import torch.nn as nn

from .errors import BuildError
from .validation import _resolve_architecture

__all__ = ["build"]

_logger = logging.getLogger(__name__)


def build(
    nnstring: str,
    *,
    input_dim: int | None = None,
    input_shape: tuple[int, ...] | None = None,
    output_dim: int,
) -> nn.Sequential:
    """Build a sequential PyTorch model from an architecture string.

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

    Returns
    -------
    nn.Sequential
        Constructed sequential PyTorch model.

    Raises
    ------
    ParseError
        If component syntax is invalid, incomplete, or reserved.
    ArgumentError
        If a component argument or shape transition is invalid.
    BuildError
        If the requested PyTorch layer is unavailable.
    """
    components, resolved_components = _resolve_architecture(
        nnstring,
        input_dim=input_dim,
        input_shape=input_shape,
        output_dim=output_dim,
    )
    _logger.debug("%s", components)
    seq_list = []
    for component in resolved_components:
        _logger.debug("%s %s", component.args, component.kwargs)

        torch_name = component.torch_name
        try:
            layer_type = getattr(nn, torch_name)
        except AttributeError as error:
            message = f"PyTorch layer '{torch_name}' is unavailable."
            min_torch = component.metadata.get("min_torch")
            if min_torch is not None:
                message += f" It requires PyTorch {min_torch} or later."
            raise BuildError(message) from error
        try:
            layer = layer_type(*component.args, **component.kwargs)
        except TypeError as error:
            # Metadata is verified against current torch signatures, so an
            # unknown-keyword TypeError means the installed backend predates
            # the argument. Other TypeErrors are genuine bugs; re-raise them.
            if "unexpected keyword" not in str(error):
                raise
            raise BuildError(
                f"Layer '{torch_name}' rejected an argument ({error}); this "
                "argument requires a newer torch than installed."
            ) from error
        seq_list.append(layer)
    model = nn.Sequential(*seq_list)
    return model
