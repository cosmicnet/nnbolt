"""Build PyTorch models from NNBOLT architecture strings.

build
    Build a sequential PyTorch model from an architecture string.
"""

import logging

import torch.nn as nn

from .errors import BuildError
from .parser import parse_component
from .shapes import _normalize_input_shape, resolve_components

_logger = logging.getLogger(__name__)


def build(nnstring: str, d: int | tuple[int, ...], o: int) -> nn.Sequential:
    """Build a sequential PyTorch model from an architecture string.

    Parameters
    ----------
    nnstring : str
        NNBOLT neural-network architecture string.
    d : int or tuple[int, ...]
        Input sample shape. An integer represents a rank-1 input width.
    o : int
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
    com_list = parse_component(nnstring)
    _logger.debug("%s", com_list)
    seq_list = []
    for component in resolve_components(com_list, _normalize_input_shape(d), o):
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
