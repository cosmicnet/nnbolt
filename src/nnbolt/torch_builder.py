"""Build PyTorch models from NNBOLT architecture strings.

build
    Build a sequential PyTorch model from an architecture string.
"""

import logging

import torch.nn as nn

from .errors import BuildError
from .metadata import bolt_meta
from .parser import parse_arg, parse_component

_logger = logging.getLogger(__name__)


def build(nnstring: str, d: int, o: int) -> nn.Sequential:
    """
    Build a PyTorch model from the parsed syntax. Currently only supports
    `nn.Sequential` models. Calls parse_component and parse_arg directly to construct
    the model.

    :param nnstring: The NNBOLT string of the neural network architecture.
    :type nnstring: str
    :param d: Default dimensionality.
    :type d: int
    :param o: Output dimensionality.
    :type o: int
    :return: The constructed PyTorch model.
    :rtype: nn.Sequential
    """
    com_list = parse_component(nnstring)
    _logger.debug("%s", com_list)
    # Build the PyTorch NN seqential
    seq_list = []
    for com in com_list:
        inf = bolt_meta[com["type"]]
        # If this is enum, update inf
        if "enum" in com:
            inf = inf["enum"][com["enum"]]
        # Parse any args
        arg_list = []
        arg_dict = {}
        if "arg" in com:
            arg_list, arg_dict = parse_arg(com["arg"], inf, d, o)
        _logger.debug("%s %s", arg_list, arg_dict)

        torch_name = inf["torch"]
        try:
            layer_type = getattr(nn, torch_name)
        except AttributeError as error:
            raise BuildError(f"PyTorch layer '{torch_name}' is unavailable.") from error
        seq_list.append(layer_type(*arg_list, **arg_dict))
    model = nn.Sequential(*seq_list)
    return model
