"""Expose the public NNBOLT API.

parse
    Break an architecture string into component dictionaries.
validate
    Validate syntax, arguments, and shape propagation without PyTorch.
describe
    Generate a verbose architecture description.
bolt_meta
    Store component names, arguments, and backend attribute names.
from_params
    Generate an architecture string from flat parameters.
to_params
    Convert an architecture string to flat parameters.
NNBoltError
    Represent the base error for NNBOLT operations.
ParseError
    Represent an error while parsing NNBOLT syntax.
ArgumentError
    Represent an error while parsing component arguments.
BuildError
    Represent an error while building a backend model.
ParamsError
    Represent an error while emitting syntax from parameters.
build
    Build a sequential PyTorch model from an architecture string.
"""

from typing import TYPE_CHECKING

from .errors import ArgumentError, BuildError, NNBoltError, ParamsError, ParseError
from .metadata import bolt_meta
from .params import from_params, to_params
from .parser import describe, parse
from .validation import validate

if TYPE_CHECKING:
    from .torch_builder import build

__all__ = [
    "ArgumentError",
    "BuildError",
    "NNBoltError",
    "ParamsError",
    "ParseError",
    "bolt_meta",
    "build",
    "describe",
    "from_params",
    "parse",
    "to_params",
    "validate",
]


def __getattr__(name: str) -> object:
    """Load torch-dependent public attributes on demand.

    Parameters
    ----------
    name : str
        Module attribute to load.

    Returns
    -------
    object
        Lazily imported public attribute.

    Raises
    ------
    AttributeError
        If ``name`` is not a lazily exposed public attribute.
    """
    if name == "build":
        from .torch_builder import build

        return build
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
