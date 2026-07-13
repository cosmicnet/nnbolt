"""Define the public NNBOLT exception hierarchy.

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
"""


class NNBoltError(ValueError):
    """Represent the base error for NNBOLT operations."""


class ParseError(NNBoltError):
    """Represent an error while parsing NNBOLT syntax."""


class ArgumentError(NNBoltError):
    """Represent an error while parsing component arguments."""


class BuildError(NNBoltError):
    """Represent an error while building a backend model."""


class ParamsError(NNBoltError):
    """Represent an error while emitting syntax from parameters."""
