"""Parse and describe NNBOLT architecture strings.

parse_component
    Break an architecture string into component dictionaries.
parse_arg
    Parse and validate a component's arguments.
describe
    Generate a verbose architecture description.
"""

import re

from .errors import ArgumentError, ParseError
from .metadata import bolt_meta

_RESERVED_COMPONENT_CHARACTERS = frozenset("()0123456789")

# Example BOLT strings
# L[o,b=T]
# L[d]AreL[o]
# L[d]AreL[d]AreL[o]
# L[d]D[p=0.5]AreL[o]
# L[d]D[p=0.5]AreL[d]D[p=0.5]L[o]
# L[d*1.2]D[p=0.5]AreL[d*0.8]D[p=0.5]AreL[o]

# With BatchNorm (size automatically inferred from the running shape):
# L[d]BAreL[o]
# L[d]B[a=T]AreL[d]B[a=T]AreL[o]
# L[d]BD[p=0.5]AreL[o]
# L[d*1.2]BAreL[d*0.8]BAreL[o]
# L[d]B[e=0.001,m=0.1]AreL[o]


def parse_component(nnstring: str) -> list[dict[str, str | dict[str, str]]]:
    """Break an architecture string into component dictionaries.

    Parameters
    ----------
    nnstring : str
        NNBOLT neural-network architecture string.

    Returns
    -------
    list[dict[str, str or dict[str, str]]]
        Parsed component types, enum codes, and unmodified argument strings.

    Raises
    ------
    ParseError
        If component syntax is invalid, incomplete, or reserved.
    """
    com_list = []
    nniter = iter(nnstring)
    this_com = ""
    next_char = ""
    i = 0
    while True:
        i += 1
        char = next_char or next(nniter, "")
        if char == "":
            break
        next_char = next(nniter, "")

        if char in _RESERVED_COMPONENT_CHARACTERS:
            raise _reserved_syntax_error(char, i, nnstring)

        if char.isupper():
            this_com = {"type": char}
            if char in bolt_meta:
                inf = bolt_meta[char]
            else:
                raise ParseError(
                    f"Unrecognized component '{char}' at position {i}. "
                    f"Valid components are: {list(bolt_meta.keys())}. "
                    f"Input so far: '{nnstring[:i]}'"
                )

            if "enum" in inf:
                enum_str = ""
                if next_char in _RESERVED_COMPONENT_CHARACTERS:
                    raise _reserved_syntax_error(next_char, i + 1, nnstring)
                if next_char.islower():
                    while next_char.islower():
                        i += 1
                        enum_str += next_char
                        next_char = next(nniter, "")
                elif inf.get("enum_required", True):
                    raise ParseError(
                        f"Expected a lowercase character for enum after '{char}', found '{next_char}' at position {i}. "
                        f"Input so far: '{nnstring[:i]}'"
                    )
                if enum_str:
                    if enum_str in inf["enum"]:
                        this_com["enum"] = enum_str
                        inf = _component_metadata(this_com)
                    else:
                        raise ParseError(
                            f"Unrecognized enum string '{enum_str}' for component '{char}' at position {i}. "
                            f"Valid enums are: {list(inf['enum'].keys())}. "
                            f"Input so far: '{nnstring[:i]}'"
                        )

            if "arg" in inf:
                arg_str = ""
                if next_char == "[":
                    i += 1
                    next_char = next(nniter)
                    while next_char != "]":
                        if next_char in "()":
                            raise _reserved_syntax_error(next_char, i + 1, nnstring)
                        arg_str += next_char
                        i += 1
                        next_char = next(nniter, "")
                        if next_char == "":
                            raise ParseError(
                                f"Opening '[' at position {i} does not have a matching closing ']'. "
                                f"Input so far: '{nnstring[:i]}'"
                            )
                    i += 1
                    next_char = next(nniter, "")
                if inf["arg"]["req"] and arg_str == "":
                    raise ParseError(
                        f"Missing required arguments for component '{char}' at position {i}. "
                        f"Input so far: '{nnstring[:i]}'"
                    )
                this_com["arg"] = arg_str

            com_list.append(this_com)
        else:
            raise ParseError(
                f"Invalid character '{char}' at position {i}. Expected an uppercase component identifier. "
                f"Input so far: '{nnstring[:i]}'"
            )

    return com_list


def _component_metadata(
    component: dict[str, str | dict[str, str]],
) -> dict:
    """Merge a component's letter metadata with its selected enum metadata.

    Parameters
    ----------
    component : dict[str, str or dict[str, str]]
        Parsed component containing a type and optional enum code.

    Returns
    -------
    dict
        Effective metadata with enum-level fields taking precedence.
    """
    metadata = bolt_meta[component["type"]]
    if "enum" not in component:
        return metadata
    return {**metadata, **metadata["enum"][component["enum"]]}


def _reserved_syntax_error(character: str, position: int, nnstring: str) -> ParseError:
    """Create an error for syntax reserved by the NNBOLT grammar.

    Parameters
    ----------
    character : str
        Reserved character encountered by the component parser.
    position : int
        One-based position of the character.
    nnstring : str
        Complete architecture string being parsed.

    Returns
    -------
    ParseError
        Error containing the reserved character and parsed prefix.
    """
    return ParseError(
        f"Character '{character}' at position {position} is reserved for future "
        f"syntax. Input so far: '{nnstring[:position]}'"
    )


def _parse_value(
    value: str,
    symbols: dict[str, int],
    value_map: dict[str, str] | None = None,
) -> bool | int | float | str:
    """Parse a validated notation value without executing Python code.

    Parameters
    ----------
    value : str
        Value from a positional or named argument.
    symbols : dict[str, int]
        Notation symbols and their resolved integer values.
    value_map : dict[str, str] or None, optional
        Notation codes and their backend string values.

    Returns
    -------
    bool, int, float, or str
        Resolved value for the backend constructor.

    Raises
    ------
    ArgumentError
        If the validated value has no supported explicit representation.
    """
    if value_map is not None and value in value_map:
        return value_map[value]
    if value in symbols:
        return symbols[value]
    if value == "d":
        raise ArgumentError("The 'd' symbol requires a rank-1 input shape.")
    if value == "T":
        return True
    if value == "F":
        return False
    if "*" in value:
        base, multiplier = value.split("*", 1)
        if base == "d" and base not in symbols:
            raise ArgumentError("The 'd' symbol requires a rank-1 input shape.")
        base_value = symbols[base] if base in symbols else int(base)
        return int(base_value * float(multiplier))
    if re.fullmatch(r"-?\d+", value):
        return int(value)
    if re.fullmatch(r"-?\d+\.\d*", value):
        return float(value)
    raise ArgumentError(f"Unknown argument value '{value}'.")


def parse_arg(arg_str: str, inf: dict, d: int, o: int) -> tuple[list, dict]:
    """Parse and validate arguments for a component.

    Parameters
    ----------
    arg_str : str
        String representation of the component arguments.
    inf : dict
        Metadata for the component.
    d : int
        Default dimensionality resolved by the ``d`` notation symbol.
    o : int
        Output dimensionality resolved by the ``o`` notation symbol.

    Returns
    -------
    arg_list, arg_dict : tuple[list, dict]
        Positional and named arguments for the backend constructor.

    Raises
    ------
    ArgumentError
        If an argument is missing, invalid, unknown, or unexpected.
    """
    return _parse_arg(arg_str, inf, d, o, position_offset=0)


def _parse_arg(
    arg_str: str,
    inf: dict,
    d: int | None,
    o: int,
    *,
    position_offset: int,
) -> tuple[list, dict]:
    """Parse component arguments with a constructor-position offset.

    Parameters
    ----------
    arg_str : str
        String representation of the component arguments.
    inf : dict
        Metadata for the component.
    d : int or None
        Default dimensionality resolved by the ``d`` notation symbol. ``None``
        makes the symbol unavailable for shaped model inputs.
    o : int
        Output dimensionality resolved by the ``o`` notation symbol.
    position_offset : int
        Number of constructor arguments inferred before the parsed arguments.

    Returns
    -------
    arg_list, arg_dict : tuple[list, dict]
        Positional and named arguments for the backend constructor.

    Raises
    ------
    ArgumentError
        If an argument is missing, invalid, unknown, or unexpected.
    """
    symbols = {"o": o}
    if d is not None:
        symbols["d"] = d
    arg_in = arg_str.split(",")
    arg_list = []
    arg_dict = {}
    argiter = iter(arg_in)
    arg = next(argiter)
    pos = position_offset

    # Fixed arguments
    if "fixed" in inf["arg"]:
        for i in range(len(inf["arg"]["fixed"])):
            if "=" in arg:
                raise ArgumentError(
                    f"Invalid positional argument '{arg}' at position {pos} for '{inf['name']}'. "
                    "Expected positional values only."
                )
            elif not re.match(inf["arg"]["fixed"][i], arg):
                raise ArgumentError(
                    f"Invalid value '{arg}' at position {pos} for '{inf['name']}'. "
                    f"Expected format: {inf['arg']['fixed'][i]}."
                )
            elif arg == "":
                raise ArgumentError(
                    f"Missing argument at position {pos} for '{inf['name']}'."
                )
            else:
                arg = _parse_value(arg, symbols)
            arg_list.append(arg)
            pos += 1
            arg = next(argiter, "")

    # Named arguments
    if "named" in inf["arg"]:
        while arg != "":
            if "=" in arg:
                key, value = arg.split("=", 1)
                if key in inf["arg"]["named"]:
                    if not re.match(inf["arg"]["named"][key]["value"], value):
                        raise ArgumentError(
                            f"Invalid named argument '{key}={value}' for '{inf['name']}'. "
                            f"Expected format: {inf['arg']['named'][key]['value']}."
                        )
                    named_metadata = inf["arg"]["named"][key]
                    parsed_value = _parse_value(
                        value,
                        symbols,
                        named_metadata.get("map"),
                    )
                    arg_dict[named_metadata["key"]] = parsed_value
                else:
                    raise ArgumentError(
                        f"Unknown named argument '{key}' for '{inf['name']}' at position {pos}."
                    )
            else:
                raise ArgumentError(
                    f"Unnamed argument '{arg}' at position {pos} for '{inf['name']}'. "
                    "Expected named arguments."
                )
            pos += 1
            arg = next(argiter, "")

        for key, named_metadata in inf["arg"]["named"].items():
            is_required = named_metadata.get("required")
            backend_key = named_metadata["key"]
            if is_required and backend_key not in arg_dict:
                raise ArgumentError(
                    f"Missing required named argument '{key}' for '{inf['name']}'."
                )

    # Any unexpected arguments?
    if arg != "":
        raise ArgumentError(
            f"Unexpected argument '{arg}' at position {pos} for '{inf['name']}'."
        )

    return arg_list, arg_dict


def describe(nnstring: str, d: int | tuple[int, ...], o: int) -> str:
    """Generate a verbose description of an architecture string.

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
    str
        Newline-separated component descriptions with resolved arguments.

    Raises
    ------
    ParseError
        If component syntax is invalid, incomplete, or reserved.
    ArgumentError
        If a component argument or shape transition is invalid.
    """
    from .shapes import _normalize_input_shape, resolve_components

    com_list = parse_component(nnstring)
    description = []

    for component in resolve_components(com_list, _normalize_input_shape(d), o):
        layer_desc = component.display_name

        if component.args:
            layer_desc += f"({', '.join(map(str, component.args))})"

        if component.kwargs:
            named_args = ", ".join(
                f"{key}={value}" for key, value in component.kwargs.items()
            )
            layer_desc += f" [{named_args}]"

        description.append(layer_desc)

    return "\n".join(description)
