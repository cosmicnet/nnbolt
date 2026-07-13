"""Parse and describe NNBOLT architecture strings.

parse_component
    Break an architecture string into component dictionaries.
parse_arg
    Parse and validate a component's arguments.
describe
    Generate a verbose architecture description.
"""

import copy
import re

from .errors import ArgumentError, ParseError
from .metadata import bolt_meta

# Example BOLT strings
# L[o,b=T]
# L[d]AreL[o]
# L[d]AreL[d]AreL[o]
# L[d]D[p=0.5]AreL[o]
# L[d]D[p=0.5]AreL[d]D[p=0.5]L[o]
# L[d*1.2]D[p=0.5]AreL[d*0.8]D[p=0.5]AreL[o]

# With BatchNorm (size automatically inferred from previous layer):
# L[d]BAreL[o]
# L[d]B[a=T]AreL[d]B[a=T]AreL[o]
# L[d]BD[p=0.5]AreL[o]
# L[d*1.2]BAreL[d*0.8]BAreL[o]
# L[d]B[e=0.001,m=0.1]AreL[o]


def parse_component(nnstring: str) -> list[dict[str, str | dict[str, str]]]:
    """
    Break the NNBOLT string into a list of components with their types, enums, and arguments.

    :param nnstring: The NNBOLT string of the neural network architecture.
    :type nnstring: str
    :return: A list of parsed components.
    :rtype: List[Dict[str, Union[str, Dict[str, str]]]]
    :raises ValueError: If the syntax is invalid or unrecognized components are found.
    """
    com_list = []
    nniter = iter(nnstring)
    this_com = ""
    next_char = ""
    i = 0
    previous = {
        "L": {
            "arg": {
                "fixed": ["d"],
            }
        }
    }
    while True:
        i += 1
        char = next_char or next(nniter, "")
        if char == "":
            break
        next_char = next(nniter, "")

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
                if next_char.islower():
                    while next_char.islower():
                        i += 1
                        enum_str += next_char
                        next_char = next(nniter, "")
                else:
                    raise ParseError(
                        f"Expected a lowercase character for enum after '{char}', found '{next_char}' at position {i}. "
                        f"Input so far: '{nnstring[:i]}'"
                    )
                if enum_str in inf["enum"]:
                    inf = inf["enum"][enum_str]
                    this_com["enum"] = enum_str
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
                if "previous" in inf["arg"]:
                    # Get the previous argument
                    prev = inf["arg"]["previous"]
                    prev_arg = previous[prev["key"]]["arg"][prev["type"]]
                    if prev["type"] == "fixed":
                        # Get previous value
                        prev_value = prev_arg[prev["index"]]
                        # Update tracker with new value for next layer
                        if char == "L":
                            previous[prev["key"]]["arg"][prev["type"]] = arg_str.split(
                                ","
                            )
                        if prev["method"] == "prepend":
                            arg_str = ",".join([prev_value, arg_str])
                        else:
                            raise ParseError(
                                f"Previous arg type '{prev['type']}' method '{prev['method']}' not recognised for component '{char}' at position {i}. "
                                f"Input so far: '{nnstring[:i]}'"
                            )
                    else:
                        raise ParseError(
                            f"Previous arg type {prev['type']} not recognised for component '{char}' at position {i}. "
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
    ValueError
        If the validated value has no supported explicit representation.
    """
    if value_map is not None and value in value_map:
        return value_map[value]
    if value in symbols:
        return symbols[value]
    if value == "T":
        return True
    if value == "F":
        return False
    if "*" in value:
        base, multiplier = value.split("*", 1)
        base_value = symbols[base] if base in symbols else int(base)
        return int(base_value * float(multiplier))
    if re.fullmatch(r"\d+", value):
        return int(value)
    if re.fullmatch(r"\d+\.\d*", value):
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
    ValueError
        If an argument is missing, invalid, unknown, or unexpected.
    """
    symbols = {"d": d, "o": o}
    arg_in = arg_str.split(",")
    arg_list = []
    arg_dict = {}
    argiter = iter(arg_in)
    arg = next(argiter)
    pos = 0

    # Previous arguments
    if "previous" in inf["arg"]:
        # Adjust inf so that fixed matches the pattern including previous

        inf = copy.deepcopy(inf)
        # Get regexp from metadata for the previous key
        bolt_meta_prev = bolt_meta[inf["arg"]["previous"]["key"]]
        if len(inf["arg"]["fixed"]) == 0:
            inf["arg"]["fixed"].append(bolt_meta_prev["arg"]["fixed"][0])
        else:
            inf["arg"]["fixed"].insert(0, bolt_meta_prev["arg"]["fixed"][0])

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

    # Any unexpected arguments?
    if arg != "":
        raise ArgumentError(
            f"Unexpected argument '{arg}' at position {pos} for '{inf['name']}'."
        )

    return arg_list, arg_dict


def describe(nnstring: str, d: int, o: int) -> str:
    """
    Generate a more verbose description of the NNBOLT string.

    :param nnstring: The NNBOLT string of the neural network architecture.
    :type nnstring: str
    :param d: Default dimensionality.
    :type d: int
    :param o: Output dimensionality.
    :type o: int
    :return: A description of the neural network architecture.
    :rtype: str
    """
    com_list = parse_component(nnstring)
    description = []

    for com in com_list:
        # Retrieve the component metadata
        inf = bolt_meta[com["type"]]

        # Handle enumerations for activation functions
        if "enum" in com:
            inf = inf["enum"][com["enum"]]

        # Extract the name of the layer
        layer_name = inf.get("name", com["type"])

        # Parse arguments for the component
        arg_list, arg_dict = [], {}
        if "arg" in com:
            arg_list, arg_dict = parse_arg(com["arg"], inf, d, o)

        # Build a descriptive line
        layer_desc = layer_name

        if arg_list:
            layer_desc += f"({', '.join(map(str, arg_list))})"

        if arg_dict:
            named_args = ", ".join(f"{key}={value}" for key, value in arg_dict.items())
            layer_desc += f" [{named_args}]"

        description.append(layer_desc)

    return "\n".join(description)
