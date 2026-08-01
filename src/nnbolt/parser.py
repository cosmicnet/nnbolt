"""Parse and describe NNBOLT architecture strings.

parse
    Break an architecture string into component dictionaries.
describe
    Generate a verbose architecture description.
"""

import re
from dataclasses import dataclass
from typing import TypeAlias, cast

from .errors import ArgumentError, ParseError
from .metadata import _ComponentMetadata, bolt_meta

__all__ = ["describe", "parse"]

ParsedComponent = dict[str, str | dict[str, str]]
_ScalarValue: TypeAlias = bool | int | float | str | None
_PerDimensionValue: TypeAlias = tuple[_ScalarValue, ...]
_ArgumentValue: TypeAlias = bool | int | float | str | _PerDimensionValue | None

_RESERVED_COMPONENT_CHARACTERS = frozenset("()0123456789")
_SYMBOLS = frozenset(("c", "d", "o", "s1", "s2", "s3"))
_SYMBOL_MINIMUM_RANK = {"c": 2, "s1": 2, "s2": 3, "s3": 4}
_SYMBOL_PATTERN = r"(?:c|d|o|s[1-3])"
_SIZE_BASE_PATTERN = r"(?:c|d|o|s[1-3]|\d+)"
_MULTIPLICATION_EXPRESSION = re.compile(
    rf"(?P<base>{_SIZE_BASE_PATTERN})\*(?P<operand>{_SYMBOL_PATTERN}|\d+(?:\.\d*)?)"
)
_DIVISION_EXPRESSION = re.compile(
    rf"(?P<base>{_SIZE_BASE_PATTERN})/(?P<operand>{_SYMBOL_PATTERN}|[1-9]\d*)"
)


@dataclass(frozen=True)
class _ComponentSpan:
    """Store a component's one-based inclusive character span.

    Attributes
    ----------
    start : int
        One-based position of the component's first character.
    end : int
        One-based position of the component's last character.
    """

    start: int
    end: int


class _ParsedComponents(list[ParsedComponent]):
    """Store parsed component dictionaries with their source locations.

    The list content is the public parse result. The extra attributes stay
    private to the package so resolution errors can report where a failing
    component sits in the original string.

    Parameters
    ----------
    components : list[dict[str, str or dict[str, str]]]
        Parsed component dictionaries in architecture order.
    spans : list[_ComponentSpan]
        One character span per component, aligned by list index.
    nnstring : str
        Complete architecture string the components were parsed from.

    Attributes
    ----------
    spans : tuple[_ComponentSpan, ...]
        One character span per component, aligned by list index.
    nnstring : str
        Complete architecture string the components were parsed from.
    """

    def __init__(
        self,
        components: list[ParsedComponent],
        spans: list[_ComponentSpan],
        nnstring: str,
    ) -> None:
        super().__init__(components)
        self.spans = tuple(spans)
        self.nnstring = nnstring


def parse(nnstring: str) -> list[ParsedComponent]:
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
    components: list[ParsedComponent] = []
    spans: list[_ComponentSpan] = []
    nniter = iter(nnstring)
    next_char = ""
    i = 0
    while True:
        i += 1
        char = next_char or next(nniter, "")
        if char == "":
            break
        component_start = i
        next_char = next(nniter, "")

        if char in _RESERVED_COMPONENT_CHARACTERS:
            raise _reserved_syntax_error(char, i, nnstring)

        if char.isupper():
            this_com: ParsedComponent = {"type": char}
            if char in bolt_meta:
                inf = bolt_meta[char]
            else:
                raise ParseError(
                    f"Unrecognized component '{char}' at position {i}. "
                    f"Valid components are: {list(bolt_meta)}. "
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
                        f"Expected a lowercase character for enum after '{char}', "
                        f"found '{next_char}' at position {i}. "
                        f"Input so far: '{nnstring[:i]}'"
                    )
                if enum_str:
                    if enum_str in inf["enum"]:
                        this_com["enum"] = enum_str
                        inf = _component_metadata(this_com)
                    else:
                        valid_enums = list(inf["enum"])
                        raise ParseError(
                            f"Unrecognized enum string '{enum_str}' for component "
                            f"'{char}' at position {i}. "
                            f"Valid enums are: {valid_enums}. "
                            f"Input so far: '{nnstring[:i]}'"
                        )

            if "arg" in inf:
                arg_str = ""
                has_brackets = next_char == "["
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
                                f"Opening '[' at position {i} does not have a "
                                "matching closing ']'. "
                                f"Input so far: '{nnstring[:i]}'"
                            )
                    i += 1
                    next_char = next(nniter, "")
                if inf["arg"]["req"] and arg_str == "":
                    raise ParseError(
                        f"Missing required arguments for component '{char}' at "
                        f"position {i}. "
                        f"Input so far: '{nnstring[:i]}'"
                    )
                if has_brackets and inf["arg"].get("reject_empty") and not arg_str:
                    raise ParseError(
                        f"Empty argument list for component '{char}' at position {i}. "
                        f"Input so far: '{nnstring[:i]}'"
                    )
                this_com["arg"] = arg_str

            components.append(this_com)
            spans.append(_ComponentSpan(start=component_start, end=i))
        else:
            raise ParseError(
                f"Invalid character '{char}' at position {i}. Expected an "
                "uppercase component identifier. "
                f"Input so far: '{nnstring[:i]}'"
            )

    return _ParsedComponents(components, spans, nnstring)


def _component_metadata(component: ParsedComponent) -> _ComponentMetadata:
    """Merge a component's letter metadata with its selected enum metadata.

    Parameters
    ----------
    component : dict[str, str or dict[str, str]]
        Parsed component containing a type and optional enum code.

    Returns
    -------
    dict[str, Any]
        Effective metadata with enum-level fields taking precedence.
    """
    component_type = cast(str, component["type"])
    metadata = bolt_meta[component_type]
    if "enum" not in component:
        return metadata
    enum_code = cast(str, component["enum"])
    enum_metadata = cast(_ComponentMetadata, metadata["enum"][enum_code])
    return {**metadata, **enum_metadata}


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
    input_rank: int,
    value_map: dict[str, str | None] | None = None,
) -> bool | int | float | str | None:
    """Parse a validated notation value without executing Python code.

    Parameters
    ----------
    value : str
        Value from a positional or named argument.
    symbols : dict[str, int]
        Notation symbols and their resolved integer values.
    input_rank : int
        Rank of the original model input used for unavailable-symbol errors.
    value_map : dict[str, str or None] or None, optional
        Notation codes and their backend string values.

    Returns
    -------
    bool, int, float, str, or None
        Resolved value for the backend constructor.

    Raises
    ------
    ArgumentError
        If the validated value has no supported explicit representation.
    """
    if value_map is not None and value in value_map:
        return value_map[value]
    if value in _SYMBOLS:
        return _resolve_symbol(value, symbols, input_rank)
    if value == "T":
        return True
    if value == "F":
        return False
    multiplication = _MULTIPLICATION_EXPRESSION.fullmatch(value)
    if multiplication is not None:
        base_value = _resolve_size_base(
            multiplication.group("base"), symbols, input_rank
        )
        # Symbol operands resolve like bases: original-input bindings with
        # the same availability rules, so d/c and s1*s2 stay input-adaptive.
        operand_text = multiplication.group("operand")
        if operand_text in _SYMBOLS:
            multiplier: float = _resolve_symbol(operand_text, symbols, input_rank)
        else:
            multiplier = float(operand_text)
        return int(base_value * multiplier)
    division = _DIVISION_EXPRESSION.fullmatch(value)
    if division is not None:
        base_value = _resolve_size_base(division.group("base"), symbols, input_rank)
        divisor = _resolve_size_base(division.group("operand"), symbols, input_rank)
        return base_value // divisor
    if re.fullmatch(r"-?\d+", value):
        return int(value)
    if re.fullmatch(r"-?\d+\.\d*", value):
        return float(value)
    raise ArgumentError(f"Unknown argument value '{value}'.")


def _resolve_symbol(symbol: str, symbols: dict[str, int], input_rank: int) -> int:
    """Resolve an original-input symbol or report its rank requirement.

    Parameters
    ----------
    symbol : str
        Notation symbol taken from a size value.
    symbols : dict[str, int]
        Bindings available for the original input and requested output.
    input_rank : int
        Rank of the original model input.

    Returns
    -------
    int
        Bound value of the symbol.

    Raises
    ------
    ArgumentError
        If the symbol is unavailable for the original input's rank.
    """
    if symbol in symbols:
        return symbols[symbol]
    minimum_rank = _SYMBOL_MINIMUM_RANK[symbol]
    raise ArgumentError(
        f"Symbol '{symbol}' requires input rank {minimum_rank} or greater; "
        f"received rank {input_rank}."
    )


def _resolve_size_base(base: str, symbols: dict[str, int], input_rank: int) -> int:
    """Resolve the symbol or unsigned integer at the start of an expression.

    Parameters
    ----------
    base : str
        Expression base: a notation symbol or an unsigned integer.
    symbols : dict[str, int]
        Bindings available for the original input and requested output.
    input_rank : int
        Rank of the original model input.

    Returns
    -------
    int
        Resolved base value.

    Raises
    ------
    ArgumentError
        If the base is a symbol unavailable for the original input's rank.
    """
    if base in _SYMBOLS:
        return _resolve_symbol(base, symbols, input_rank)
    return int(base)


def _fixed_argument_metadata(
    metadata: str | _ComponentMetadata,
) -> _ComponentMetadata:
    """Normalize legacy regex-only fixed-argument metadata.

    Parameters
    ----------
    metadata : str or dict
        Fixed-argument entry: a bare pattern string or a full mapping.

    Returns
    -------
    dict
        Mapping form with ``value`` and ``value_class`` keys.
    """
    if isinstance(metadata, str):
        return {"value": metadata, "value_class": "option"}
    return metadata


def _matches_scalar_value(value: str, metadata: _ComponentMetadata) -> bool:
    """Check one value against its metadata-defined lexical class.

    Parameters
    ----------
    value : str
        Single argument value without any per-dimension separator.
    metadata : dict
        Argument metadata carrying the pattern and value class.

    Returns
    -------
    bool
        Whether the value is lexically valid for this argument.
    """
    if metadata.get("value_class") == "size":
        if value in _SYMBOLS:
            return True
        if _MULTIPLICATION_EXPRESSION.fullmatch(value) is not None:
            return True
        if _DIVISION_EXPRESSION.fullmatch(value) is not None:
            return True
    pattern = cast(str, metadata["value"])
    return re.fullmatch(pattern, value) is not None


def _matches_argument_value(value: str, metadata: _ComponentMetadata) -> bool:
    """Check a scalar or per-dimension value against argument metadata.

    Parameters
    ----------
    value : str
        Complete argument value, possibly colon-separated per dimension.
    metadata : dict
        Argument metadata carrying the pattern, value class, and any map.

    Returns
    -------
    bool
        Whether every element is lexically valid for this argument.
    """
    values = value.split(":") if metadata.get("per_dimension") else [value]
    if _exceeds_value_count(value, metadata):
        return False
    value_map = cast(dict[str, str | None], metadata.get("map", {}))
    if value in value_map:
        return True
    maps_per_dimension = cast(bool, metadata.get("map_per_dimension", True))
    return all(
        (maps_per_dimension and item in value_map)
        or _matches_scalar_value(item, metadata)
        for item in values
    )


def _exceeds_value_count(value: str, metadata: _ComponentMetadata) -> bool:
    """Return whether a per-dimension value has too many elements.

    Parameters
    ----------
    value : str
        Complete argument value, possibly colon-separated per dimension.
    metadata : dict
        Argument metadata carrying the per-dimension flag and value cap.

    Returns
    -------
    bool
        Whether the element count exceeds the argument's cap.
    """
    if not metadata.get("per_dimension"):
        return False
    # Spatial arguments cap at three values (one per supported spatial
    # dimension); metadata overrides the cap for per-side padding and lifts
    # it entirely (None) where torch accepts any count, such as unflatten.
    max_values = cast(int | None, metadata.get("max_values", 3))
    if max_values is None:
        return False
    return len(value.split(":")) > max_values


def _has_chained_expression(value: str, metadata: _ComponentMetadata) -> bool:
    """Return whether a size value contains more than one operation.

    Parameters
    ----------
    value : str
        Complete argument value, possibly colon-separated per dimension.
    metadata : dict
        Argument metadata carrying the value class.

    Returns
    -------
    bool
        Whether any element chains multiplication or division operators.
    """
    if metadata.get("value_class") != "size":
        return False
    return any(item.count("*") + item.count("/") > 1 for item in value.split(":"))


def _parse_argument_value(
    value: str,
    metadata: _ComponentMetadata,
    symbols: dict[str, int],
    input_rank: int,
    *,
    component_name: str,
    position: int,
) -> _ArgumentValue:
    """Parse a scalar or per-dimension value for a backend constructor.

    Parameters
    ----------
    value : str
        Complete argument value, possibly colon-separated per dimension.
    metadata : dict
        Argument metadata carrying the per-dimension flag and any map.
    symbols : dict[str, int]
        Bindings available for the original input and requested output.
    input_rank : int
        Rank of the original model input.
    component_name : str
        Component name used in error messages.
    position : int
        Constructor-argument position used in error messages.

    Returns
    -------
    bool, int, float, str, None, or tuple[int or None, ...]
        Resolved scalar, or a tuple for per-dimension values.

    Raises
    ------
    ArgumentError
        If any element has no supported explicit representation or a size
        element resolves below 1.
    """
    value_map = cast(dict[str, str | None] | None, metadata.get("map"))
    if value_map is not None and value in value_map:
        return _parse_value(value, symbols, input_rank, value_map)

    values = value.split(":") if metadata.get("per_dimension") else [value]
    element_map = value_map if metadata.get("map_per_dimension", True) else None
    parsed = tuple(
        _parse_value(item, symbols, input_rank, element_map) for item in values
    )
    if metadata.get("value_class") == "size":
        # Literal sizes are lexically positive, but expressions such as d/100
        # can floor to zero and would silently build degenerate layers.
        for element in parsed:
            if isinstance(element, int) and element < 1:
                raise ArgumentError(
                    f"Size value '{value}' at position {position} for "
                    f"'{component_name}' resolves to {element}; sizes must "
                    "be at least 1."
                )
    if len(parsed) == 1:
        return parsed[0]
    return parsed


def _raise_chained_expression(value: str, metadata: _ComponentMetadata) -> None:
    """Reject size expressions containing multiple operations.

    Parameters
    ----------
    value : str
        Complete argument value, possibly colon-separated per dimension.
    metadata : dict
        Argument metadata carrying the value class.

    Raises
    ------
    ArgumentError
        If any element chains multiplication or division operators.
    """
    if _has_chained_expression(value, metadata):
        raise ArgumentError(
            f"Chained expression '{value}' is not supported; size expressions "
            "allow at most one operation."
        )


def _raise_value_count(
    value: str,
    metadata: _ComponentMetadata,
    component_name: str,
    position: int,
) -> None:
    """Reject per-dimension values with too many elements.

    Parameters
    ----------
    value : str
        Complete argument value, possibly colon-separated per dimension.
    metadata : dict
        Argument metadata carrying the per-dimension flag and value cap.
    component_name : str
        Component name used in the error message.
    position : int
        Constructor-argument position used in the error message.

    Raises
    ------
    ArgumentError
        If the element count exceeds the argument's cap.
    """
    if _exceeds_value_count(value, metadata):
        raise ArgumentError(
            f"Per-dimension value '{value}' at position {position} for "
            f"'{component_name}' has {len(value.split(':'))} elements; at "
            f"most {metadata.get('max_values', 3)} are allowed."
        )


def _parse_arg(
    arg_str: str,
    inf: _ComponentMetadata,
    symbols: dict[str, int],
    *,
    input_rank: int,
    position_offset: int,
) -> tuple[list[_ArgumentValue], dict[str, _ArgumentValue]]:
    """Parse component arguments with a constructor-position offset.

    Parameters
    ----------
    arg_str : str
        String representation of the component arguments.
    inf : dict
        Metadata for the component.
    symbols : dict[str, int]
        Original-input and output symbols available to argument values.
    input_rank : int
        Rank of the original model input used for unavailable-symbol errors.
    position_offset : int
        Number of constructor arguments inferred before the parsed arguments.

    Returns
    -------
    tuple[list[_ArgumentValue], dict[str, _ArgumentValue]]
        Positional and named arguments for the backend constructor.

    Raises
    ------
    ArgumentError
        If an argument is missing, invalid, unknown, or unexpected.
    """
    arg_in = arg_str.split(",")
    # An empty element would end the named-argument loop early and silently
    # drop everything written after the extra comma, so no element may be
    # empty. The empty string then only marks an exhausted argument list.
    if arg_str and "" in arg_in:
        raise ArgumentError(
            f"Empty argument element at position "
            f"{position_offset + arg_in.index('')} for '{inf['name']}'; "
            "remove the extra comma."
        )
    arg_list: list[_ArgumentValue] = []
    arg_dict: dict[str, _ArgumentValue] = {}
    argiter = iter(arg_in)
    arg = next(argiter)
    pos = position_offset

    # Fixed arguments
    if "fixed" in inf["arg"]:
        for i in range(len(inf["arg"]["fixed"])):
            argument_metadata = _fixed_argument_metadata(inf["arg"]["fixed"][i])
            is_optional = argument_metadata.get("optional", False)
            # An optional positional is "absent" when the list has run out or
            # the next element is already a named argument; the constructor
            # position still advances so later errors report true positions.
            if is_optional and (arg == "" or "=" in arg):
                pos += 1
                continue
            if "=" in arg:
                raise ArgumentError(
                    f"Invalid positional argument '{arg}' at position {pos} "
                    f"for '{inf['name']}'. "
                    "Expected positional values only."
                )
            if not _matches_argument_value(arg, argument_metadata):
                _raise_chained_expression(arg, argument_metadata)
                _raise_value_count(arg, argument_metadata, inf["name"], pos)
                raise ArgumentError(
                    f"Invalid value '{arg}' at position {pos} for '{inf['name']}'. "
                    f"Expected format: {argument_metadata['value']}."
                )
            if arg == "":
                raise ArgumentError(
                    f"Missing argument at position {pos} for '{inf['name']}'."
                )
            parsed_arg = _parse_argument_value(
                arg,
                argument_metadata,
                symbols,
                input_rank,
                component_name=inf["name"],
                position=pos,
            )
            arg_list.append(parsed_arg)
            pos += 1
            arg = next(argiter, "")

    # Named arguments
    if "named" in inf["arg"]:
        while arg != "":
            if "=" in arg:
                key, value = arg.split("=", 1)
                if key in inf["arg"]["named"]:
                    named_metadata = inf["arg"]["named"][key]
                    if not _matches_argument_value(value, named_metadata):
                        _raise_chained_expression(value, named_metadata)
                        _raise_value_count(value, named_metadata, inf["name"], pos)
                        raise ArgumentError(
                            f"Invalid named argument '{key}={value}' for "
                            f"'{inf['name']}'. "
                            f"Expected format: {named_metadata['value']}."
                        )
                    if named_metadata["key"] in arg_dict:
                        raise ArgumentError(
                            f"Duplicate named argument '{key}' at position "
                            f"{pos} for '{inf['name']}'."
                        )
                    parsed_value = _parse_argument_value(
                        value,
                        named_metadata,
                        symbols,
                        input_rank,
                        component_name=inf["name"],
                        position=pos,
                    )
                    arg_dict[named_metadata["key"]] = parsed_value
                else:
                    raise ArgumentError(
                        f"Unknown named argument '{key}' for '{inf['name']}' "
                        f"at position {pos}."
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


def describe(
    nnstring: str,
    *,
    input_dim: int | None = None,
    input_shape: tuple[int, ...] | None = None,
    output_dim: int,
) -> str:
    """Generate a verbose description of an architecture string.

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
    str
        Newline-separated component descriptions with resolved arguments.

    Raises
    ------
    ParseError
        If component syntax is invalid, incomplete, or reserved.
    ArgumentError
        If a component argument or shape transition is invalid.
    """
    from .validation import _resolve_architecture

    _, resolved_components = _resolve_architecture(
        nnstring,
        input_dim=input_dim,
        input_shape=input_shape,
        output_dim=output_dim,
    )
    description = []

    for component in resolved_components:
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
