"""Convert between NNBOLT strings and flat parameter dictionaries.

DEFAULT_MAX_BLOCKS
    Store the default maximum number of contiguous blocks to emit.
DEFAULT_LINEAR_ORDER
    Store the default component order for linear blocks.
DEFAULT_CONV_ORDER
    Store the default component order for convolutional blocks.
from_params
    Generate an architecture string from flat parameters.
to_params
    Convert an architecture string to flat parameters.
"""

import re
from collections.abc import Mapping
from typing import cast

from .errors import ParamsError, ParseError
from .metadata import bolt_meta
from .parser import parse

DEFAULT_MAX_BLOCKS: int | None = None
DEFAULT_LINEAR_ORDER = "LBAD"
DEFAULT_CONV_ORDER = "CBAPD"

__all__ = [
    "DEFAULT_CONV_ORDER",
    "DEFAULT_LINEAR_ORDER",
    "DEFAULT_MAX_BLOCKS",
    "from_params",
    "to_params",
]

_ANCHORS = frozenset("LC")
_MODIFIERS = frozenset("BAPD")
_LINEAR_LETTERS = frozenset("LBAD")
_CONV_LETTERS = frozenset("CBAPD")
_NOTATION_KEY = re.compile(r"([LCBAPD])(\d+)")


def from_params(
    params: Mapping[str, str | None],
    *,
    max_blocks: int | None = None,
    linear_order: str | None = None,
    conv_order: str | None = None,
) -> str:
    """Generate a NNBOLT string from a flat parameter dictionary.

    Parameters
    ----------
    params : Mapping[str, str or None]
        Layer and modifier values keyed by component letter and block index.
        The mapping is only read: ``to_params`` output feeds back directly.
        Unrelated keys are ignored, and ``None`` values are treated as absent.
    max_blocks : int or None, optional
        Maximum number of contiguous blocks to emit. ``None`` uses
        ``DEFAULT_MAX_BLOCKS``.
    linear_order : str or None, optional
        Component order for linear blocks. ``None`` uses
        ``DEFAULT_LINEAR_ORDER``.
    conv_order : str or None, optional
        Component order for convolutional blocks. ``None`` uses
        ``DEFAULT_CONV_ORDER``.

    Returns
    -------
    str
        Neural network structure in NNBOLT syntax.

    Raises
    ------
    ParamsError
        If the block structure, component orders, block limit, or final layer
        is invalid.

    Notes
    -----
    A flatten component ``F`` is emitted automatically at the first linear
    block that follows a conv block. There is deliberately no ``F`` key in the
    encoding: the flatten is mandatory at that boundary, so a key could only
    ever hold an empty value and would carry no information. The emitted
    string always contains the ``F`` explicitly.
    """
    resolved_linear_order = _resolve_order(
        linear_order,
        DEFAULT_LINEAR_ORDER,
        name="linear_order",
        anchor="L",
        letters=_LINEAR_LETTERS,
    )
    resolved_conv_order = _resolve_order(
        conv_order,
        DEFAULT_CONV_ORDER,
        name="conv_order",
        anchor="C",
        letters=_CONV_LETTERS,
    )
    blocks = _collect_blocks(params)
    _validate_notation_keys(params, blocks)

    block_limit = DEFAULT_MAX_BLOCKS if max_blocks is None else max_blocks
    if block_limit is not None and len(blocks) > block_limit:
        raise ParamsError(f"Number of blocks exceeds max_blocks limit {block_limit}")

    _validate_final_block(params, blocks)

    bolt_parts: list[str] = []
    has_linear_block = False
    previous_anchor: str | None = None
    for index, anchor in blocks:
        if anchor == "C" and has_linear_block:
            raise ParamsError(f"Conv block {index} cannot follow a linear block")
        if anchor == "L":
            has_linear_block = True
            if params.get(f"P{index}") is not None:
                raise ParamsError(
                    f"Pool modifier P{index} is valid only in conv blocks"
                )
            if previous_anchor == "C":
                bolt_parts.append("F")

        order = resolved_linear_order if anchor == "L" else resolved_conv_order
        for component_type in order:
            value = params.get(f"{component_type}{index}")
            if value is not None:
                bolt_parts.append(_emit_component(component_type, value))
        previous_anchor = anchor

    return "".join(bolt_parts)


def to_params(nnstring: str) -> dict[str, str]:
    """Convert a representable NNBOLT string to flat parameters.

    Parameters
    ----------
    nnstring : str
        Neural network structure in NNBOLT syntax.

    Returns
    -------
    dict[str, str]
        Component values keyed by component letter and block index.

    Raises
    ------
    ParamsError
        If the string is invalid or cannot be represented by parameter blocks.

    Notes
    -----
    The ``F`` required at a conv-to-linear boundary in the string has no key
    in the flat encoding: it is validated here, dropped from the result, and
    re-inserted automatically by :func:`from_params` (see its Notes for
    why no ``F`` key exists).
    """
    try:
        components = parse(nnstring)
    except ParseError as error:
        raise ParamsError(f"Cannot convert invalid NNBOLT syntax: {error}") from error

    params: dict[str, str] = {}
    current_anchor: str | None = None
    block_index = 0
    modifiers: set[str] = set()
    has_linear_block = False
    has_boundary_flatten = False

    for position, component in enumerate(components):
        component_type = cast(str, component["type"])
        if component_type == "F":
            if component.get("enum") or component.get("arg"):
                raise ParamsError(
                    "Only bare flatten F can be represented by parameter blocks"
                )
            next_type = (
                cast(str, components[position + 1]["type"])
                if position + 1 < len(components)
                else None
            )
            if current_anchor != "C" or next_type != "L":
                raise ParamsError(
                    "Flatten F is only valid at a conv-to-linear boundary"
                )
            has_boundary_flatten = True
            continue

        if component_type == "B" and component.get("enum"):
            raise ParamsError(
                "Enum-coded batch normalization cannot be represented by "
                "parameter blocks"
            )

        if component_type not in _ANCHORS | _MODIFIERS:
            raise ParamsError(
                f"Component {component_type} cannot be represented by parameter blocks"
            )

        if component_type in _ANCHORS:
            if (
                current_anchor == "C"
                and component_type == "L"
                and not has_boundary_flatten
            ):
                raise ParamsError(
                    f"Conv-to-linear boundary before block {block_index + 1} "
                    "must contain F"
                )

            block_index += 1
            if component_type == "C" and has_linear_block:
                raise ParamsError(
                    f"Conv block {block_index} cannot follow a linear block"
                )
            if component_type == "L":
                has_linear_block = True

            current_anchor = component_type
            modifiers = set()
            has_boundary_flatten = False
            params[f"{component_type}{block_index}"] = cast(str, component["arg"])
            continue

        if current_anchor is None:
            raise ParamsError(
                f"Component {component_type} appears before the first block anchor"
            )
        if component_type == "P" and current_anchor == "L":
            raise ParamsError(
                f"Pool modifier P{block_index} is valid only in conv blocks"
            )
        if component_type in modifiers:
            raise ParamsError(
                f"Duplicate modifier {component_type} in block {block_index}"
            )

        modifiers.add(component_type)
        params[f"{component_type}{block_index}"] = _component_value(component)

    blocks = _collect_blocks(params)
    _validate_final_block(params, blocks)
    return params


def _resolve_order(
    override: str | None,
    default: str,
    *,
    name: str,
    anchor: str,
    letters: frozenset[str],
) -> str:
    """Resolve and validate a block component order.

    Parameters
    ----------
    override : str or None
        Caller-supplied order, or ``None`` to use the default.
    default : str
        Module-level default order for this block family.
    name : str
        Keyword-argument name, used in error messages.
    anchor : str
        Letter the order must start with.
    letters : frozenset[str]
        Complete letter set the order must permute.

    Returns
    -------
    str
        Validated component order.

    Raises
    ------
    ParamsError
        If the order does not start with its anchor or is not a
        permutation of the family's letters.
    """
    order = default if override is None else override
    if not order.startswith(anchor):
        raise ParamsError(f"{name} must start with '{anchor}'")
    if len(order) != len(letters) or set(order) != letters:
        expected = "".join(sorted(letters))
        raise ParamsError(f"{name} must be a permutation of '{expected}'")
    return order


def _collect_blocks(
    params: Mapping[str, str | None],
) -> list[tuple[int, str]]:
    """Collect contiguous parameter blocks and their anchor types.

    Parameters
    ----------
    params : Mapping[str, str or None]
        Flat parameter dictionary.

    Returns
    -------
    list[tuple[int, str]]
        Block index and anchor letter pairs, in block order.

    Raises
    ------
    ParamsError
        If a block index carries both an ``L`` and a ``C`` anchor.
    """
    blocks: list[tuple[int, str]] = []
    block_index = 1
    while True:
        has_linear_anchor = params.get(f"L{block_index}") is not None
        has_conv_anchor = params.get(f"C{block_index}") is not None
        if has_linear_anchor and has_conv_anchor:
            raise ParamsError(
                f"Block {block_index} has both L{block_index} and "
                f"C{block_index} anchors"
            )
        if not has_linear_anchor and not has_conv_anchor:
            break
        blocks.append((block_index, "L" if has_linear_anchor else "C"))
        block_index += 1
    return blocks


def _validate_notation_keys(
    params: Mapping[str, str | None], blocks: list[tuple[int, str]]
) -> None:
    """Reject noncanonical, orphaned, and out-of-range notation keys.

    Parameters
    ----------
    params : Mapping[str, str or None]
        Flat parameter dictionary.
    blocks : list[tuple[int, str]]
        Contiguous blocks collected from the dictionary.

    Raises
    ------
    ParamsError
        If any notation-shaped key has a noncanonical index, no anchored
        block, or a mismatched anchor letter.
    """
    anchors = dict(blocks)
    invalid_keys: list[str] = []
    for key, value in params.items():
        if value is None or not isinstance(key, str):
            continue
        match = _NOTATION_KEY.fullmatch(key)
        if match is None:
            continue
        component_type, digits = match.groups()
        key_index = int(digits)
        is_canonical = key_index > 0 and digits == str(key_index)
        anchor = anchors.get(key_index)
        if (
            not is_canonical
            or anchor is None
            or (component_type in _ANCHORS and component_type != anchor)
        ):
            invalid_keys.append(key)

    if invalid_keys:
        invalid_key_list = ", ".join(sorted(invalid_keys))
        raise ParamsError(f"Orphaned or out-of-range notation keys: {invalid_key_list}")


def _validate_final_block(
    params: Mapping[str, str | None], blocks: list[tuple[int, str]]
) -> None:
    """Require a dropout-free linear output block.

    Parameters
    ----------
    params : Mapping[str, str or None]
        Flat parameter dictionary.
    blocks : list[tuple[int, str]]
        Contiguous blocks collected from the dictionary.

    Raises
    ------
    ParamsError
        If the final block is not linear with the ``o`` width, or if it
        carries dropout.
    """
    final_index = len(blocks)
    final_layer = params.get(f"L{final_index}")
    if final_layer is None or final_layer.split(",")[0] != "o":
        raise ParamsError("Final layer must go to o")
    final_dropout = params.get(f"D{final_index}")
    if final_dropout is not None:
        raise ParamsError(
            f"Final layer must not have dropout. D{final_index} is {final_dropout}"
        )


def _emit_component(component_type: str, value: str) -> str:
    """Render one parameter value as a NNBOLT component.

    Parameters
    ----------
    component_type : str
        Component letter the value belongs to.
    value : str
        Parameter value, including any composite enum prefix.

    Returns
    -------
    str
        Component text in NNBOLT syntax.
    """
    if component_type == "B":
        return "B" if value.strip() == "" else f"B[{value}]"
    if component_type == "A":
        return f"A{value}"
    if component_type == "P":
        enum, separator, arguments = value.partition(",")
        return f"P{enum}{f'[{arguments}]' if separator else ''}"
    dropout_enums = bolt_meta["D"]["enum"]
    if component_type == "D" and value.split(",", 1)[0] in dropout_enums:
        enum, separator, arguments = value.partition(",")
        return f"D{enum}{f'[{arguments}]' if separator else ''}"
    return f"{component_type}[{value}]"


def _component_value(component: dict[str, str | dict[str, str]]) -> str:
    """Encode a parsed modifier as a flat parameter value.

    Parameters
    ----------
    component : dict[str, str or dict[str, str]]
        Parsed component with its type, optional enum, and arguments.

    Returns
    -------
    str
        Parameter value, including any composite enum prefix.
    """
    component_type = cast(str, component["type"])
    arguments = cast(str, component.get("arg", ""))
    enum = cast(str, component.get("enum", ""))
    if component_type == "A":
        return enum + (f"[{arguments}]" if arguments else "")
    if component_type in {"P", "D"} and enum:
        return enum + (f",{arguments}" if arguments else "")
    return arguments
