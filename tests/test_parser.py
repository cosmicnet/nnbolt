"""Characterize NNBOLT parsing and description behavior."""

import re

import pytest

from nnbolt import ParseError, build, describe, parse_arg, parse_component


@pytest.mark.parametrize(
    ("nnstring", "expected"),
    [
        ("", []),
        (
            "L[o]AreD[p=0.5]",
            [
                {"type": "L", "arg": "o"},
                {"type": "A", "enum": "re"},
                {"type": "D", "arg": "p=0.5"},
            ],
        ),
        (
            "L[d*2]AreL[o]",
            [
                {"type": "L", "arg": "d*2"},
                {"type": "A", "enum": "re"},
                {"type": "L", "arg": "o"},
            ],
        ),
    ],
)
def test_parse_component_extracts_components(
    nnstring: str, expected: list[dict]
) -> None:
    assert parse_component(nnstring) == expected


@pytest.mark.parametrize(
    ("nnstring", "expected"),
    [
        ("D", [{"type": "D", "arg": ""}]),
        ("Ds[p=0.25]", [{"type": "D", "enum": "s", "arg": "p=0.25"}]),
    ],
)
def test_parse_component_accepts_optional_dropout_enum(
    nnstring: str, expected: list[dict]
) -> None:
    assert parse_component(nnstring) == expected


def test_parse_component_rejects_unknown_optional_enum() -> None:
    message = "Unrecognized enum string 'x' for component 'D'"
    with pytest.raises(ParseError, match=message):
        parse_component("Dx")


@pytest.mark.parametrize(
    ("nnstring", "message"),
    [
        (
            "X[d]",
            "Unrecognized component 'X' at position 1. Valid components are: "
            "['L', 'B', 'A', 'D', 'C', 'P', 'F', 'T', 'U', 'N', 'E', 'Z', "
            "'S', 'K', 'I']. Input so far: 'X'",
        ),
        (
            "l[o]",
            "Invalid character 'l' at position 1. Expected an uppercase component "
            "identifier. Input so far: 'l'",
        ),
        (
            "L",
            "Missing required arguments for component 'L' at position 1. "
            "Input so far: 'L'",
        ),
        (
            "Axx",
            "Unrecognized enum string 'xx' for component 'A' at position 3. Valid "
            "enums are: ['re', 'lr', 'ge', 'el', 'se', 'pr', 'si', 'ta', 'ss', "
            "'hs', 'ts', 'sw', 'mi', 'sp', 'sn', 'ht', 'hw', 'hg', 'lg', 'ce', "
            "'rr', 'rs', 'sm', 'lm', 'gl', 'th', 'smi', 'sx']. "
            "Input so far: 'Axx'",
        ),
        (
            "A",
            "Expected a lowercase character for enum after 'A', found '' at "
            "position 1. Input so far: 'A'",
        ),
        ("D[x=0.5]", "Unknown named argument 'x' for 'Dropout' at position 0."),
        (
            "D[p=2.0]",
            "Invalid named argument 'p=2.0' for 'Dropout'. Expected format: "
            "(1|0\\.\\d{1,2})$.",
        ),
        (
            "D[0.5]",
            "Unnamed argument '0.5' at position 0 for 'Dropout'. Expected named "
            "arguments.",
        ),
        (
            "L[d",
            "Opening '[' at position 3 does not have a matching closing ']'. "
            "Input so far: 'L[d'",
        ),
        (
            "L[o,,b=F]",
            "Empty argument element at position 2 for 'Linear'; remove the "
            "extra comma.",
        ),
        (
            "L[4,]",
            "Empty argument element at position 2 for 'Linear'; remove the "
            "extra comma.",
        ),
        ("L[4,b=T,b=F]", "Duplicate named argument 'b' at position 3 for 'Linear'."),
        (
            "L[d/100]",
            "Size value 'd/100' at position 1 for 'Linear' resolves to 0; "
            "sizes must be at least 1.",
        ),
    ],
)
def test_invalid_syntax_raises_current_message(nnstring: str, message: str) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        build(nnstring, 64, 10)


def test_describe_contains_layers_and_arguments() -> None:
    description = describe("L[16,b=F]B[e=0.001]D[p=0.25]Ael[a=2.0]L[o]", 8, 3)
    for content in (
        "Linear",
        "BatchNorm1d",
        "Dropout",
        "ELU",
        "16",
        "bias=False",
        "eps=0.001",
        "p=0.25",
        "alpha=2.0",
    ):
        assert content in description


def test_describe_rejects_invalid_component() -> None:
    with pytest.raises(ValueError, match="Unrecognized component 'X'"):
        describe("X[o]", 64, 10)


@pytest.mark.parametrize(
    ("nnstring", "character"),
    [
        ("Are1L[o]", "1"),
        ("A1", "1"),
        ("(L[o]", "("),
        ("L[o])", ")"),
        ("L[(]", "("),
    ],
)
def test_parse_component_rejects_reserved_syntax(nnstring: str, character: str) -> None:
    message = f"Character '{character}'"
    with pytest.raises(ParseError, match=re.escape(message)):
        parse_component(nnstring)


def test_parse_arg_rejects_unknown_value_symbol() -> None:
    metadata = {"name": "Example", "arg": {"fixed": [r"[a-z]$"]}}
    with pytest.raises(ValueError, match="Unknown argument value 'x'"):
        parse_arg("x", metadata, 8, 2)


@pytest.mark.parametrize(
    ("arg_string", "pattern", "message"),
    [
        ("x=T", r"[a-z]$", "Invalid positional argument 'x=T' at position 0"),
        ("3", r"[a-z]$", "Invalid value '3' at position 0"),
        ("", r".*", "Missing argument at position 0"),
        ("d,y", r"[a-z]$", "Unexpected argument 'y' at position 1"),
    ],
)
def test_parse_arg_rejects_invalid_positional_arguments(
    arg_string: str, pattern: str, message: str
) -> None:
    metadata = {"name": "Example", "arg": {"fixed": [pattern]}}

    with pytest.raises(ValueError, match=re.escape(message)):
        parse_arg(arg_string, metadata, 8, 2)
