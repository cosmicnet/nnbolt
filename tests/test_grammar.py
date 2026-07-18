"""Verify the formal NNBOLT grammar with generated architecture families.

The fixed examples pin the documented language, while Hypothesis checks invariants
over many combinations that would be impractical to enumerate by hand. The
``@st.composite`` strategies co-generate values that must agree: each call to
``draw`` selects part of an architecture and lets later choices depend on it. This
keeps input shapes compatible with linear widths and updates spatial dimensions as
convolution and pooling components are added.

Valid strategies therefore produce an architecture together with the input and
output bindings needed to build it. Invalid strategies apply one controlled mutation
to a valid case, and parameter strategies generate canonical block mappings for both
round-trip directions. Hypothesis explores these families reproducibly and shrinks a
failure to a smaller counterexample when an invariant breaks.
"""

from typing import TypeAlias, cast

import pytest
import torch.nn as nn
from hypothesis import given, settings
from hypothesis import strategies as st

from nnbolt import (
    ArgumentError,
    NNBoltError,
    ParseError,
    bolt_from_params,
    bolt_meta,
    build,
    parse_component,
    to_params,
)

InputDimensions: TypeAlias = int | tuple[int, ...]
ArchitectureCase: TypeAlias = tuple[str, InputDimensions, int]
InvalidArchitectureCase: TypeAlias = tuple[
    str,
    InputDimensions,
    int,
    type[NNBoltError],
]

COMPONENT_CODES = ("L", "B", "A", "D", "C", "P", "F")
ACTIVATION_CODES = (
    "re",
    "lr",
    "ge",
    "el",
    "se",
    "pr",
    "si",
    "ta",
    "ss",
    "hs",
    "ts",
    "sw",
    "mi",
    "sp",
    "sn",
    "ht",
    "hw",
    "hg",
    "lg",
    "ce",
    "rr",
    "rs",
    "sm",
    "lm",
)
POOL_CODES = ("m", "a", "q")
NAMED_ARGUMENT_KEYS = {
    "L": ("b",),
    "B": ("e", "m", "a", "t"),
    "Are": (),
    "Alr": ("n", "i"),
    "Age": ("a",),
    "Ael": ("a", "i"),
    "Ase": ("i",),
    "Apr": ("n", "i"),
    "Asi": (),
    "Ata": (),
    "Ass": ("l",),
    "Ahs": ("l",),
    "Ats": (),
    "Asw": ("i",),
    "Ami": ("i",),
    "Asp": ("b", "t"),
    "Asn": (),
    "Aht": ("n", "x", "i"),
    "Ahw": ("i",),
    "Ahg": ("i",),
    "Alg": (),
    "Ace": ("a", "i"),
    "Arr": ("l", "u", "i"),
    "Ars": ("i",),
    "Asm": ("d",),
    "Alm": ("d",),
    "D": ("p", "i"),
    "Ds": ("p", "i"),
    "C": ("k", "s", "p", "g"),
    "Pm": ("k", "s", "p"),
    "Pa": ("k", "s", "p"),
    "Pq": (),
    "F": (),
}

DOCUMENTED_EXAMPLES: tuple[ArchitectureCase, ...] = (
    ("L[o,b=T]", 10, 3),
    ("L[d]AreL[o]", 10, 3),
    ("L[d]AreL[d]AreL[o]", 10, 3),
    ("L[d]D[p=0.5]AreL[o]", 10, 3),
    ("L[d]D[p=0.5]AreL[d]D[p=0.5]L[o]", 10, 3),
    ("L[d*1.2]D[p=0.5]AreL[d*0.8]D[p=0.5]AreL[o]", 10, 3),
    ("L[d]BAreL[o]", 10, 3),
    ("L[d]B[a=T]AreL[d]B[a=T]AreL[o]", 10, 3),
    ("L[d]BD[p=0.5]AreL[o]", 10, 3),
    ("L[d*1.2]BAreL[d*0.8]BAreL[o]", 10, 3),
    ("L[d]B[e=0.001,m=0.1]AreL[o]", 10, 3),
    ("L[d/3]AreL[o]", 9, 3),
    ("L[d*10]AreL[d*0.125]L[o]", 16, 3),
    ("L[o]", 10, 1),
    ("L[64]AreL[o]", 10, 1),
    (
        "C[32,k=3,p=1]BAreC[32,k=3,p=1]BArePm[k=2]"
        "C[64,k=3,p=1]BArePq[1]FL[128]AreD[p=0.5]L[o]",
        (3, 32, 32),
        10,
    ),
    ("C[16,k=3]BArePm[k=2]FL[o]", (8, 64), 4),
    ("C[8,k=3,p=1]BArePq[2]FL[o]", (2, 8, 8, 8), 3),
    ("C[c*2,k=3]Pq[s1/2:n]FL[o]", (3, 16, 20), 2),
    ("Pq[4:2]", (3, 16, 20), 2),
)

settings.register_profile(
    "nnbolt_grammar",
    max_examples=40,
    derandomize=True,
    deadline=None,
)
settings.load_profile("nnbolt_grammar")


def _effective_metadata(component_code: str) -> dict:
    component = component_code[0]
    metadata = bolt_meta[component]
    if len(component_code) == 1:
        return metadata
    return {**metadata, **metadata["enum"][component_code[1:]]}


def _metadata_named_keys(component_code: str) -> tuple[str, ...]:
    metadata = _effective_metadata(component_code)
    return tuple(metadata.get("arg", {}).get("named", {}))


def _linear_modifiers(draw: st.DrawFn) -> str:
    parts: list[str] = []
    if draw(st.booleans()):
        parts.append(draw(st.sampled_from(("B", "B[e=0.001]", "B[a=F]"))))
    if draw(st.booleans()):
        parts.append(draw(st.sampled_from(("Are", "Ata", "Age[a=t]", "Alr[n=0.2]"))))
    if draw(st.booleans()):
        parts.append(draw(st.sampled_from(("D[p=0.2]", "D[i=F]"))))
    return "".join(parts)


def _conv_modifiers(
    draw: st.DrawFn,
    spatial_shape: list[int],
    input_spatial_shape: tuple[int, ...],
) -> tuple[str, list[int]]:
    parts: list[str] = []
    if draw(st.booleans()):
        parts.append(draw(st.sampled_from(("B", "B[e=0.001]", "B[a=F]"))))
    if draw(st.booleans()):
        parts.append(draw(st.sampled_from(("Are", "Ata", "Age[a=t]"))))

    pool_kind = draw(st.sampled_from(("none", "m", "a", "q")))
    if pool_kind in {"m", "a"}:
        kernel_size = draw(
            st.integers(min_value=1, max_value=min(4, min(spatial_shape)))
        )
        uses_default_stride = draw(st.booleans())
        stride = (
            kernel_size
            if uses_default_stride
            else draw(st.integers(min_value=1, max_value=3))
        )
        padding = draw(st.integers(min_value=0, max_value=min(1, kernel_size // 2)))
        arguments = [f"k={kernel_size}"]
        if not uses_default_stride:
            arguments.append(f"s={stride}")
        if padding:
            arguments.append(f"p={padding}")
        parts.append(f"P{pool_kind}[{','.join(arguments)}]")
        spatial_shape = [
            (size + 2 * padding - kernel_size) // stride + 1 for size in spatial_shape
        ]
    elif pool_kind == "q":
        if draw(st.booleans()):
            output_size = draw(st.integers(min_value=1, max_value=3))
            parts.append(f"Pq[{output_size}]")
            spatial_shape = [output_size] * len(spatial_shape)
        else:
            targets: list[str] = []
            resolved_targets: list[int] = []
            for dimension, (input_size, current_size) in enumerate(
                zip(input_spatial_shape, spatial_shape, strict=True),
                start=1,
            ):
                target = draw(
                    st.sampled_from(
                        (
                            (str(dimension), dimension),
                            (f"s{dimension}", input_size),
                            (f"s{dimension}/2", input_size // 2),
                            ("n", current_size),
                        )
                    )
                )
                targets.append(target[0])
                resolved_targets.append(target[1])
            parts.append(f"Pq[{':'.join(targets)}]")
            spatial_shape = resolved_targets

    if draw(st.booleans()):
        parts.append(draw(st.sampled_from(("D[p=0.2]", "Ds[p=0.2]"))))
    return "".join(parts), spatial_shape


@st.composite
def _linear_architectures(draw: st.DrawFn) -> ArchitectureCase:
    input_width = draw(st.integers(min_value=2, max_value=32))
    output_width = draw(st.integers(min_value=1, max_value=8))
    hidden_count = draw(st.integers(min_value=0, max_value=3))
    parts: list[str] = []
    for _ in range(hidden_count):
        explicit_width = str(draw(st.integers(min_value=1, max_value=32)))
        divisor = draw(st.integers(min_value=1, max_value=input_width))
        fine_scale = "d*0.125" if input_width >= 8 else "d*0.5"
        width = draw(
            st.sampled_from(
                (
                    explicit_width,
                    "d",
                    "o",
                    "d*1.5",
                    "d*10",
                    fine_scale,
                    f"d/{divisor}",
                    f"{explicit_width}*2",
                )
            )
        )
        parts.append(f"L[{width}]{_linear_modifiers(draw)}")
    parts.append("L[o]")
    return "".join(parts), input_width, output_width


@st.composite
def _conv_architectures(draw: st.DrawFn) -> ArchitectureCase:
    spatial_rank = draw(st.integers(min_value=1, max_value=3))
    input_channels = draw(st.integers(min_value=1, max_value=4))
    spatial_shape = draw(
        st.lists(
            st.integers(min_value=4, max_value=16),
            min_size=spatial_rank,
            max_size=spatial_rank,
        )
    )
    input_spatial_shape = tuple(spatial_shape)
    input_shape = (input_channels, *input_spatial_shape)
    output_width = draw(st.integers(min_value=1, max_value=8))
    conv_count = draw(st.integers(min_value=1, max_value=3))
    parts: list[str] = []

    for _ in range(conv_count):
        padding = draw(st.integers(min_value=0, max_value=2))
        maximum_kernel = min(5, min(size + 2 * padding for size in spatial_shape))
        kernel_size = draw(st.integers(min_value=1, max_value=maximum_kernel))
        stride = draw(st.integers(min_value=1, max_value=3))
        explicit_channels = str(draw(st.integers(min_value=1, max_value=8)))
        output_channels = draw(
            st.sampled_from(
                (
                    explicit_channels,
                    "c",
                    "o",
                    "c*2",
                    "s1/2",
                )
            )
        )
        arguments = [output_channels, f"k={kernel_size}"]
        if stride != 1:
            arguments.append(f"s={stride}")
        if padding:
            arguments.append(f"p={padding}")
        parts.append(f"C[{','.join(arguments)}]")
        spatial_shape = [
            (size + 2 * padding - kernel_size) // stride + 1 for size in spatial_shape
        ]
        modifiers, spatial_shape = _conv_modifiers(
            draw,
            spatial_shape,
            input_spatial_shape,
        )
        parts.append(modifiers)

    parts.append("F")
    hidden_count = draw(st.integers(min_value=0, max_value=2))
    for _ in range(hidden_count):
        width = draw(st.integers(min_value=1, max_value=32))
        parts.append(f"L[{width}]{_linear_modifiers(draw)}")
    parts.append("L[o]")
    return "".join(parts), input_shape, output_width


def _architecture_cases() -> st.SearchStrategy[ArchitectureCase]:
    return st.one_of(_linear_architectures(), _conv_architectures())


@st.composite
def _invalid_architectures(draw: st.DrawFn) -> InvalidArchitectureCase:
    nnstring, input_dimensions, output_width = draw(_architecture_cases())
    mutation = draw(
        st.sampled_from(("reserved", "component", "enum", "named-key", "named-value"))
    )
    if mutation == "reserved":
        character = draw(st.sampled_from(tuple("()0123456789")))
        return (
            f"{character}{nnstring}",
            input_dimensions,
            output_width,
            ParseError,
        )
    if mutation == "component":
        return f"X{nnstring}", input_dimensions, output_width, ParseError
    if mutation == "enum":
        return f"Azz{nnstring}", input_dimensions, output_width, ParseError
    if mutation == "named-key":
        return f"B[z=T]{nnstring}", input_dimensions, output_width, ArgumentError
    return f"D[p=bad]{nnstring}", input_dimensions, output_width, ArgumentError


@st.composite
def _canonical_params(draw: st.DrawFn) -> dict[str, str | None]:
    params: dict[str, str | None] = {}
    block_index = 1
    conv_count = draw(st.integers(min_value=0, max_value=2))
    for _ in range(conv_count):
        params[f"C{block_index}"] = draw(
            st.sampled_from(
                (
                    "4,k=1",
                    "6,k=3,p=1",
                    "8,k=2,s=2",
                    "c*2,k=3,p=1",
                    "o,k=1",
                )
            )
        )
        if draw(st.booleans()):
            params[f"B{block_index}"] = draw(st.sampled_from(("", "a=F")))
        if draw(st.booleans()):
            params[f"A{block_index}"] = draw(st.sampled_from(("re", "ta", "lr[n=0.2]")))
        if draw(st.booleans()):
            params[f"P{block_index}"] = draw(
                st.sampled_from(("m,k=2", "a,k=2,s=1", "q,1", "q,s1/2:n"))
            )
        if draw(st.booleans()):
            params[f"D{block_index}"] = draw(st.sampled_from(("p=0.2", "s,p=0.2")))
        block_index += 1

    hidden_count = draw(st.integers(min_value=0, max_value=3))
    for _ in range(hidden_count):
        explicit_width = str(draw(st.integers(min_value=1, max_value=32)))
        params[f"L{block_index}"] = draw(
            st.sampled_from((explicit_width, "d", "d*10", "d*0.125", "d/3", "o*2"))
        )
        if draw(st.booleans()):
            params[f"B{block_index}"] = draw(st.sampled_from(("", "a=F")))
        if draw(st.booleans()):
            params[f"A{block_index}"] = draw(st.sampled_from(("re", "ta", "lr[n=0.2]")))
        if draw(st.booleans()):
            params[f"D{block_index}"] = "p=0.2"
        block_index += 1

    params[f"L{block_index}"] = "o"
    return params


def test_documented_terminal_sets_match_metadata() -> None:
    assert tuple(bolt_meta) == COMPONENT_CODES
    assert tuple(bolt_meta["A"]["enum"]) == ACTIVATION_CODES
    assert tuple(bolt_meta["P"]["enum"]) == POOL_CODES
    assert {
        component_code: _metadata_named_keys(component_code)
        for component_code in NAMED_ARGUMENT_KEYS
    } == NAMED_ARGUMENT_KEYS


def test_metadata_declares_each_argument_value_class() -> None:
    value_classes: set[str] = set()

    for component_code in NAMED_ARGUMENT_KEYS:
        argument_metadata = _effective_metadata(component_code).get("arg", {})
        for fixed_metadata in argument_metadata.get("fixed", ()):
            assert isinstance(fixed_metadata, dict)
            value_classes.add(fixed_metadata["value_class"])
        for named_metadata in argument_metadata.get("named", {}).values():
            value_classes.add(named_metadata["value_class"])

    assert value_classes == {"geometry", "option", "size"}


def test_empty_component_stream_parses_and_builds() -> None:
    assert parse_component("") == []
    assert len(build("", 8, 2)) == 0


@pytest.mark.parametrize(
    "nnstring",
    ["Are[]", "Asi[]", "Ata[]", "Ats[]", "Asn[]", "Alg[]", "F[]"],
)
def test_argumentless_components_reject_argument_lists(nnstring: str) -> None:
    with pytest.raises(ParseError):
        parse_component(nnstring)


@pytest.mark.parametrize(
    ("nnstring", "out_features"),
    [
        ("L[o*2]", 6),
        ("L[4*1.5]", 6),
        ("L[d/3]", 2),
        ("L[d*10]", 80),
        ("L[d*0.125]", 1),
    ],
)
def test_size_expressions_accept_general_operators_and_multipliers(
    nnstring: str,
    out_features: int,
) -> None:
    assert build(nnstring, 8, 3)[0].out_features == out_features


def test_params_inverse_defers_argument_resolution() -> None:
    nnstring = "L[not-a-width]L[o]"

    assert to_params(nnstring) == {"L1": "not-a-width", "L2": "o"}
    with pytest.raises(ArgumentError):
        build(nnstring, 8, 2)


@pytest.mark.parametrize(
    ("nnstring", "input_dimensions", "output_width"),
    DOCUMENTED_EXAMPLES,
)
def test_builds_every_grammar_example(
    nnstring: str,
    input_dimensions: InputDimensions,
    output_width: int,
) -> None:
    assert isinstance(build(nnstring, input_dimensions, output_width), nn.Sequential)


@pytest.mark.parametrize(
    ("nnstring", "input_dimensions", "error_type"),
    [
        ("L[d,64]", 8, ArgumentError),
        ("1L[o]", 8, ParseError),
        ("(L[o])", 8, ParseError),
        ("X[o]", 8, ParseError),
        ("Azz", 8, ParseError),
        ("D[x=0.5]", 8, ArgumentError),
        ("D[p=bad]", 8, ArgumentError),
        ("Age[a=tanh]", 8, ArgumentError),
        ("L[d", 8, ParseError),
        ("L", 8, ParseError),
        ("C[4]", (3, 8), ArgumentError),
        ("Pq", (3, 8), ParseError),
        ("L[4]", (3, 8), ArgumentError),
        ("C[4,k=3]", 8, ArgumentError),
        ("Pm[k=2]", 8, ArgumentError),
        ("Ds", 8, ArgumentError),
        ("L[c]", 8, ArgumentError),
        ("L[s1]", 8, ArgumentError),
        ("FL[s2]", (3, 8), ArgumentError),
        ("FL[s3]", (3, 8, 9), ArgumentError),
        ("Pq[4:2]", (3, 8), ArgumentError),
        ("Pq[4:2:1]", (3, 8, 9), ArgumentError),
        ("Pq[4:2]", (3, 8, 9, 10), ArgumentError),
        ("L[d*2/3]", 8, ArgumentError),
        ("Pq[1:2:3:4]", (3, 8, 9, 10), ArgumentError),
        ("C[4,k=c*2]", (3, 8), ArgumentError),
        ("C[4,k=3]", (3, 2), ArgumentError),
        ("C[4,k=3,p=0]", (3, 8), ArgumentError),
    ],
)
def test_documented_invalid_strings_raise_exact_exception_type(
    nnstring: str,
    input_dimensions: InputDimensions,
    error_type: type[NNBoltError],
) -> None:
    with pytest.raises(error_type) as raised:
        build(nnstring, input_dimensions, 2)

    assert type(raised.value) is error_type


@given(_architecture_cases())
def test_generated_valid_architectures_parse_and_build(
    case: ArchitectureCase,
) -> None:
    nnstring, input_dimensions, output_width = case
    components = parse_component(nnstring)
    model = build(nnstring, input_dimensions, output_width)

    assert len(model) == len(components)


@given(_invalid_architectures())
def test_generated_invalid_architectures_raise_documented_errors(
    case: InvalidArchitectureCase,
) -> None:
    nnstring, input_dimensions, output_width, error_type = case
    with pytest.raises(error_type) as raised:
        build(nnstring, input_dimensions, output_width)

    assert type(raised.value) is error_type
    assert isinstance(raised.value, NNBoltError)


@given(_canonical_params())
def test_generated_params_round_trip(params: dict[str, str | None]) -> None:
    assert to_params(bolt_from_params(params)) == params


@given(_architecture_cases())
def test_generated_canonical_strings_round_trip(case: ArchitectureCase) -> None:
    nnstring, _, _ = case
    params = cast(dict[str, str | None], to_params(nnstring))

    assert bolt_from_params(params) == nnstring
