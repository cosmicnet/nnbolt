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
from conftest import require_rms_norm
from hypothesis import given, settings
from hypothesis import strategies as st

from nnbolt import (
    ArgumentError,
    NNBoltError,
    ParseError,
    bolt_meta,
    build,
    from_params,
    parse,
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


def _build_architecture(
    nnstring: str,
    input_dimensions: InputDimensions,
    output_width: int,
) -> nn.Sequential:
    if isinstance(input_dimensions, int):
        return build(nnstring, input_dim=input_dimensions, output_dim=output_width)
    return build(nnstring, input_shape=input_dimensions, output_dim=output_width)


COMPONENT_CODES = (
    "L",
    "B",
    "A",
    "D",
    "C",
    "P",
    "F",
    "T",
    "U",
    "N",
    "E",
    "Z",
    "S",
    "K",
    "I",
)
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
    "gl",
    "th",
    "smi",
    "sx",
)
POOL_CODES = ("m", "a", "qa", "qm", "p", "f")
NAMED_ARGUMENT_KEYS = {
    "L": ("b",),
    "B": ("e", "m", "a", "t"),
    "Bs": ("e", "m", "a", "t"),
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
    "Agl": ("d",),
    "Ath": ("t", "v", "i"),
    "Asmi": ("d",),
    "Asx": (),
    "D": ("p", "i"),
    "Ds": ("p", "i"),
    "Da": ("p", "i"),
    "Das": ("p", "i"),
    "C": ("k", "s", "p", "d", "g", "b", "m"),
    "Pm": ("k", "s", "p", "d", "c"),
    "Pa": ("k", "s", "p", "c", "u", "v"),
    "Pqa": (),
    "Pqm": (),
    "Pp": ("k", "s", "c"),
    "Pf": ("k", "t", "r"),
    "F": (),
    "Fu": (),
    "T": ("k", "s", "p", "u", "g", "b", "d"),
    "U": ("z", "m", "a"),
    "Up": (),
    "Uu": (),
    "Nla": ("e", "a", "b"),
    "Ngr": ("e", "a", "b"),
    "Nin": ("e", "m", "a", "t", "b"),
    "Nlo": ("a", "b", "k"),
    "Nrm": ("e", "a"),
    "E": ("v", "i", "x", "n", "q", "s"),
    "Zz": (),
    "Zr": (),
    "Ze": (),
    "Zc": (),
    "Zf": ("v",),
    "S": (),
    "Ku": ("k", "d", "p", "s"),
    "Kf": ("z", "k", "d", "p", "s"),
    "I": (),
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
        "C[64,k=3,p=1]BArePqa[1]FL[128]AreD[p=0.5]L[o]",
        (3, 32, 32),
        10,
    ),
    ("C[16,k=3]BArePm[k=2]FL[o]", (8, 64), 4),
    ("C[8,k=3,p=1]BArePqa[2]FL[o]", (2, 8, 8, 8), 3),
    ("C[c*2,k=3]Pqa[s1/2:n]FL[o]", (3, 16, 20), 2),
    ("Pqa[4:2]", (3, 16, 20), 2),
    ("C[4,k=3:5]", (3, 8, 10), 2),
    ("C[4,k=3,p=s]", (3, 8, 10), 2),
    ("T[4,k=3,s=2,p=1,u=1]", (2, 5), 2),
    ("U[2.0]", (3, 4, 5), 2),
    ("U[2]", (3, 4, 5), 2),
    ("U[z=6:7,m=b,a=F]", (3, 4, 5), 2),
    ("Up[2]", (8, 4, 5), 2),
    ("Uu[2]", (2, 8, 10), 2),
    ("Nla[2]", (4, 5, 6), 2),
    ("Ngr[1]", (4, 5, 6), 2),
    ("Nin", (4, 5, 6), 2),
    ("Nlo[3]", (4, 5, 6), 2),
    ("Nrm", (4, 5, 6), 2),
    ("Bs", (4, 5, 6), 2),
    ("E[d,v=20]FL[o]", 5, 2),
    ("Agl[d=1]Ath[t=0.0,v=-1.0]Asmi[d=0]", (4, 6), 2),
    ("Asx", (4, 6, 7), 2),
    ("Da[p=0.2]", 4, 2),
    ("Das[p=0.2]", (4, 6), 2),
    ("Pqm[2]", (3, 6, 7), 2),
    ("Pp[2.0,k=2]", (3, 6, 7), 2),
    ("Pf[k=2,r=0.5:0.5]", (3, 6, 8), 2),
    ("Zz[1:2]", (3, 6, 7), 2),
    ("Zr[1:1:2:2]", (3, 6, 7), 2),
    ("Ze[1]", (3, 6, 7), 2),
    ("Zc[1]", (3, 6, 7), 2),
    ("Zf[1,v=-0.5]", (3, 6, 7), 2),
    ("S[3]", (6, 4), 2),
    ("Ku[k=2]", (3, 4, 5), 2),
    ("Kf[z=4:5,k=2]", (12, 12), 2),
    ("I", (3, 4), 2),
    ("F[1,2]", (2, 3, 4), 2),
    ("Fu[1,2:2]", (3, 4), 2),
    ("C[4,k=3]FL[d/c]", (3, 8, 8), 2),
    ("Pqa[n]", (3, 8), 2),
    ("Fu[0,2:2:2:2]", (16,), 2),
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


def _geometry_value(values: list[int], is_per_dimension: bool) -> str:
    """Render scalar or per-dimension geometry for an architecture string.

    Parameters
    ----------
    values : list[int]
        One generated value per spatial dimension.
    is_per_dimension : bool
        Whether to retain each dimension instead of using the shared value.

    Returns
    -------
    str
        Scalar or colon-separated geometry text.
    """
    if is_per_dimension:
        return ":".join(map(str, values))
    return str(values[0])


def _sliding_output_size(
    size: int,
    kernel_size: int,
    stride: int,
    padding: int,
    dilation: int,
    *,
    has_ceil_mode: bool,
) -> int:
    """Calculate one sliding-window output size with PyTorch semantics.

    Parameters
    ----------
    size : int
        Entering spatial size.
    kernel_size : int
        Window size.
    stride : int
        Distance between window starts.
    padding : int
        Symmetric implicit padding.
    dilation : int
        Spacing between window elements.
    has_ceil_mode : bool
        Whether to use ceiling division and the final-window adjustment.

    Returns
    -------
    int
        Propagated spatial size.
    """
    numerator = size + 2 * padding - dilation * (kernel_size - 1) - 1
    if not has_ceil_mode:
        return numerator // stride + 1
    output_size = -(-numerator // stride) + 1
    if (output_size - 1) * stride >= size + padding:
        output_size -= 1
    return output_size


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
    # Extends one conv block with optional norm/activation/pool/dropout text,
    # mirroring the engine's shape propagation so the caller always knows the
    # running spatial shape for whatever it emits next.
    parts: list[str] = []
    if draw(st.booleans()):
        parts.append(draw(st.sampled_from(("B", "B[e=0.001]", "B[a=F]"))))
    if draw(st.booleans()):
        parts.append(draw(st.sampled_from(("Are", "Ata", "Age[a=t]"))))

    pool_kind = draw(st.sampled_from(("none", "m", "a", "qa")))
    if pool_kind in {"m", "a"}:
        is_per_dimension = len(spatial_shape) > 1 and draw(st.booleans())
        if pool_kind == "m":
            if is_per_dimension:
                dilations = draw(
                    st.lists(
                        st.integers(min_value=1, max_value=2),
                        min_size=len(spatial_shape),
                        max_size=len(spatial_shape),
                    )
                )
            else:
                dilation = draw(st.integers(min_value=1, max_value=2))
                dilations = [dilation] * len(spatial_shape)
        else:
            dilations = [1] * len(spatial_shape)

        # Cap each kernel by the dilated extent that still fits its axis, so
        # every drawn window is valid by construction.
        kernel_sizes = [
            draw(
                st.integers(
                    min_value=1,
                    max_value=min(4, (size - 1) // dilation + 1),
                )
            )
            for size, dilation in zip(spatial_shape, dilations, strict=True)
        ]
        if not is_per_dimension:
            # A scalar value must fit every axis at once, so share the minimum.
            shared_kernel = min(kernel_sizes)
            kernel_sizes = [shared_kernel] * len(spatial_shape)
        if is_per_dimension:
            strides = draw(
                st.lists(
                    st.integers(min_value=1, max_value=3),
                    min_size=len(spatial_shape),
                    max_size=len(spatial_shape),
                )
            )
        else:
            stride = draw(st.integers(min_value=1, max_value=3))
            strides = [stride] * len(spatial_shape)
        # Zero padding keeps the window-collapse error unreachable here; the
        # conv strategy is the one that exercises padded arithmetic.
        paddings = [0] * len(spatial_shape)
        has_ceil_mode = draw(st.booleans())
        arguments = [f"k={_geometry_value(kernel_sizes, is_per_dimension)}"]
        arguments.append(f"s={_geometry_value(strides, is_per_dimension)}")
        arguments.append(f"p={_geometry_value(paddings, is_per_dimension)}")
        if pool_kind == "m":
            arguments.append(f"d={_geometry_value(dilations, is_per_dimension)}")
        arguments.append(f"c={'T' if has_ceil_mode else 'F'}")
        if pool_kind == "a":
            arguments.append(f"u={'T' if draw(st.booleans()) else 'F'}")
            if len(spatial_shape) >= 2 and draw(st.booleans()):
                arguments.append(f"v={draw(st.integers(min_value=1, max_value=4))}")
        parts.append(f"P{pool_kind}[{','.join(arguments)}]")
        spatial_shape = [
            _sliding_output_size(
                size,
                kernel_size,
                stride,
                padding,
                dilation,
                has_ceil_mode=has_ceil_mode,
            )
            for size, kernel_size, stride, padding, dilation in zip(
                spatial_shape,
                kernel_sizes,
                strides,
                paddings,
                dilations,
                strict=True,
            )
        ]
    elif pool_kind == "qa":
        if draw(st.booleans()):
            output_size = draw(st.integers(min_value=1, max_value=3))
            parts.append(f"Pqa[{output_size}]")
            spatial_shape = [output_size] * len(spatial_shape)
        else:
            # Draw each target as a (written text, resolved size) pair: s{i}
            # resolves against the original input while n keeps the current
            # running dim, so the pair keeps shape tracking truthful.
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
            parts.append(f"Pqa[{':'.join(targets)}]")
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
    # Co-generates an architecture string with a compatible input shape: every
    # draw bound honors a constraint the engine enforces at build time, so
    # generated cases are valid by construction.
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
        is_per_dimension = spatial_rank > 1 and draw(st.booleans())
        padding_kind = draw(st.sampled_from(("numeric", "valid", "same")))
        if is_per_dimension:
            dilations = draw(
                st.lists(
                    st.integers(min_value=1, max_value=2),
                    min_size=spatial_rank,
                    max_size=spatial_rank,
                )
            )
        else:
            dilation = draw(st.integers(min_value=1, max_value=2))
            dilations = [dilation] * spatial_rank
        if padding_kind == "numeric":
            # Numeric padding stays below the axis size so reflect mode
            # remains legal; mode codes are only drawn for numeric padding.
            if is_per_dimension:
                paddings = [
                    draw(st.integers(min_value=0, max_value=min(2, size - 1)))
                    for size in spatial_shape
                ]
            else:
                padding = draw(
                    st.integers(
                        min_value=0,
                        max_value=min(2, min(spatial_shape) - 1),
                    )
                )
                paddings = [padding] * spatial_rank
        else:
            paddings = [0] * spatial_rank
        # Cap each kernel by the dilated extent that fits the padded axis; a
        # scalar value shares the minimum so one number fits every axis.
        kernel_sizes = [
            draw(
                st.integers(
                    min_value=1,
                    max_value=min(
                        5,
                        (size + 2 * padding - 1) // dilation + 1,
                    ),
                )
            )
            for size, padding, dilation in zip(
                spatial_shape,
                paddings,
                dilations,
                strict=True,
            )
        ]
        if not is_per_dimension:
            shared_kernel = min(kernel_sizes)
            kernel_sizes = [shared_kernel] * spatial_rank
        if padding_kind == "same":
            # Same padding is only defined for stride 1.
            strides = [1] * spatial_rank
        elif is_per_dimension:
            strides = draw(
                st.lists(
                    st.integers(min_value=1, max_value=3),
                    min_size=spatial_rank,
                    max_size=spatial_rank,
                )
            )
        else:
            stride = draw(st.integers(min_value=1, max_value=3))
            strides = [stride] * spatial_rank
        # Channel values exercise the input symbols alongside literals.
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
        arguments = [
            output_channels,
            f"k={_geometry_value(kernel_sizes, is_per_dimension)}",
            f"s={_geometry_value(strides, is_per_dimension)}",
        ]
        if padding_kind == "numeric":
            arguments.append(f"p={_geometry_value(paddings, is_per_dimension)}")
        elif padding_kind == "valid":
            arguments.append("p=v")
        else:
            arguments.append("p=s")
        arguments.append(f"d={_geometry_value(dilations, is_per_dimension)}")
        arguments.append(f"b={'T' if draw(st.booleans()) else 'F'}")
        if padding_kind == "numeric":
            arguments.append(f"m={draw(st.sampled_from(('z', 'r', 'e', 'c')))}")
        parts.append(f"C[{','.join(arguments)}]")
        # Mirror the engine's propagation; same padding is an identity.
        if padding_kind != "same":
            spatial_shape = [
                _sliding_output_size(
                    size,
                    kernel_size,
                    stride,
                    padding,
                    dilation,
                    has_ceil_mode=False,
                )
                for size, kernel_size, stride, padding, dilation in zip(
                    spatial_shape,
                    kernel_sizes,
                    strides,
                    paddings,
                    dilations,
                    strict=True,
                )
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


@st.composite
def _complete_conv_architectures(draw: st.DrawFn) -> ArchitectureCase:
    """Generate conv stacks containing the newly completed tractable families.

    Parameters
    ----------
    draw : st.DrawFn
        Hypothesis draw function.

    Returns
    -------
    ArchitectureCase
        Architecture string with compatible input and output bindings.
    """
    spatial_rank = draw(st.integers(min_value=1, max_value=3))
    spatial_shape = tuple(
        draw(
            st.lists(
                st.integers(min_value=3, max_value=8),
                min_size=spatial_rank,
                max_size=spatial_rank,
            )
        )
    )
    input_shape = (2, *spatial_shape)
    output_width = draw(st.integers(min_value=1, max_value=8))
    upsample = draw(st.sampled_from(("U[1.0]", "U[z=4]")))
    padding = draw(st.sampled_from(("Zz[1]", "Zr[1]", "Ze[1]", "Zc[1]")))
    # Nrm is drawn only where the pinned backend provides RMSNorm, keeping the
    # strategy runnable on the declared torch floor.
    normalization_options = ("Nla", "Ngr[1]", "Nin", "Nlo[3]") + (
        ("Nrm",) if hasattr(nn, "RMSNorm") else ()
    )
    normalization = draw(st.sampled_from(normalization_options))
    nnstring = f"C[4,k=1]T[4,k=1]{upsample}{padding}{normalization}FL[o]"
    return nnstring, input_shape, output_width


@st.composite
def _embedding_architectures(draw: st.DrawFn) -> ArchitectureCase:
    """Generate embedding-headed cases ending in a flattened linear head.

    Parameters
    ----------
    draw : st.DrawFn
        Hypothesis draw function.

    Returns
    -------
    ArchitectureCase
        Embedding architecture with compatible shape and output bindings.
    """
    input_width = draw(st.integers(min_value=2, max_value=12))
    output_width = draw(st.integers(min_value=1, max_value=8))
    vocabulary = draw(st.integers(min_value=4, max_value=32))
    embedding_width = draw(st.sampled_from(("d", "o", "4", "d*2")))
    return (
        f"E[{embedding_width},v={vocabulary}]FL[o]",
        input_width,
        output_width,
    )


def _representable_architecture_cases() -> st.SearchStrategy[ArchitectureCase]:
    """Return architecture cases supported by the flat parameter projection.

    Returns
    -------
    st.SearchStrategy[ArchitectureCase]
        Linear and convolutional parameter-block architectures.
    """
    return st.one_of(_linear_architectures(), _conv_architectures())


def _architecture_cases() -> st.SearchStrategy[ArchitectureCase]:
    """Return all generated buildable architecture families.

    Returns
    -------
    st.SearchStrategy[ArchitectureCase]
        Representable, completed-convolution, and embedding-headed cases.
    """
    return st.one_of(
        _representable_architecture_cases(),
        _complete_conv_architectures(),
        _embedding_architectures(),
    )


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
                    "6,k=3:5,p=1:2,d=2:1,b=F,m=r",
                    "8,k=3,p=s",
                )
            )
        )
        if draw(st.booleans()):
            params[f"B{block_index}"] = draw(st.sampled_from(("", "a=F")))
        if draw(st.booleans()):
            params[f"A{block_index}"] = draw(st.sampled_from(("re", "ta", "lr[n=0.2]")))
        if draw(st.booleans()):
            params[f"P{block_index}"] = draw(
                st.sampled_from(
                    (
                        "m,k=2",
                        "m,k=3:2,s=2:1,p=1:0,d=2:1,c=T",
                        "a,k=2,s=1",
                        "a,k=2:3,c=T,u=F,v=3",
                        "qa,1",
                        "qa,s1/2:n",
                    )
                )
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


def test_metadata_declares_complete_spatial_argument_constraints() -> None:
    convolution_arguments = bolt_meta["C"]["arg"]["named"]
    max_pool_arguments = bolt_meta["P"]["enum"]["m"]["arg"]["named"]
    average_pool_arguments = bolt_meta["P"]["enum"]["a"]["arg"]["named"]

    assert all(
        convolution_arguments[key]["per_dimension"] for key in ("k", "s", "p", "d")
    )
    assert all(max_pool_arguments[key]["per_dimension"] for key in ("k", "s", "p", "d"))
    assert all(average_pool_arguments[key]["per_dimension"] for key in ("k", "s", "p"))
    assert convolution_arguments["p"]["map"] == {"s": "same", "v": "valid"}
    assert convolution_arguments["p"]["map_per_dimension"] is False
    assert convolution_arguments["m"]["map"] == {
        "z": "zeros",
        "r": "reflect",
        "e": "replicate",
        "c": "circular",
    }
    assert average_pool_arguments["v"]["supported_ranks"] == (3, 4)


def test_empty_component_stream_parses_and_builds() -> None:
    assert parse("") == []
    assert len(build("", input_dim=8, output_dim=2)) == 0


@pytest.mark.parametrize(
    "nnstring",
    ["Are[]", "Asi[]", "Ata[]", "Ats[]", "Asn[]", "Alg[]", "F[]"],
)
def test_argumentless_components_reject_argument_lists(nnstring: str) -> None:
    with pytest.raises(ParseError):
        parse(nnstring)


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
    assert build(nnstring, input_dim=8, output_dim=3)[0].out_features == out_features


def test_params_inverse_defers_argument_resolution() -> None:
    nnstring = "L[not-a-width]L[o]"

    assert to_params(nnstring) == {"L1": "not-a-width", "L2": "o"}
    with pytest.raises(ArgumentError):
        build(nnstring, input_dim=8, output_dim=2)


@pytest.mark.parametrize(
    ("nnstring", "input_dimensions", "output_width"),
    DOCUMENTED_EXAMPLES,
)
def test_builds_every_grammar_example(
    nnstring: str,
    input_dimensions: InputDimensions,
    output_width: int,
) -> None:
    require_rms_norm(nnstring)
    assert isinstance(
        _build_architecture(nnstring, input_dimensions, output_width),
        nn.Sequential,
    )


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
        ("Pqa", (3, 8), ParseError),
        ("L[4]", (3, 8), ArgumentError),
        ("C[4,k=3]", 8, ArgumentError),
        ("Pm[k=2]", 8, ArgumentError),
        ("Ds", 8, ArgumentError),
        ("L[c]", 8, ArgumentError),
        ("L[s1]", 8, ArgumentError),
        ("FL[s2]", (3, 8), ArgumentError),
        ("FL[s3]", (3, 8, 9), ArgumentError),
        ("Pqa[4:2]", (3, 8), ArgumentError),
        ("Pqa[4:2:1]", (3, 8, 9), ArgumentError),
        ("Pqa[4:2]", (3, 8, 9, 10), ArgumentError),
        ("L[d*2/3]", 8, ArgumentError),
        ("Pqa[1:2:3:4]", (3, 8, 9, 10), ArgumentError),
        ("C[4,k=c*2]", (3, 8), ArgumentError),
        ("C[4,k=3]", (3, 2), ArgumentError),
        ("C[4,k=3:3:3]", (3, 8, 9), ArgumentError),
        ("C[4,k=3,p=s,s=2]", (3, 8), ArgumentError),
        ("C[4,k=3,p=s:1]", (3, 8, 9), ArgumentError),
        ("C[4,k=3,p=x]", (3, 8), ArgumentError),
        ("C[4,k=3,m=x]", (3, 8), ArgumentError),
        ("Pa[k=2,v=2]", (3, 8), ArgumentError),
        ("L[o,,b=F]", 8, ArgumentError),
        ("L[4,]", 8, ArgumentError),
        ("D[,p=0.5]", 8, ArgumentError),
        ("L[4,b=T,b=F]", 8, ArgumentError),
        ("L[d/100]", 64, ArgumentError),
        ("L[4]", 0, ArgumentError),
        ("C[9,k=3,g=2]", (4, 8, 8), ArgumentError),
        ("Pm[k=2,p=2]", (3, 8, 8), ArgumentError),
        ("Pa[k=1:1:3]", (1, 4, 4, 2), ArgumentError),
        ("Pf[k=2,t=5]", (1, 6, 6, 6), ArgumentError),
        ("Zc[7]", (2, 6, 6), ArgumentError),
        ("E[8,v=10,i=10]", 5, ArgumentError),
        ("U[2]", (2, 2, 2, 2, 2), ArgumentError),
        ("Nin", (3, 1), ArgumentError),
    ],
)
def test_documented_invalid_strings_raise_exact_exception_type(
    nnstring: str,
    input_dimensions: InputDimensions,
    error_type: type[NNBoltError],
) -> None:
    with pytest.raises(error_type) as raised:
        _build_architecture(nnstring, input_dimensions, 2)

    assert type(raised.value) is error_type


@given(_architecture_cases())
def test_generated_valid_architectures_parse_and_build(
    case: ArchitectureCase,
) -> None:
    nnstring, input_dimensions, output_width = case
    components = parse(nnstring)
    model = _build_architecture(nnstring, input_dimensions, output_width)

    assert len(model) == len(components)


@given(_invalid_architectures())
def test_generated_invalid_architectures_raise_documented_errors(
    case: InvalidArchitectureCase,
) -> None:
    nnstring, input_dimensions, output_width, error_type = case
    with pytest.raises(error_type) as raised:
        _build_architecture(nnstring, input_dimensions, output_width)

    assert type(raised.value) is error_type
    assert isinstance(raised.value, NNBoltError)


@given(_canonical_params())
def test_generated_params_round_trip(params: dict[str, str | None]) -> None:
    assert to_params(from_params(params)) == params


@given(_representable_architecture_cases())
def test_generated_canonical_strings_round_trip(case: ArchitectureCase) -> None:
    nnstring, _, _ = case
    params = cast(dict[str, str | None], to_params(nnstring))

    assert from_params(params) == nnstring
