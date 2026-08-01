"""Verify package-level imports, exceptions, and typing metadata."""

import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

import nnbolt
from nnbolt import (
    ArgumentError,
    BuildError,
    NNBoltError,
    ParamsError,
    ParseError,
    build,
    describe,
    from_params,
    parse,
    to_params,
    validate,
)


@pytest.mark.parametrize(
    "error_type",
    [NNBoltError, ParseError, ArgumentError, BuildError, ParamsError],
)
def test_exception_hierarchy(error_type: type[NNBoltError]) -> None:
    assert issubclass(error_type, NNBoltError)
    assert issubclass(error_type, ValueError)


def test_parse_raises_parse_error() -> None:
    with pytest.raises(ParseError, match="Unrecognized component 'X'"):
        parse("X")


def test_from_params_raises_params_error() -> None:
    with pytest.raises(ParamsError, match="Final layer must go to o"):
        from_params({"L1": "8"})


def test_to_params_is_exported_from_package() -> None:
    assert to_params("L[o]") == {"L1": "o"}


def test_unknown_package_attribute_raises_attribute_error() -> None:
    with pytest.raises(AttributeError, match="no attribute 'missing'"):
        # Bare access is required to exercise the package attribute hook.
        nnbolt.missing  # noqa: B018


def test_default_max_blocks_lives_in_params_module() -> None:
    assert nnbolt.params.DEFAULT_MAX_BLOCKS is None


@pytest.mark.parametrize("entry_point", [build, describe, validate])
def test_entry_points_reject_both_input_keywords(
    entry_point: Callable[..., object],
) -> None:
    with pytest.raises(ArgumentError, match="Exactly one"):
        entry_point(
            "L[o]",
            input_dim=8,
            input_shape=(8,),
            output_dim=2,
        )


@pytest.mark.parametrize("entry_point", [build, describe, validate])
def test_entry_points_reject_missing_input_keywords(
    entry_point: Callable[..., object],
) -> None:
    with pytest.raises(ArgumentError, match="Exactly one"):
        entry_point("L[o]", output_dim=2)


@pytest.mark.parametrize("entry_point", [build, describe, validate])
def test_entry_points_require_output_dim(
    entry_point: Callable[..., object],
) -> None:
    with pytest.raises(TypeError, match="output_dim"):
        entry_point("L[o]", input_dim=8)


@pytest.mark.parametrize("entry_point", [build, describe, validate])
def test_entry_points_are_keyword_only_after_nnstring(
    entry_point: Callable[..., object],
) -> None:
    with pytest.raises(TypeError):
        entry_point("L[o]", 8, 2)


def test_validate_returns_none_for_valid_architecture() -> None:
    # The explicit None return is the documented contract, so the test
    # deliberately uses the value of a None-returning call.
    result = validate(  # type: ignore[func-returns-value]
        "L[64]AreL[o]",
        input_dim=10,
        output_dim=1,
    )

    assert result is None


@pytest.mark.parametrize(
    ("nnstring", "error_type"),
    [
        ("X", ParseError),
        ("D[x=0.5]", ArgumentError),
        ("C[4,k=3]", ArgumentError),
    ],
)
def test_validate_propagates_parse_argument_and_shape_errors(
    nnstring: str,
    error_type: type[NNBoltError],
) -> None:
    if nnstring.startswith("C"):
        with pytest.raises(error_type):
            validate(nnstring, input_shape=(3, 2), output_dim=2)
    else:
        with pytest.raises(error_type):
            validate(nnstring, input_dim=8, output_dim=2)


def test_repeated_component_error_reports_failing_character_span() -> None:
    nnstring = "Agl[d=0]Agl[d=0]"
    message = (
        "Component 'GLU' requires an even size on sample dimension 0; received 1. "
        "Component starts at position 9. Input so far: 'Agl[d=0]Agl[d=0]'"
    )

    with pytest.raises(ArgumentError, match=re.escape(message)):
        validate(nnstring, input_dim=2, output_dim=1)


def test_documented_public_surface_example_runs() -> None:
    components = nnbolt.parse("L[64]AreL[o]")
    nnbolt.validate("L[64]AreL[o]", input_dim=10, output_dim=1)
    model = nnbolt.build("L[64]AreL[o]", input_dim=10, output_dim=1)
    model = nnbolt.build(
        "C[32,k=3]BArePqa[1]FL[o]",
        input_shape=(3, 32, 32),
        output_dim=10,
    )
    text = nnbolt.describe("L[64]AreL[o]", input_dim=10, output_dim=1)
    params = nnbolt.to_params("L[64]AreL[o]")
    nnstring = nnbolt.from_params(params)

    assert components
    assert model
    assert text
    assert nnstring == "L[64]AreL[o]"


def test_torch_free_package_features_work_in_subprocess() -> None:
    script = """
import sys

sys.modules["torch"] = None

import nnbolt

assert nnbolt.parse("L[o]") == [{"type": "L", "arg": "o"}]
assert nnbolt.from_params({"L1": "o"}) == "L[o]"
assert nnbolt.to_params("L[o]") == {"L1": "o"}
assert nnbolt.validate("L[o]", input_dim=8, output_dim=2) is None
assert nnbolt.describe("L[o]", input_dim=8, output_dim=2)
assert nnbolt.params.DEFAULT_MAX_BLOCKS is None

try:
    nnbolt.build
except ModuleNotFoundError as error:
    assert "torch" in str(error)
else:
    raise AssertionError("Accessing nnbolt.build imported without torch")
"""

    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )


def test_py_typed_exists_in_installed_package() -> None:
    assert nnbolt.__file__ is not None
    assert Path(nnbolt.__file__).with_name("py.typed").is_file()
