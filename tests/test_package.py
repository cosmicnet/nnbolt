"""Verify package-level imports, exceptions, and typing metadata."""

import subprocess
import sys
from pathlib import Path

import pytest

import nnbolt
from nnbolt import (
    ArgumentError,
    BuildError,
    NNBoltError,
    ParamsError,
    ParseError,
    bolt_from_params,
    parse_arg,
    parse_component,
    to_params,
)


@pytest.mark.parametrize(
    "error_type",
    [NNBoltError, ParseError, ArgumentError, BuildError, ParamsError],
)
def test_exception_hierarchy(error_type: type[NNBoltError]) -> None:
    assert issubclass(error_type, NNBoltError)
    assert issubclass(error_type, ValueError)


def test_parse_component_raises_parse_error() -> None:
    with pytest.raises(ParseError, match="Unrecognized component 'X'"):
        parse_component("X")


def test_parse_arg_raises_argument_error() -> None:
    metadata = {"name": "Example", "arg": {"fixed": [r"[a-z]$"]}}

    with pytest.raises(ArgumentError, match="Unknown argument value 'x'"):
        parse_arg("x", metadata, 8, 2)


def test_bolt_from_params_raises_params_error() -> None:
    with pytest.raises(ParamsError, match="Final layer must go to o"):
        bolt_from_params({"L1": "8"})


def test_to_params_is_exported_from_package() -> None:
    assert to_params("L[o]") == {"L1": "o"}


def test_torch_free_package_features_work_in_subprocess() -> None:
    script = """
import sys

sys.modules["torch"] = None

import nnbolt

assert nnbolt.parse_component("L[o]") == [{"type": "L", "arg": "o"}]
assert nnbolt.bolt_from_params({"L1": "o"}) == "L[o]"
assert nnbolt.to_params("L[o]") == {"L1": "o"}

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
