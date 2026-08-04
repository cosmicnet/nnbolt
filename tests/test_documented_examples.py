"""Verify the examples published in the user documentation."""

import re
from pathlib import Path

QUICKSTART_EXAMPLE = """\
import torch

import nnbolt

architecture = "L[d*2]AreL[o]"

nnbolt.validate(architecture, input_dim=10, output_dim=3)
model = nnbolt.build(architecture, input_dim=10, output_dim=3)
description = nnbolt.describe(
    architecture,
    input_dim=10,
    output_dim=3,
)
params = nnbolt.to_params(architecture)
restored = nnbolt.from_params(params)

batch = torch.zeros(4, 10)
assert model(batch).shape == (4, 3)
assert description.splitlines() == [
    "Linear(10, 20)",
    "ReLU",
    "Linear(20, 3)",
]
assert params == {"L1": "d*2", "A1": "re", "L2": "o"}
assert restored == architecture
"""

SHAPED_INPUT_EXAMPLE = """\
import torch

from nnbolt import build, describe

architecture = "C[c*2,k=3]Pqa[s1/2:n]FL[o]"
input_shape = (3, 16, 20)

model = build(architecture, input_shape=input_shape, output_dim=2)
description = describe(architecture, input_shape=input_shape, output_dim=2)

batch = torch.zeros(4, 3, 16, 20)
assert model(batch).shape == (4, 2)
assert description.splitlines() == [
    "Conv2d(3, 6) [kernel_size=3]",
    "AdaptiveAvgPool2d((8, 18))",
    "Flatten",
    "Linear(864, 2)",
]
"""


def test_quickstart_example() -> None:
    exec(QUICKSTART_EXAMPLE)


def test_shaped_input_example() -> None:
    exec(SHAPED_INPUT_EXAMPLE)


def test_published_code_blocks_match_tested_examples() -> None:
    root = Path(__file__).parents[1]
    pattern = r"```[^\n]*\n(.*?)```"
    readme_blocks = re.findall(
        pattern,
        (root / "README.md").read_text(encoding="utf-8"),
        flags=re.DOTALL,
    )
    usage_blocks = re.findall(
        pattern,
        (root / "docs" / "usage.md").read_text(encoding="utf-8"),
        flags=re.DOTALL,
    )

    assert readme_blocks == [QUICKSTART_EXAMPLE]
    assert usage_blocks == [QUICKSTART_EXAMPLE, SHAPED_INPUT_EXAMPLE]
