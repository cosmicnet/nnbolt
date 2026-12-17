# Usage

Use Python 3.10 or later in an isolated environment. Run `python -m pip install nnbolt`
to install NNBOLT and its PyTorch dependency. For development, run
`python -m pip install -e .` from the repository root instead.

## Quickstart

An architecture can be validated without building it, built as a `torch.nn.Sequential`,
described with resolved dimensions, and projected into flat parameters.

```python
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
```

Reading the string: `L[d*2]` is a linear layer at twice the input width, `Are` is a ReLU
activation, and `L[o]` is the output layer. The adaptive hidden width responds to the
original input width. The output width is supplied separately when the architecture is
validated, described, or built.

`validate`, `parse`, `describe`, `to_params`, and `from_params` are available without
importing PyTorch. Only model construction through `build` requires PyTorch.

## Shaped inputs

Pass the shape of one sample with `input_shape` for sequence, image, or volumetric data.
The running rank selects the applicable PyTorch layer family.

```python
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
```

Reading the string: `C[c*2,k=3]` is a convolution with twice the input's channel count
and kernel size 3, `Pqa[s1/2:n]` adaptively pools the first spatial dimension to half
its original extent while keeping the second, and `FL[o]` flattens into the output
layer. The rank of the input shape selects the 2d layer family.

Descriptions are intended for humans and are not part of the stable language contract.
Validation errors identify the failing component and its location in the source
architecture.

## Language reference

See the [NNBOLT grammar](grammar.md) for the complete normative language definition,
flat parameter encoding, error classes, and stability policy. This usage guide is
informal and does not replace that definition.
