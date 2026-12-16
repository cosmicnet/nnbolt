# NNBOLT

NNBOLT is a compact notation and Python library for neural network architectures. It
lets one architecture string validate, describe, store, and build a PyTorch model.
Input-adaptive sizes let the same string respond to the input instead of hard-coding
every layer width.

NNBOLT is designed and developed by Lyle Hopkins.

## Install from source

Use Python 3.10 or later. From the repository root, run `python -m pip install -e .` in
an isolated environment. This installs NNBOLT and its PyTorch dependency from the
checked-out source. NNBOLT is not yet published on PyPI.

## Quickstart

This example validates an adaptive architecture, builds it, describes its resolved
layers, and converts it to and from flat parameters.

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
activation, and `L[o]` is the output layer. The symbols `d` and `o` bind to the input
and output widths supplied at the call, so the same string adapts to other sizes.
Descriptions are intended for people and are not part of the stable language contract.

The [usage guide](docs/usage.md) expands this example for shaped inputs and
rank-selected layer families.

## Features

- Input-adaptive symbols and size expressions.
- Layer families selected from the running shape rank.
- Errors located within the original architecture string.
- Parsing, validation, description, and parameter conversion without PyTorch.
- Conversion between architecture strings and flat parameter dictionaries, so grid
  searches and experiment records can hold architectures as plain keyed values.

## Supported versions

- Python 3.10 or later.
- PyTorch 2.0 or later; the test suite covers 2.3 onward. An architecture builds on any
  installed version that provides its layers and arguments. One that needs a newer
  PyTorch raises a `BuildError` naming what is missing.
- The executable completeness inventory is pinned to PyTorch 2.13.

PyTorch 2.13 is the inventory version, not the minimum supported version. The inventory
is recorded in [`tests/test_completeness.py`](tests/test_completeness.py).

## Language definition

The [NNBOLT grammar](docs/grammar.md) is the single normative definition of the
architecture language and flat parameter encoding. Other documentation provides informal
examples and links back to that definition.

## Development

NNBOLT is a notation and library designed and developed by Lyle Hopkins manually, then
extended later with AI support. Development uses spec-first work orders with independent
review and human-only git history changes. AI assistance is used under human review and
is disclosed in [`AI_USAGE.md`](AI_USAGE.md). Human direction and corrections are
recorded in [`docs/STEERING.md`](docs/STEERING.md). The plan of record is
[`docs/ROADMAP.md`](docs/ROADMAP.md).

## Acknowledgements

NNBOLT was developed as part of a DPhil project at the University of Oxford, funded
through a UKRI BBSRC and Novo Nordisk iCASE studentship.

## License

NNBOLT is released under the BSD 3-Clause License; see [`LICENSE.txt`](LICENSE.txt).
