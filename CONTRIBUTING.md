# Contributing to NNBOLT

Thank you for your interest in improving NNBOLT. Contributions of every size are
welcome: bug reports, feature proposals, documentation fixes, and code. This project
follows its [code of conduct](CODE_OF_CONDUCT.md); by participating you agree to uphold
it.

## Reporting a bug

Open a GitHub issue. NNBOLT bugs are unusually easy to make reproducible, because almost
every behavior is determined by one architecture string and two numbers. Please include:

- the architecture string,
- the `input_dim` or `input_shape` value and the `output_dim` value,
- what you expected and what happened instead, with the full error message if there was
  one,
- your Python, NNBOLT, and PyTorch versions.

## Proposing a feature or language change

Open a GitHub issue describing the problem before writing any code, and wait for
maintainer feedback. This matters most for the notation itself: the
[grammar](docs/grammar.md) is the normative definition of the language, every v0.1
string is guaranteed to remain valid in later versions, and syntax is already reserved
for planned extensions. Changes to the language surface therefore need explicit design
approval first, and a pull request that changes notation without an agreed issue will be
declined regardless of its quality. Library-internal improvements such as performance,
error messages, and documentation have a much lower bar, but an issue first is still the
fastest route to a merged change.

## Improving documentation

Typo fixes and small clarifications are welcome directly as pull requests. Larger
documentation changes benefit from an issue first.

## Contributing code

1. Agree the scope in an issue, as described above.
2. Fork the repository and create a branch for your change.
3. Install the development environment with `python -m pip install -e .[dev]`.
4. Make the change, keeping it focused on the agreed scope. Add tests for new public
   behavior and regression tests for fixes; total coverage stays at 100%. Match the
   existing style, including complete NumPyDoc docstrings and lines that fill toward the
   88-column limit. Do not add, remove, or update dependencies without explicit
   maintainer approval.
5. Run the quality gates below; all must pass.
6. Open a pull request that links the issue and describes the change. Update the
   documentation when behavior is user-visible, and add an entry under
   `## [Unreleased]` in [`CHANGELOG.md`](CHANGELOG.md).

The maintainer reviews every pull request. History is linear and maintainer-committed,
so a merged change may land as a curated commit crediting you. NNBOLT is a solo research
project, so review is best-effort.

## Commit hooks

Run `pre-commit install` from the repository root to enable the hooks. They remove
trailing whitespace, fix final newlines, check YAML, flag large new files, and run
mypy. Ruff checks and formats Python files in `src` and `tests`, and NumPyDoc checks
docstrings in `src`. A commit that touches Python files runs the full test suite.

If a hook stops a commit, check `git diff` first. The hook may already have fixed the
problem. Review the changes, stage the corrected files again, and retry the commit.

## Quality gates

Run these five gates from the repository root:

```powershell
ruff check src tests
```

```powershell
ruff format --check src tests
```

```powershell
mypy src tests
```

```powershell
pytest
```

```powershell
python -m numpydoc lint --config . `
    (Get-ChildItem -LiteralPath src -Recurse -Filter *.py)
```

In a POSIX shell (macOS, Linux), run the docstring gate as:

```bash
python -m numpydoc lint --config . $(find src -name '*.py')
```

Documentation changes must also pass the warnings-as-errors build:

```powershell
sphinx-build -W -b html docs docs/_build/html
```

Do not lower coverage, typing, lint, or warning thresholds to make a gate pass.

Continuous integration runs all of these gates on every push and pull request, and runs
the test suite on Ubuntu, Windows, and macOS with Python 3.10 through 3.14.

## AI-assisted contributions

AI assistance is welcome under the same discipline this project applies to itself. If AI
tools wrote or shaped part of your contribution:

1. Agree the scope in an issue first, as for any change.
2. Include the complete prompt or instructions you gave the tool in the pull request
   description, mirroring this project's practice of publishing its specifications
   before implementation begins.
3. Review and understand every line you submit; you are responsible for it exactly as if
   you had typed it.
4. Disclose the tool and model in the pull request, append a line to
   [`AI_USAGE.md`](AI_USAGE.md) in its existing format, and add the matching
   `Co-Authored-By` trailer to your commit.

Undisclosed AI-generated submissions are rejected.

## How this project is developed

NNBOLT itself develops from committed specifications: each work order is published in
[`docs/work-orders/`](docs/work-orders/) before implementation begins, implementations
receive independent review, and only the human owner writes git history. The
[roadmap](docs/ROADMAP.md) is the plan of record, and human direction is recorded in
[`docs/STEERING.md`](docs/STEERING.md). External contributions follow the lighter
process above, but the same principles apply: agreed scope before code, tests and gates
before merge, and disclosed AI assistance.
