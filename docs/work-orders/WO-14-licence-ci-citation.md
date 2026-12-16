# WO-14: Licence, continuous integration, changelog, and citation metadata

Work order 14 of the NNBOLT development series. The work-order process is described in
`docs/work-orders/README.md`; the full sequence (WO-01 through WO-16) is in
`docs/ROADMAP.md`.

Proposed commit type: `chore:`

## Objective

Institutional approval for an open-source release is complete, and the University has
confirmed the copyright notice. This work order adds the BSD 3-Clause licence and the
package metadata that declares it; a continuous-integration workflow that runs every
quality gate on each push and pull request; a changelog; and citation metadata. It also
documents which PyTorch versions the test suite covers, repairs the pre-commit
configuration, and fixes the few lines that break the repository's text standards.
Library code under `src` does not change.

## Design rules (binding)

1. The licence is BSD 3-Clause (SPDX identifier `BSD-3-Clause`) in the standard text
   published by SPDX and the Open Source Initiative. The copyright notice is
   `Copyright (c) 2026, University of Oxford`. The licence file is `LICENSE.txt` at the
   repository root.
2. Package metadata declares the licence as PEP 639 specifies: an SPDX `license`
   expression and a `license-files` entry. No licence classifier is added, because PEP
   639 deprecates them. The build requirement becomes `hatchling>=1.27` so that every
   build understands these fields.
3. The PyTorch requirement stays `torch>=2.0`. An architecture builds on any installed
   version that provides its layers and arguments; only notation that the installed
   version lacks is refused, with `BuildError`. The suite covers torch 2.3 onward, the
   oldest version on which every layer in the notation exists apart from `RMSNorm`, and
   the README says so. Every valid example architecture in the tests was built on torch
   2.0 through 2.3; each one either built or raised `BuildError` naming what was
   missing. The three test cases that write the normalization `b` argument skip on a
   backend that lacks it. No test may consult a version number: the skip condition is
   the backend's own constructor signature.
4. Continuous integration runs the gate commands exactly as `AGENTS.md` and
   `CONTRIBUTING.md` document them, so the documented gates and the enforced gates
   cannot diverge. Pre-commit runs the same tools from the project environment, not
   separately pinned copies.
5. Continuous integration tests Python 3.10 through 3.14 on Ubuntu, Windows, and macOS,
   using GitHub's `-latest` runner labels. Linux jobs install CPU-only torch wheels from
   the PyTorch index, because a default Linux install pulls in large CUDA packages; the
   Windows and macOS wheels on PyPI are already CPU-only. One job pins torch 2.13, the
   version the completeness inventory is pinned to, so that the inventory runs. One job
   tests the oldest covered versions together: torch 2.3 on Python 3.10.
6. Workflow actions are referenced by major version tag, and the workflow token is
   read-only.
7. The changelog follows Keep a Changelog and begins at the first public release.
   Development before that is recorded in the commit history and in `docs/work-orders/`.
8. The release workflow, documentation hosting configuration, badges, and any coverage
   service belong to WO-15.

## Deliverable content

Where a deliverable gives file content in a code block, that content is exact.

### 1. `LICENSE.txt` (new)

The standard BSD 3-Clause text, wrapped at 88 columns. No word, punctuation mark, or
paragraph break may differ from this:

```text
Copyright (c) 2026, University of Oxford

Redistribution and use in source and binary forms, with or without modification, are
permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of
   conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice, this list
   of conditions and the following disclaimer in the documentation and/or other
   materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors may be
   used to endorse or promote products derived from this software without specific prior
   written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY
EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL
THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### 2. `pyproject.toml`

- `[build-system]`: `requires = ["hatchling>=1.27"]`.
- `[project]`, directly after `description`: `readme = "README.md"`,
  `license = "BSD-3-Clause"`, and `license-files = ["LICENSE.txt"]`.

- A new `[project.urls]` table after `[project.optional-dependencies]`, holding
  `Repository = "https://github.com/cosmicnet/nnbolt"` and
  `Issues = "https://github.com/cosmicnet/nnbolt/issues"`.
- In `[tool.coverage.report]`, the comment that exceeds 88 columns is wrapped onto two
  comment lines with its words unchanged.

### 3. `docs/conf.py`

Add `project_copyright = "2026, University of Oxford"` directly after `author`. Sphinx
accepts `project_copyright` as another name for its `copyright` setting; using it avoids
shadowing the Python built-in.

### 4. `README.md`

a. In "Supported versions", replace the bullet "PyTorch 2.0 or later." with:

```markdown
- PyTorch 2.0 or later; the test suite covers 2.3 onward. An architecture builds on any
  installed version that provides its layers and arguments. One that needs a newer
  PyTorch raises a `BuildError` naming what is missing.
```

b. Replace the `## License status` section, heading included, with the two sections
   below. The README must gain no fenced code block, because the documented-examples
   test pins its code blocks.

```markdown
## Acknowledgements

NNBOLT was developed as part of a DPhil project at the University of Oxford, funded
through a UKRI BBSRC and Novo Nordisk iCASE studentship.

## License

NNBOLT is released under the BSD 3-Clause License; see [`LICENSE.txt`](LICENSE.txt).
```

### 5. `docs/ROADMAP.md`

- Replace the paragraph that begins "A `LICENSE` file is deliberately absent" with the
  sentence: NNBOLT is released under the BSD 3-Clause License; the licence text is in
  `LICENSE.txt` at the repository root. Write it as plain text, not a link: the roadmap
  is part of the Sphinx build, and `LICENSE.txt` lies outside the documentation source.
- In the "WO-10 corrections" section, seven lines end with a single trailing space.
  Remove those spaces. Nothing else in that section changes.

### 6. `AGENTS.md`

a. Replace the publishing hard-rule bullet that begins "NEVER add a `LICENSE` file"
   with:

```markdown
- NEVER add, remove, or change licence terms (the `LICENSE.txt` file, its copyright
  line, or the `license` field in `pyproject.toml`) unless the human owner explicitly
  asks for that change; an agent never decides on its own that the licence needs
  changing.
```

b. Replace the NumPyDoc gate bullet and its PowerShell block with:

~~~markdown
- The NumPyDoc completeness gate must pass from the repository root. In PowerShell:

  ```powershell
  python -m numpydoc lint --config . `
      (Get-ChildItem -LiteralPath src -Recurse -Filter *.py)
  ```

  In a POSIX shell (macOS, Linux):

  ```bash
  python -m numpydoc lint --config . $(find src -name '*.py')
  ```
~~~

c. In "Dependencies and packaging", after the SemVer bullet, add:

```markdown
- User-visible changes add an entry under `## [Unreleased]` in `CHANGELOG.md`; the
  human dates that section at release.
```

### 7. `CONTRIBUTING.md`

a. Replace step 6 of "Contributing code" with:

```markdown
6. Open a pull request that links the issue and describes the change. Update the
   documentation when behavior is user-visible, and add an entry under
   `## [Unreleased]` in [`CHANGELOG.md`](CHANGELOG.md).
```

b. In "Quality gates", directly after the PowerShell NumPyDoc block, add:

~~~markdown
In a POSIX shell (macOS, Linux), run the docstring gate as:

```bash
python -m numpydoc lint --config . $(find src -name '*.py')
```
~~~

c. After the sentence "Do not lower coverage, typing, lint, or warning thresholds to
   make a gate pass.", add this paragraph:

```markdown
Continuous integration runs all of these gates on every push and pull request, and runs
the test suite on Ubuntu, Windows, and macOS with Python 3.10 through 3.14.
```

### 8. `CHANGELOG.md` (new)

```markdown
# Changelog

All notable changes to NNBOLT are documented in this file. The format is based on [Keep
a Changelog](https://keepachangelog.com/en/1.1.0/), and NNBOLT follows [Semantic
Versioning](https://semver.org/spec/v2.0.0.html). Development before the first release
is recorded in the commit history and in [`docs/work-orders/`](docs/work-orders/).

## [Unreleased]

### Added

- Initial public release.
```

### 9. `CITATION.cff` (new)

This content validates against version 1.2.0 of the Citation File Format schema. The
`date-released` and `doi` keys are added at release.

```yaml
cff-version: 1.2.0
message: "If you use this software, please cite it using the metadata in this file."
type: software
title: "NNBOLT: Neural Network Build Optimized Learning Text"
abstract: >-
  A compact notation and Python library for describing, validating, storing, and
  building neural network architectures as PyTorch models.
authors:
  - family-names: Hopkins
    given-names: Lyle
    orcid: "https://orcid.org/0000-0003-3267-4993"
    affiliation: "Department of Computer Science, University of Oxford"
license: BSD-3-Clause
repository-code: "https://github.com/cosmicnet/nnbolt"
version: 0.1.0
```

### 10. `.github/workflows/ci.yml` (new)

One workflow, triggered by every push and pull request, implementing design rules 4 to
6. A newer push to the same branch cancels a run still in progress. It uses
`actions/checkout@v7` and `actions/setup-python@v7`, and no other action. It has three
jobs:

- **Quality gates:** Ubuntu, Python 3.14, torch 2.13. Runs all six gates: both Ruff
  commands, mypy, the POSIX NumPyDoc command, pytest with its coverage threshold, and
  the warnings-as-errors Sphinx build.
- **Tests:** pytest with its coverage threshold on every combination of the three
  operating systems and five Python versions, with the newest torch each one installs.
  One failing combination does not cancel the others.
- **Oldest covered versions:** Ubuntu, Python 3.10, torch 2.3. Runs pytest without
  coverage, because tests for newer features skip there.

CPU-only Linux wheels come from `https://download.pytorch.org/whl/cpu`. Comments explain
the choices a reader would otherwise question, such as the torch pin and the CPU index.

### 11. `.pre-commit-config.yaml`

- Keep the four hygiene hooks and move `pre-commit-hooks` to `v6.0.0`.
- Replace the separately pinned Ruff repository with local hooks that run
  `ruff check --fix` and `ruff format` from the project environment, limited to `src`
  and `tests`.
- Correct the mypy hook, which names a file that does not exist, to run
  `mypy src tests`.
- Add a NumPyDoc hook that lints the Python files under `src`.

### 12. `docs/grammar.md`

Three passages contain lines over 88 columns: the maximal-munch paragraph in section 1,
and the `Pqa`/`Pqm` and `Pp` items of the argument list. Reflow each so that every line
fits 88 columns and fills toward it. No word changes. Code spans that cannot break, such
as the image-classifier example string in section 7, stay as they are.

### 13. Tests

- `tests/conftest.py` gains a helper beside `require_rms_norm`, with a complete NumPyDoc
  docstring. It skips the current test when the architecture string writes the `b`
  argument on `Ngr` or `Nin` and the installed backend's `GroupNorm` constructor has no
  `bias` parameter. It reads the constructor signature; it never compares version
  numbers.
- `test_parameterized_families_match_hand_written_pytorch` and
  `test_arguments_land_on_backend_modules` in `tests/test_components.py` call the helper
  where they call `require_rms_norm`, before any backend module is constructed.

## Binding constraints

The repository agent ruleset (`AGENTS.md`, repo root) applies in full. In particular:
never run any git command that writes history; stop at the end and report with a
proposed commit message; every gate must pass before proposing the commit.

- The owner explicitly authorizes this work order to add the licence, and to replace the
  `AGENTS.md` rule that forbids agents to add one.
- No change under `src`. Changes under `tests` are limited to the authorized test
  revisions.
- The only dependency change is the `hatchling>=1.27` build requirement. Nothing else is
  added, removed, or pinned.
- The workflow file is written only: never pushed and never triggered. Network access is
  limited to package downloads for the temporary environment (task 5) and the pinned
  pre-commit hooks (task 4).
- Every created or changed file keeps its lines within 88 columns and fills prose toward
  88, except URLs and code spans that cannot break.

## Authorized test revisions

- The helper and the two call sites in deliverable 13. On a backend that has the `bias`
  parameter, which includes the project environment, they skip nothing, and the suite
  runs exactly as before.
- No other test may be added, modified, deleted, or weakened.

## Tasks

1. Make the changes in deliverables 1 to 13.
2. Build the wheel into a temporary directory outside the repository. Report the licence
   fields of its metadata and confirm that it contains `LICENSE.txt`.
3. Run every gate in the project environment: `ruff check src tests`,
   `ruff format --check src tests`, `mypy src tests`, `pytest`, the PowerShell NumPyDoc
   command, and `sphinx-build -W -b html docs docs/_build/html`. Report the pytest pass
   and skip counts. Confirm that `ci.yml`, `CITATION.cff`, and `.pre-commit-config.yaml`
   parse as YAML.
4. Run `pre-commit run --all-files` once in the project environment. This downloads the
   pinned hygiene hooks; do not run `pre-commit install`. Report every file it changes.
   The only expected change is the trailing spaces that deliverable 5 already removes;
   if it would change anything else, STOP and report.
5. Verify the oldest covered versions: create a temporary conda environment with Python
   3.10, install torch 2.3 from `https://download.pytorch.org/whl/cpu`, install the
   package with its `dev` extra, and run `pytest --no-cov`. It MUST finish with no
   failures and no errors. Report the pass and skip counts and the name of every skipped
   test, then remove the environment.
6. **`AI_USAGE.md`**: append one line for this work order, following the AGENTS.md
   AI-usage-log rules in full.

If any of this contradicts observed behavior or a locked test, STOP and report instead
of improvising.

## Acceptance criteria

- `LICENSE.txt`, `CHANGELOG.md`, and `CITATION.cff` match their deliverables exactly.
- The workflow and the pre-commit configuration do what deliverables 10 and 11 describe,
  and nothing more.
- The built wheel declares `BSD-3-Clause` and contains `LICENSE.txt`.
- All six gates pass in the project environment, where the suite skips nothing that it
  ran before this work order.
- The suite finishes without failures or errors on torch 2.3 with Python 3.10.
- `git diff` shows no change under `src`, and none under `tests` beyond deliverable 13.
- `pre-commit run --all-files` passes.
- No line over 88 columns in any created or changed file, except the unbreakable spans
  that deliverable 12 names.

## Deliverables

A stopped, uncommitted working tree containing the new files (`LICENSE.txt`,
`CHANGELOG.md`, `CITATION.cff`, `.github/workflows/ci.yml`), the changes to
`.pre-commit-config.yaml`, `pyproject.toml`, `docs/conf.py`, `README.md`,
`docs/ROADMAP.md`, `AGENTS.md`, `CONTRIBUTING.md`, `docs/grammar.md`, and the two test
files, the `AI_USAGE.md` line, and the updated `docs/ROADMAP.md` status row. With it, a
report giving: the wheel's licence metadata; the gate results with pytest counts; the
files `pre-commit` changed; the torch 2.3 result with its skipped tests; whatever only a
live continuous-integration run can verify; any conflicts encountered; and a proposed
Conventional Commit message of type `chore:` with the appropriate `Co-Authored-By`
trailer.

## Out of scope

The release workflow, package publication, documentation hosting configuration, badges,
coverage services, and making the repository public (WO-15 and owner actions); any
change under `src`; any change to `docs/grammar.md` beyond the reflow; and any
dependency change beyond the build requirement in deliverable 2.

## On completion

Update this work order's row in `docs/ROADMAP.md` from `pending` to `done` (include it
in the proposed commit).
