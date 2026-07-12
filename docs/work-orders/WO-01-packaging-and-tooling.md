# WO-01 — Packaging and tooling baseline

Work order 01 of the NNBOLT development series. The work-order process is described
in `docs/work-orders/README.md`; the full sequence (WO-01 through WO-16) is in
`docs/ROADMAP.md`.

Proposed commit type: `build:`

## Objective

Give the repository its packaging and quality-tooling skeleton: `pyproject.toml` as
the single source of metadata and tool configuration, pre-commit hooks, and a
reviewed `.gitignore`. No behavior changes to the library beyond mechanical
formatting.

## Context

- The repo contains a flat module `nnbolt.py` and `tests/test_nnbolt.py` (13 tests,
  currently importing via a `sys.path` hack — that hack is removed in WO-02, not here).
- There is no `pyproject.toml`, README, or CI yet. `.gitignore` exists but is
  untracked.
- Development runs in a conda environment (Python 3.14, torch and pytest installed);
  the system Python has neither.
- `nnbolt.py` has defects. They are deliberately **not** fixed here: WO-02 encodes
  each as a regression test, and WO-03/WO-04 fix them behind those tests.

## Binding constraints

The repository agent ruleset (`AGENTS.md`, repo root) applies in full. In particular:

- Never run any git command that writes history. At the end, stop and report a
  summary plus a proposed commit message; the human commits.
- Dependencies are limited to the pre-approved set below; add nothing else.
- Never create `setup.py`, `setup.cfg`, or `requirements.txt`. No `LICENSE` file
  (IP gate pending).
- `ruff check`, `ruff format --check`, `mypy`, and the full pytest suite must pass
  against the configuration this work order introduces before proposing the commit.

## Tasks

1. **`pyproject.toml`** (PEP 621, hatchling backend):
   a. `[project]`: name `nnbolt`, version `0.1.0`, one-line description of the
      notation library, `requires-python = ">=3.10"`, author Lyle Hopkins. No
      `license` field and no `readme` field (neither exists yet — README lands in
      WO-13). No `[project.urls]` until a remote exists.
   b. Runtime dependency: `torch>=2.0` only. The floor is deliberately conservative;
      newer-torch activations are handled later by feature detection (WO-08). Flag
      the exact floor in the completion report for owner sign-off.
   c. `[project.optional-dependencies]`: `dev = ["ruff", "mypy", "pytest",
      "pytest-cov", "hypothesis", "pre-commit"]`; `docs = ["sphinx", "furo",
      "numpydoc"]`.
   d. Configure hatchling to package the single flat module `nnbolt.py` (replaced by
      a `src/nnbolt/` package in WO-05). Verify the wheel builds and the module is
      importable from an editable install.
   e. `[tool.ruff]`: line-length 88, target py310, full lint select
      `["E", "W", "F", "I", "N", "UP", "B", "SIM", "D", "RUF"]`, pydocstyle
      convention `numpy`, per-file-ignores `tests/* = ["D", "E402"]` (E402 covers
      the module import that must follow the `sys.path` shim; shim, import position,
      and ignore all go in WO-02). If the legacy `nnbolt.py` cannot pass a rule set
      without code changes, add a per-file-ignore for `nnbolt.py` scoped to the
      failing rules, each with a comment naming WO-12 (the strictness ratchet) as
      its removal point. Do not weaken global settings.
   f. `[tool.mypy]`: start from `warn_unused_ignores = true`,
      `disallow_untyped_defs = true`; if the legacy module cannot pass, relax the
      narrowest possible setting (or use a per-module override for `nnbolt`) with a
      comment naming WO-12. Do not add `# type: ignore` to code.
   g. `[tool.pytest.ini_options]`: `testpaths = ["tests"]`, coverage of `nnbolt` with
      `term-missing` report. Measure current coverage, set `--cov-fail-under` to the
      measured value rounded **down** to the nearest 5, with a comment noting the
      target of 85 at WO-12.
2. **`.pre-commit-config.yaml`**: ruff + ruff-format hooks and standard hygiene
   hooks (trailing-whitespace, end-of-file-fixer, check-yaml,
   check-added-large-files). Pin `rev:` values without network access: use the
   version installed in the project environment where one exists (ruff), and flag
   any remaining pins in the report for the owner to set via `pre-commit
   autoupdate` before enabling hooks. Run mypy as a repo-local hook
   (`language: system`) so it executes in the project environment: the mirrored
   mypy hook runs in an isolated environment without torch installed and would
   fail on `import torch`. Create the file only — do **not** run
   `pre-commit install` (the human enables hooks).
3. **`AI_USAGE.md`**: append one line for this work order's implementation, with the
   tool name and version you are running as. The file exists and is append-only;
   never edit or remove existing entries. Do not invent additional entries.
4. **`.gitignore`**: set its contents to the standard Python development artifacts —
   `__pycache__/`, `*.pyc`, `.pytest_cache/`, `dist/`, `build/`, `*.egg-info/`,
   `.coverage`, `htmlcov/`, `.mypy_cache/`, `.ruff_cache/`, `.hypothesis/` — and
   include it in the commit (it is currently untracked).
5. **Formatting**: run `ruff format` over `nnbolt.py` and `tests/`; run
   `ruff check --fix` (safe fixes only — no `--unsafe-fixes`). No manual code
   edits. The WO-02 characterization suite has not been written yet, so this
   commit must be behavior-neutral: the `.py` diff may contain only formatting,
   import ordering, and ruff safe autofixes (e.g. typing modernization), and the
   existing 13 tests must still pass.
6. **Environment**: `pip install -e .[dev]` into the project conda environment so
   the verification gates run against the packaged module.
7. **Verify**: `ruff check .`, `ruff format --check .`, `mypy nnbolt.py`, and
   `pytest` all pass. Record the coverage figure.

## Acceptance criteria

- Fresh `pip install -e .[dev]` succeeds; `python -c "import nnbolt"` works from the
  editable install.
- All four gates pass with the configuration this work order introduces.
- Every relaxation of the target tool strictness is scoped (per-file/per-module),
  commented, and names WO-12.
- No change to any function's behavior; the `.py` diff contains only formatting,
  import ordering, and ruff safe autofixes.
- `AI_USAGE.md` exists, is honest, and includes this work order's entry.

## Deliverables

A stopped, uncommitted working tree containing: `pyproject.toml`,
`.pre-commit-config.yaml`, `AI_USAGE.md`, `.gitignore`, formatted `.py` files, and
the updated status row in `docs/ROADMAP.md` (this spec is already committed) — plus
a report with the coverage figure, any strictness relaxations made and why, the
torch floor for sign-off, any unpinned pre-commit `rev` values, and a proposed
Conventional Commit message of type `build:` with the appropriate `Co-Authored-By`
trailer.

## Out of scope

Test expansion (WO-02), defect fixes (WO-03/04), package restructure (WO-05) — which
includes the `py.typed` marker, meaningful only once the code is a package — README
and docs (WO-13), CI workflows (WO-14), and any dependency not listed above. See
`docs/ROADMAP.md` for the full sequence.

## On completion

Update this work order's row in `docs/ROADMAP.md` from `pending` to `done`
(include it in the proposed commit).
