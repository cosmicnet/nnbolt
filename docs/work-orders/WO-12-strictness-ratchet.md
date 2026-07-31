# WO-12: Strictness ratchet

Work order 12 of the NNBOLT development series. The work-order process is described
in `docs/work-orders/README.md`; the full sequence (WO-01 through WO-16) is in
`docs/ROADMAP.md`.

Proposed commit type: `chore:`

## Objective

Raise every quality gate to its final v0.1 level and remove the remaining
transitional relaxations. This work order changes no behavior: the public API,
the language, and every error message stay exactly as they are. Its whole
output is stricter configuration, the typing and formatting work needed to
satisfy it, and tests that close genuine coverage gaps the stricter measures
expose.

## The gates after this work order

1. `ruff check` with the lint selection extended to
   `["E", "W", "F", "I", "N", "UP", "B", "SIM", "D", "RUF", "A", "C4", "ISC",
   "PIE", "PT", "RET", "RSE", "T20"]`. Per-file ignores are reduced to the
   minimum that still passes, and every remaining ignore carries a one-line
   justification comment. The `src/nnbolt/parser.py` `E501` ignore is removed
   by wrapping the remaining long lines (string concatenation only; message
   text MUST NOT change).
2. `ruff format --check` unchanged.
3. `mypy src tests` with `strict = true`. The `nnbolt.metadata` override
   (currently `ignore_errors = true`) is removed: give `bolt_meta` a precise
   type alias that checks under strict mode without weakening any public
   annotation. If full `strict` surfaces a flag that cannot be satisfied
   without behavior changes, disable that single flag with a justification
   comment and report it; do not re-add module overrides.
4. Full pytest with branch coverage: `--cov-branch` is added and
   `--cov-fail-under=100` stays. Close genuine branch gaps with tests. A
   `# pragma: no cover` is allowed only for lines unreachable by construction,
   each with a justification comment; `if TYPE_CHECKING:` blocks are excluded
   via `[tool.coverage.report] exclude_also`, not pragmas.
5. Warnings become errors: pytest `filterwarnings = ["error"]`, with a single
   documented `ignore` for the environment-specific torch NumPy
   initialization `UserWarning` (this backend build emits it on import; it is
   not caused by NNBOLT).
6. A new docstring-completeness gate: numpydoc validation over `src`
   (`python -m numpydoc.hooks.validate` reading `[tool.numpydoc_validation]`
   in `pyproject.toml`). `numpydoc` moves from the `docs` extra into the `dev`
   extra; it is already a declared optional dependency, not a new one. Enable
   the completeness checks (missing docstrings, undocumented or unknown
   parameters, missing `Returns`/`Yields`, summary-style rules); exclude the
   presentation checks (extended summaries, `Examples`, `See Also`) with the
   exclusion list and a justification comment in `pyproject.toml`. Private
   objects are validated like public ones, per AGENTS.md.

## Binding constraints

The repository agent ruleset (`AGENTS.md`, repo root) applies in full. In
particular: never run any git command that writes history; stop at the end and
report with a proposed commit message; every gate must pass before
proposing the commit. No public API, language, or error-message changes. No
new dependencies. Changed functions get full typing and NumPyDoc docstrings.
Never use em or en dashes anywhere in code files.

## Authorized test revisions

- Tests MAY be added to close branch-coverage gaps.
- Test annotations MAY be added or corrected where `mypy tests` requires them;
  assertions are otherwise preserved.
- The `tests/*` pydocstyle ignore MAY be narrowed to specific rule codes but
  MUST keep test functions exempt from mandatory docstrings; module and helper
  docstrings remain required.
- No test may be deleted or weakened.

## Tasks

1. Extend the ruff selection as listed; fix or minimally ignore (with
   justification) what it surfaces; remove the parser `E501` ignore by
   wrapping lines without changing message text.
2. Enable `mypy` strict mode over `src` and `tests`; remove the
   `nnbolt.metadata` override and type `bolt_meta` precisely enough to check.
3. Add branch coverage and close the gaps it exposes with tests; configure
   `exclude_also` for `if TYPE_CHECKING:`.
4. Turn warnings into errors with the single documented torch NumPy carve-out.
5. Add the numpydoc validation gate and bring every existing docstring up to
   it; document the excluded checks.
6. Verify the stricter gates run clean end to end; record the new gate command
   and update any changed invocation strings in `AGENTS.md`.
7. **`AI_USAGE.md`**: append one line for this work order, following the
   AGENTS.md AI-usage-log rules in full.

If any of this contradicts observed behavior or a locked test outside the
authorized revisions, STOP and report instead of improvising.

## Acceptance criteria

- Every gate passes at its new strictness level, including the numpydoc
  docstring-completeness gate over `src`.
- No module-level mypy overrides remain; any single disabled strict flag is
  justified in `pyproject.toml` and in the report.
- Branch coverage is measured and total coverage remains 100%.
- `git diff` over `src/nnbolt` shows no change to any error-message text or
  public signature (wrapping string literals is allowed; their joined text is
  not).
- Every remaining lint ignore and coverage pragma has a justification comment.

## Deliverables

A stopped, uncommitted working tree containing the configuration, typing,
formatting, and test changes, the `AI_USAGE.md` line, and the updated
`docs/ROADMAP.md` status row, plus a report with the coverage figure, the
list of surfaced-and-fixed lint findings by rule family, any justified
ignores or disabled flags, any conflicts encountered, and a proposed
Conventional Commit message of type `chore:` with the appropriate
`Co-Authored-By` trailer.

## Out of scope

README and user documentation (WO-13), CI workflows and pre-commit wiring
(WO-14), any new dependency, and any behavior or language change.

## On completion

Update this work order's row in `docs/ROADMAP.md` from `pending` to `done`
(include it in the proposed commit).
