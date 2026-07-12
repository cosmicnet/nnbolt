# WO-03 — Remove `eval()` from argument parsing; repair activation metadata

Work order 03 of the NNBOLT development series. The work-order process is described
in `docs/work-orders/README.md`; the full sequence (WO-01 through WO-16) is in
`docs/ROADMAP.md`.

Proposed commit type: `fix(parser):`

## Objective

Replace `eval()`-based argument evaluation with explicit, controlled parsing; repair
the Softshrink/Hardshrink metadata; and replace the module's `DEBUG`/`debug()` shim
with standard `logging`. This flips the WO-02 regression tests for defects 1 and 2
to passing. The `bolt_from_params` defects are untouched — they are WO-04.

## Context

- `parse_arg` currently evaluates argument values with `eval()`: `eval(arg)`
  resolves `d`/`o` only because they happen to be parameter names in scope,
  `int(eval(arg))` computes scale expressions, and named values go through
  `eval(value)` — which is why string options crash (`tanh`, `none` are undefined
  names) and why the WO-02 tests `test_gelu_accepts_string_approximation_option`
  are xfail.
- The `ss`/`hs` activation metadata carries bare regex strings where
  `{"key": ..., "value": ...}` mappings are required, plus an unused `num` field —
  why `test_shrink_activation_accepts_lambd_argument` is xfail.
- The `DEBUG` flag, `debug()` helper, and `pprint` import are a temporary tracing
  shim.
- The WO-02 characterization suite is the behavioral contract for this change:
  every non-xfail test must pass **unchanged**. In particular it locks scale
  arithmetic (`d*1.2` with `d=64` yields width 76 — float multiply then `int()`
  truncation) and the exact text of every validated error message.

## Binding constraints

The repository agent ruleset (`AGENTS.md`, repo root) applies in full. In
particular: never run any git command that writes history; stop at the end and
report with a proposed commit message; `ruff check`, `ruff format --check`,
`mypy`, and the full pytest suite must pass before proposing the commit. No new
dependencies (`logging` is stdlib). New or rewritten functions get type hints and
NumPyDoc docstrings per AGENTS.md, regardless of the legacy relaxations that still
cover the rest of the module.

## Tasks

1. **Replace `eval()` with explicit value parsing.** No call to `eval()` (or
   `exec()`) may remain anywhere in `nnbolt.py`. Implement as one or more private
   helpers (e.g. `_parse_value`) used by `parse_arg` for both fixed and named
   arguments:
   a. Symbol lookup: `d` and `o` resolve through an explicit `{"d": d, "o": o}`
      table.
   b. Booleans: `T` → `True`, `F` → `False`.
   c. Numbers: integer strings to `int`, decimal strings to `float`.
   d. Scale expressions (`d*1.2`, `128*0.5`): split on `*`, resolve the left side
      via (a)/(c), multiply, truncate with `int()` — preserving current widths
      exactly.
   e. String-valued options resolve through a per-argument code map in the
      metadata: single-letter codes are the notation, backend strings are the
      mapped result. GELU's `a` gets value regex `(t|n)$` and map
      `{"t": "tanh", "n": "none"}`, so `Age[a=t]` builds
      `GELU(approximate="tanh")`. Raw backend strings (`a=tanh`) are not part of
      the notation and fail the value regex like any other invalid value.
   f. The dead named-argument branch `eval(f"int({value})")` (unreachable: no
      named-value regex admits `*`) is deleted, not ported.
2. **Normalize the `ss`/`hs` metadata** to the same shape as every other named
   argument: `"l": {"key": "lambd", "value": <regex>}` with a value regex
   consistent in style with Dropout's `p` (must accept `0.4`); delete the unused
   `num` fields.
3. **Replace the tracing shim with `logging`.** Delete `DEBUG`, `debug()`, and the
   `pprint` import; create a module logger (`logging.getLogger(__name__)`) and log
   the same payloads at `DEBUG` level at the existing call sites. The library
   configures no handlers and produces no output by default. Add one test using
   pytest's `caplog`/`capsys`: building a model emits `DEBUG`-level records and
   writes nothing to stdout.
4. **Promote the four fixed regression tests**: remove the `xfail` markers from
   `test_gelu_accepts_string_approximation_option` and
   `test_shrink_activation_accepts_lambd_argument` (strict xfail makes the suite
   fail until you do). The GELU pair also changes syntax: rewrite it to the code
   form (`Age[a=t]`, `Age[a=n]`), asserting the resolved `approximate` values
   (`"tanh"`, `"none"`). These tests encode intended behavior and have never
   passed, so revising them is a design update, not a characterization edit. Add
   one error-path test: `Age[a=tanh]` is rejected as an invalid named value. The
   three `bolt_from_params` xfails must remain xfailing and untouched.
5. **Error behavior**: all currently-tested error messages stay byte-identical.
   Any new validation error introduced by the explicit parser (e.g. a defensive
   unknown-symbol case) raises `ValueError` with a clear message and gets a test.
   If preserving an existing message is impossible, STOP and report rather than
   editing a characterization assertion.
6. **Comment tidy (only because this commit already touches the module):** the
   example block in the module comments contains a duplicated stanza — delete the
   duplicate, keeping one copy of each example. No other comment changes.
7. **`pyproject.toml` housekeeping:** re-check the `nnbolt.py` per-file-ignores —
   removing `debug()` likely eliminates the `D103` trigger; drop any ignore that
   no longer fires. Re-measure coverage and raise `--cov-fail-under` to the new
   value rounded **down** to the nearest 5; never lower it.
8. **`AI_USAGE.md`**: append one line for this work order, with the tool name and
   version you are running as. Append-only.

## Acceptance criteria

- `eval(` and `exec(` appear nowhere in `nnbolt.py`.
- The four defect-1/defect-2 regression tests pass without markers (the GELU pair
  in the `a=t`/`a=n` form); the three `bolt_from_params` xfails still xfail; every
  other test passes with **no assertion changes**.
- `DEBUG`, `debug()`, and `pprint` are gone; default build produces no output;
  the logging test passes.
- `ss`/`hs` metadata matches the standard named-argument shape; no `num` fields
  remain.
- All four gates pass; the coverage floor is ratcheted to the new measured value.

## Deliverables

A stopped, uncommitted working tree containing the reworked `nnbolt.py`, updated
`tests/test_nnbolt.py` (promoted markers plus the new logging/error tests), any
task-7 `pyproject.toml` changes, the `AI_USAGE.md` line, and the updated
`docs/ROADMAP.md` status row — plus a report with the new coverage figure, the
list of promoted tests, any error-message conflicts encountered, and a proposed
Conventional Commit message of type `fix(parser):` with the appropriate
`Co-Authored-By` trailer.

## Out of scope

The `bolt_from_params` defects (WO-04), the package restructure and exception
classes (WO-05), the shape engine (WO-06), typing the full legacy module (WO-12),
and any new dependency.

## On completion

Update this work order's row in `docs/ROADMAP.md` from `pending` to `done`
(include it in the proposed commit).
