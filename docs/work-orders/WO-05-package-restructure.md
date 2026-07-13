# WO-05 — Restructure as a src-layout package with an exception hierarchy

Work order 05 of the NNBOLT development series. The work-order process is described
in `docs/work-orders/README.md`; the full sequence (WO-01 through WO-16) is in
`docs/ROADMAP.md`.

Proposed commit type: `refactor:`

## Objective

Turn the flat `nnbolt.py` module into a `src/nnbolt/` package with a typed public
exception hierarchy, torch-free parsing, and a `py.typed` marker — with zero
behavior change: every existing test passes with its assertions untouched.

## Context

- The module currently mixes concerns that the package separates: syntax metadata,
  parsing/validation, the PyTorch builder, and the parameter-dictionary emitter.
- Design constraints for this restructure: parsed representation stays plain
  dicts; parsing and validation must be importable and usable **without PyTorch
  installed** — the torch builder is the only torch-dependent module; all
  exception classes subclass `ValueError` so every existing `except ValueError`
  and `pytest.raises(ValueError, ...)` keeps working unchanged.
- The parser internals are reworked in WO-06 — move code faithfully here rather
  than polishing it.

## Binding constraints

The repository agent ruleset (`AGENTS.md`, repo root) applies in full. In
particular: never run any git command that writes history; stop at the end and
report with a proposed commit message; `ruff check`, `ruff format --check`,
`mypy`, and the full pytest suite must pass before proposing the commit. New
modules (`errors.py`, `__init__.py`) are written to the full AGENTS.md standard
(typing, NumPyDoc, module docstrings listing exports); moved legacy code is moved
faithfully, not rewritten. No new dependencies.

## Target layout

```text
src/nnbolt/
  __init__.py       public API re-exports (lazy for torch-dependent names)
  errors.py         exception hierarchy (new code, fully typed)
  metadata.py       bolt_meta — syntax metadata, torch-free (see task 2)
  parser.py         parse_component, parse_arg, _parse_value, describe
  torch_builder.py  build — the only module that imports torch
  params.py         bolt_from_params, DEFAULT_MAX_BLOCKS
  py.typed
tests/
  test_parser.py    parsing, arguments, errors, describe
  test_torch_builder.py  build, activations, examples, forward pass, logging
  test_params.py    bolt_from_params
  test_package.py   import behavior, exception hierarchy, py.typed
```

Root `nnbolt.py` is deleted in this same change.

## Tasks

1. **Exception hierarchy** in `errors.py`: `NNBoltError(ValueError)` as the base;
   `ParseError`, `ArgumentError`, `BuildError`, and `ParamsError` as its
   subclasses. Raise sites switch class but keep every message byte-identical:
   `parse_component` raises `ParseError`; `parse_arg`/`_parse_value` raise
   `ArgumentError`; `bolt_from_params` raises `ParamsError`; the torch builder
   raises `BuildError` for builder-level failures (see task 2).
2. **Torch-free metadata**: replace each entry's `"fun": nn.Linear`-style value
   with a torch-free attribute name, e.g. `"torch": "Linear"` (the strings must
   be exact `torch.nn` attribute names — note `Softshrink`/`Hardshrink`
   capitalization, which differs from the metadata's display `name` fields). The
   builder resolves them with `getattr(torch.nn, ...)` at build time and raises
   `BuildError` with a clear message if resolution fails. This also lays the
   groundwork for the availability checks planned in WO-08.
3. **Package init**: `__init__.py` re-exports the public names —
   `parse_component`, `parse_arg`, `describe`, `bolt_meta`, `bolt_from_params`,
   `DEFAULT_MAX_BLOCKS`, the five exception classes, and `build`. Torch-free
   names import eagerly; `build` (and anything else torch-dependent) is exposed
   via module-level `__getattr__` (PEP 562) so that `import nnbolt` succeeds
   without torch installed. Define `__all__`.
4. **Faithful moves**: `parse_component`, `parse_arg`, `_parse_value`, and
   `describe` to `parser.py` (all torch-free); `build` to `torch_builder.py`;
   `bolt_from_params` and `DEFAULT_MAX_BLOCKS` to `params.py`; the module-comment
   example block to wherever the examples are nearest (parser or package
   docstring — your judgment); the module logger stays with the code that logs.
5. **Packaging**: update `[tool.hatch.build.targets.wheel]` for the src layout,
   ship `py.typed` inside the package, and re-run `pip install -e .[dev]` so the
   gates run against the new layout. Verify the wheel builds.
6. **Config updates in `pyproject.toml`**: retarget the `nnbolt.py`
   per-file-ignores to the narrowest set of moved files that still need each rule
   (keep the WO-12 removal comments); narrow the mypy override from module
   `nnbolt` to the moved legacy modules only — `errors.py` and `__init__.py` are
   fully checked; keep `--cov=nnbolt` working against the package and ratchet the
   floor to the new measured value rounded **down** to the nearest 5.
7. **Test reorganization**: split `tests/test_nnbolt.py` into the four files
   above, moving every test with its assertions untouched. Two mechanical
   adjustments are permitted and expected:
   a. Import paths (`from nnbolt import ...` keeps working and stays preferred).
   b. `test_bolt_from_params_uses_default_block_cap` monkeypatches the module
      global where it now lives: `nnbolt.params.DEFAULT_MAX_BLOCKS` (the
      emitter reads its own module global; patching the `__init__` re-export
      would not affect it).
8. **New tests** in `test_package.py`:
   a. Exception hierarchy: each class is a subclass of both `NNBoltError` and
      `ValueError`; representative calls raise the specific classes
      (`ParseError` for an unknown component, `ArgumentError` for a bad value,
      `ParamsError` for a params violation).
   b. Torch-free import: a `subprocess` running `sys.executable` with
      `sys.modules["torch"] = None` (which makes any `import torch` raise)
      verifies that `import nnbolt`, parsing a string, and `bolt_from_params`
      all work without torch, and that accessing `nnbolt.build` then raises the
      expected import error.
   c. `py.typed` exists inside the installed package.
9. **`AI_USAGE.md`**: append one line for this work order, following the
   AGENTS.md AI-usage-log rules in full — precise identity, dating, and
   append-only discipline.

If any of this contradicts observed behavior or a locked test, STOP and report
instead of editing a characterization assertion.

## Acceptance criteria

- Root `nnbolt.py` is gone; the package layout matches the target; the wheel
  builds; `pip install -e .[dev]` succeeds.
- Every pre-existing test passes with assertions untouched (only the task-7
  mechanical adjustments).
- The subprocess test proves torch-free `import nnbolt`, parsing, and params
  emission; `errors.py` and `__init__.py` pass mypy without exemptions.
- All raise sites use the new classes with byte-identical messages.
- All four gates pass; the coverage floor is ratcheted to the new measured value.

## Deliverables

A stopped, uncommitted working tree containing the package, reorganized tests,
`pyproject.toml` updates, the `AI_USAGE.md` line, and the updated
`docs/ROADMAP.md` status row — plus a report with the new coverage figure, the
per-file-ignore and mypy-override retargeting decisions, any conflicts
encountered, and a proposed Conventional Commit message of type `refactor:` with
the appropriate `Co-Authored-By` trailer.

## Out of scope

Parser rework and shape tracking (WO-06), new components (WO-07+), public API
renames and signature changes (WO-11), typing the moved legacy modules (WO-12),
and any new dependency.

## On completion

Update this work order's row in `docs/ROADMAP.md` from `pending` to `done`
(include it in the proposed commit).
