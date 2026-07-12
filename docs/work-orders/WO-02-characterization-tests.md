# WO-02 — Characterization and regression tests

Work order 02 of the NNBOLT development series. The work-order process is described
in `docs/work-orders/README.md`; the full sequence (WO-01 through WO-16) is in
`docs/ROADMAP.md`.

Proposed commit type: `test:`

## Objective

Lock the module's current behavior in a comprehensive characterization suite, and
encode its known defects as expected-failure regression tests so the fixing work
orders (WO-03, WO-04) each flip specific tests from xfail to passing. This suite is
the safety net for every later change; `nnbolt.py` itself is not touched.

## Context

- WO-01 packaged the project: `import nnbolt` works from the editable install, so
  the `sys.path` shim in `tests/test_nnbolt.py` is no longer needed.
- The existing 13 tests are shallow. Coverage is 76.5%; `bolt_from_params` and most
  activations and error paths are unexercised.
- The module has these defects, stated here for the record and encoded as
  regression tests below. Do not fix any of them in this work order.
  1. **String-valued named arguments crash.** Named-argument values are evaluated
     with `eval()`, so values that are not numbers or `T`/`F` are looked up as
     Python names: `Age[a=tanh]` raises `NameError` because `tanh` is undefined.
     GELU's `approximate` option has therefore never worked (`none` fails the same
     way).
  2. **Softshrink/Hardshrink named-argument metadata is malformed.** The `named`
     entries for `ss` and `hs` are bare regex strings instead of
     `{"key": ..., "value": ...}` mappings, so `Ass[l=0.4]` and `Ahs[l=0.4]` raise
     `TypeError`. (Plain `Ass`/`Ahs` with no arguments build fine — test both
     sides.) Their `num` metadata field is unused by any code path.
  3. **`bolt_from_params` mishandles the four-layer case and ignores extra
     layers.** The loop over `L1..L4` only breaks early when a key is missing, so
     when all four are present the final-layer dropout guard checks `D3` instead
     of `D4`. Three observable consequences, each getting its own test:
     a. Four layers with `D4` set is accepted (should raise: no dropout on the
        final layer).
     b. Four layers with `D3` set raises (should be accepted: `D3` is not the
        final layer).
     c. `L5` and beyond are silently ignored, so five-layer params with
        `L5 = "o"` raise "Final layer must go to o" instead of emitting the
        five-layer string.

## Binding constraints

The repository agent ruleset (`AGENTS.md`, repo root) applies in full. In
particular: never run any git command that writes history; stop at the end and
report with a proposed commit message; `ruff check`, `ruff format --check`,
`mypy`, and the full pytest suite must pass before proposing the commit. Tests must
not touch the network. Use deterministic tensors (e.g. `torch.ones`) or seed
explicitly (`torch.manual_seed`) wherever a tensor is created.

## Tasks

1. **Rewrite `tests/test_nnbolt.py`** (keep the single file; per-module split
   happens with the WO-05 restructure). Remove the `sys.path` shim and the
   `os`/`sys` imports; import from the installed package. Use
   `@pytest.mark.parametrize` for case tables. Preserve the intent of all 13
   existing tests; drop the stale placeholder comment in the `describe` test and
   assert real content instead.
2. **Characterization coverage** — lock what works today, exactly as it behaves
   today (later work orders will consciously revise specific expectations):
   a. `parse_component`: component/enum/argument extraction, including the
      previous-width prepend behavior (e.g. for `L[d*2]AreL[o]`, component 0
      carries `arg == "d,d*2"` and component 2 carries `arg == "d*2,o"`); empty
      string yields an empty component list.
   b. Every activation that works today, built via `build` and type-checked:
      `re`, `lr`, `ge` (no args), `el`, `se`, `pr`, `si`, `ta`, `ts`, and plain
      `ss`/`hs` (no args). Named-argument variants that work: `lr[n=…,i=T]`,
      `el[a=…]`, `se[i=T]`, `pr[n=…]`.
   c. `L` behavior: `L[o]`, fixed widths, scale expressions (`d*2`, `d*0.5`,
      `d*1.2` — lock the exact resulting widths), bias `b=T`/`b=F` reflected in
      `Linear.bias`.
   d. `B` and `D`: bare `B`, `B[e=…,m=…]`, `B[a=F]`, `B[t=F]` with size inferred
      from the previous layer; `D[p=…]`, `D[i=T]`.
   e. Error paths, asserting the current message text: unrecognized component,
      lowercase leading character, missing required argument (bare `L`), unknown
      enum code, missing enum after `A`, unknown named argument, malformed named
      value, positional argument where only named are allowed, unmatched `[`.
   f. `build` on every example string in the module's comment block, plus a
      forward pass on a small dummy tensor for one representative MLP to prove
      the built model runs.
   g. `describe`: content assertions only (layer names and argument values appear;
      exact formatting is deliberately not locked — it is not a stable API).
   h. `bolt_from_params` success cases: one, two, and three layers; with and
      without `B`/`D`/`A` keys; lock the exact emitted strings (current emission
      order `L`, `B`, `D`, `A`); final-layer validation (`Final layer must go to
      o`) and the working ≤3-layer dropout guard (`D` on the final layer raises,
      `D` on earlier layers does not).
3. **Regression tests for the Context defects**, marked
   `@pytest.mark.xfail(strict=True, reason="…")` where the reason states the
   defect factually (e.g. "named-arg values are eval()'d; 'tanh' is an undefined
   name"). Strict mode makes the suite fail loudly the moment a fix lands, forcing
   the fixing work order to promote the test in the same commit. Cover: defect 1
   (`Age[a=tanh]` and `Age[a=none]` build GELU with the option set), defect 2
   (`Ass[l=0.4]`/`Ahs[l=0.4]` build with `lambd` set), defect 3a (raises), 3b
   (accepted), 3c (five-layer emission).
4. **`pyproject.toml` housekeeping** (config only, tied to the rewrite):
   a. Remove `"E402"` from the `tests/*` per-file-ignores — the shim it covered is
      gone.
   b. Write `pytest.raises(match=…)` patterns precisely (use `re.escape` where the
      message contains regex metacharacters) and remove the `"RUF043"` ignore if
      the suite then passes without it.
   c. Re-measure coverage and raise `--cov-fail-under` to the new value rounded
      **down** to the nearest 5. Never lower it. Keep the WO-12 target comment.
5. **Verify**: `ruff check .`, `ruff format --check .`, `mypy nnbolt.py`, and
   `pytest` all pass; xfail tests report as expected failures, not errors.
6. **`AI_USAGE.md`**: append one line for this work order, with the tool name and
   version you are running as. Append-only.

If characterization reveals behavior that contradicts this spec's description of
the module (including the defect descriptions), STOP and report the discrepancy
instead of forcing a test to match the spec.

## Acceptance criteria

- All gates pass; every xfail is strict and currently xfailing.
- Each Context defect maps to at least one named regression test; defect 3 has all
  three variants.
- Every example string in the module's comment block is exercised by a test.
- No diff to `nnbolt.py`. Config diffs are limited to task 4.
- Coverage floor is raised to the newly measured value (rounded down to 5).

## Deliverables

A stopped, uncommitted working tree containing the rewritten
`tests/test_nnbolt.py`, the task-4 `pyproject.toml` changes, the `AI_USAGE.md`
line, and the updated `docs/ROADMAP.md` status row — plus a report with the new
coverage figure, the list of regression tests mapped to defects, any spec
discrepancies found, and a proposed Conventional Commit message of type `test:`
with the appropriate `Co-Authored-By` trailer.

## Out of scope

Any change to `nnbolt.py` (fixes start in WO-03), test-file reorganization
(WO-05), property-based testing (WO-10), and any new dependency.

## On completion

Update this work order's row in `docs/ROADMAP.md` from `pending` to `done`
(include it in the proposed commit).
