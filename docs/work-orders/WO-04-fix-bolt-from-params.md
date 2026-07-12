# WO-04 — Fix `bolt_from_params`: final-layer guard, loud rejection, no hard limit

Work order 04 of the NNBOLT development series. The work-order process is described
in `docs/work-orders/README.md`; the full sequence (WO-01 through WO-16) is in
`docs/ROADMAP.md`.

Proposed commit type: `fix(params):`

## Objective

Rewrite `bolt_from_params` so the final-layer dropout guard checks the actual final
layer, out-of-range or orphaned notation keys are rejected loudly instead of
silently ignored, and the hardcoded `MAX_LAYERS = 3` gives way to an
unlimited-by-default, configurable cap. This flips the three remaining WO-02
regression xfails to passing.

## Context

- The current loop over `L1..L4` breaks early only when a key is missing, so with
  all four present the final-dropout guard checks `D3` instead of `D4`, and `L5+`
  is invisible. The three strict-xfail tests
  (`test_four_layer_params_reject_dropout_on_final_layer`,
  `test_four_layer_params_allow_dropout_on_penultimate_layer`,
  `test_five_layer_params_emit_all_layers`) encode the intended behavior; their
  assertions are final — promote them unchanged.
- The `MAX_LAYERS` limit existed only because grid-search callers need an explicit
  key space — a caller concern, not this module's. Callers who want a cap pass one.
- Behavior locked by WO-02 and unchanged here: emission order `L`, `B`, `D`, `A`
  within a layer; the `Final layer must go to o` and
  `Final layer must not have dropout` message prefixes; `None`-valued keys treated
  as absent; keys that do not look like notation keys (e.g. co-resident search
  hyperparameters) ignored.

## Binding constraints

The repository agent ruleset (`AGENTS.md`, repo root) applies in full. In
particular: never run any git command that writes history; stop at the end and
report with a proposed commit message; `ruff check`, `ruff format --check`,
`mypy`, and the full pytest suite must pass before proposing the commit. The
rewritten function gets type hints and a NumPyDoc docstring. No new dependencies.

## Tasks

1. **Rewrite the block scan.** Collect layers `L1, L2, …` while contiguous keys
   exist (a `None` value ends the run exactly like a missing key, preserving
   current behavior). The last collected index is the final layer. No fixed upper
   bound.
2. **Validate loudly, in this order** (so existing tested errors stay reachable):
   a. *Orphaned or out-of-range notation keys*: any key matching the notation-key
      pattern (`L`, `B`, `D`, or `A` followed by digits) whose index is 0, beyond
      the contiguous run, or — for `B`/`D`/`A` — has no corresponding `L` block,
      raises `ValueError` naming the offending key(s). Keys with `None` values
      count as absent here too. Non-matching keys are ignored as today.
   b. *Cap*: a new keyword argument `max_blocks: int | None = None`, defaulting to
      the new module-level `DEFAULT_MAX_BLOCKS: int | None = None` (`None` =
      unlimited). If set and the contiguous run exceeds it, raise `ValueError`
      naming the limit. ("Blocks" is the forward-looking name: from WO-09 a block
      may be linear or convolutional.)
   c. *Final layer must be `o`* — existing message, byte-identical.
   d. *Final layer must not have dropout* — existing message prefix, now checking
      the true final index.
3. **Emission unchanged**: per-layer order `L`, `B`, `D`, `A`, exactly as the
   WO-02 emission tests lock it.
4. **Promote the three regression tests** (strict xfail forces this) with their
   assertions untouched.
5. **New tests** (`@pytest.mark.parametrize` where natural):
   a. Gap: `{"L1": "8", "L3": "o"}` raises the orphan/out-of-range error (and the
      single-key case `{"L1": "8"}` still raises `Final layer must go to o`).
   b. Orphaned modifier: `{"L1": "o", "D2": "p=0.1"}` raises; index 0 keys raise.
   c. `None` values: `{"L1": "8", "L2": "o", "L3": None}` emits the two-layer
      string; `None`-valued `B`/`D`/`A` keys are skipped.
   d. Ignored foreign keys: `{"L1": "o", "lr": "0.01"}` emits `L[o]`.
   e. Cap: exceeding `max_blocks` raises; within it succeeds; setting
      `DEFAULT_MAX_BLOCKS` caps calls that pass nothing (restore it afterwards —
      use a fixture or `monkeypatch`).
   f. Depth: a six-plus-layer params dict emits all layers.
6. **`pyproject.toml` housekeeping**: removing the `MAX_LAYERS` local constant
   should let the `N806` per-file-ignore go — drop any ignore that no longer
   fires. Re-measure coverage and raise `--cov-fail-under` to the new value
   rounded **down** to the nearest 5; never lower it.
7. **`AI_USAGE.md`**: append one line for this work order, with the tool name and
   version you are running as. Append-only.

If any of this contradicts observed behavior or a locked test, STOP and report
instead of editing a characterization assertion.

## Acceptance criteria

- The three `bolt_from_params` regression tests pass without markers and without
  assertion changes; zero xfails remain in the suite.
- Every other existing test passes with no assertion changes.
- `MAX_LAYERS` is gone; `max_blocks` kwarg and `DEFAULT_MAX_BLOCKS` module default
  exist and are tested; default behavior is unlimited.
- Orphaned, gapped, zero-index, and over-cap notation keys raise `ValueError`
  with tested messages; foreign keys and `None` values behave as before.
- All four gates pass; the coverage floor is ratcheted to the new measured value.

## Deliverables

A stopped, uncommitted working tree containing the reworked `bolt_from_params`,
updated tests, any task-6 `pyproject.toml` changes, the `AI_USAGE.md` line, and
the updated `docs/ROADMAP.md` status row — plus a report with the new coverage
figure, the promoted tests, any conflicts encountered, and a proposed
Conventional Commit message of type `fix(params):` with the appropriate
`Co-Authored-By` trailer.

## Out of scope

Emission-order changes and conv blocks (WO-09), `to_params` (WO-09), the package
restructure and exception classes (WO-05), and any new dependency.

## On completion

Update this work order's row in `docs/ROADMAP.md` from `pending` to `done`
(include it in the proposed commit).
