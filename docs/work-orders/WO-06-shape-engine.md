# WO-06 — Shape engine: shape-tuple tracking with rank-driven rules

Work order 06 of the NNBOLT development series. The work-order process is described
in `docs/work-orders/README.md`; the full sequence (WO-01 through WO-16) is in
`docs/ROADMAP.md`.

Proposed commit type: `feat(shapes):`

## Objective

Replace the previous-width tracker embedded in the parser with a shape engine: a
`shapes.py` module that owns a running shape tuple and applies rank-driven,
metadata-declared rules per component. The parser becomes pure syntax; the builder
and `describe` consume engine-resolved arguments. Built models are byte-equivalent
to today's — every build, width, and error-message test passes unchanged except
the explicitly authorized revisions below. This is the load-bearing structure for
the convolutional components in WO-07.

## Context

- Today `parse_component` tracks the previous layer width and *prepends* it to
  each component's argument string (a `previous` mechanism in the metadata drives
  this), so `Linear` receives both widths as positional args and `BatchNorm1d`
  receives its size the same way. That design cannot express shapes with rank
  greater than 1.
- Target semantics for the existing components: the running shape starts as the
  rank-1 input shape (the public `build(nnstring, d, o)` signature is unchanged
  until WO-11 — `d` binds to `(d,)` internally); `L[x]` requires a rank-1 running
  shape, consumes it as `in_features`, and sets the running shape to `(x,)`; `B`
  reads its size and rank from the running shape; `D` and activations preserve
  shape. Scale expressions are only meaningful against a rank-1 running shape.
- Parentheses and digits are reserved for future syntax (branching and residual
  ring-closure): the parser must reject them at component level with clear
  reserved-syntax errors.
- The engine must be rank-general in structure even though only rank 1 is
  reachable through the public API until WO-07; higher ranks are exercised by
  direct unit tests.

## Binding constraints

The repository agent ruleset (`AGENTS.md`, repo root) applies in full. In
particular: never run any git command that writes history; stop at the end and
report with a proposed commit message; `ruff check`, `ruff format --check`,
`mypy`, and the full pytest suite must pass before proposing the commit.
`shapes.py` is new code: fully typed, NumPyDoc, no mypy exemption. Every function
this work order modifies (`build`, `describe`, `parse_component`, and anything
else touched) has its docstring converted to NumPyDoc in the same change — after
this work order, no reST-style docstrings should remain; drop the per-file
ignores that stop firing. No new dependencies.

## Tasks

1. **`src/nnbolt/shapes.py`** — the engine. Own the running shape as a
   `tuple[int, ...]`; expose an interface that, given parsed components, the
   input shape, and the output width, yields per-component resolved constructor
   arguments (positional and named). Shape behavior is *declared in metadata*,
   not hardcoded in the engine: each component entry in `metadata.py` gains a
   shape-rule field (for the current set: a linear transition for `L`, a
   size-from-shape rule for `B`, shape-preserving for `D` and the activations).
   The engine dispatches on the rule; adding a component in WO-07 must mean a
   metadata entry plus a rule implementation, not engine surgery. Rank
   violations raise `ArgumentError` with clear messages (e.g. `L` on a rank-2
   shape; a scale expression against a non-rank-1 shape). The exception set is
   fixed — do not add classes.
2. **Purify the parser.** `parse_component` no longer tracks or prepends widths;
   each component carries only its own argument string. Delete the `previous`
   metadata mechanism and its supporting code. Reserve `(`, `)`, and the digits
   `0`–`9` at component level: encountering one raises `ParseError` with a
   message stating the character is reserved for future syntax. If the character
   loop fights this restructuring, a tokenizer + recursive-descent rewrite is
   authorized — and if you do rewrite the parser, write it to the full AGENTS.md
   standard and remove `parser.py`'s mypy exemption and `E501` ignore; if you
   only trim it, leave the exemptions in place.
3. **Builder and `describe` consume the engine.** `build` resolves layers from
   engine output (torch handling unchanged from the current builder); `describe`
   renders the same resolved arguments torch-free. Both produce results
   indistinguishable from today's for every existing test: identical module
   structures, identical `in_features`/`out_features`, identical `describe`
   content.
4. **Authorized test revisions** — these and only these existing expectations
   may change, because the tracker they characterized is the thing this work
   order replaces:
   a. `test_parse_component_extracts_components`: component dicts now carry
      un-prepended argument strings (e.g. `L[o]` yields `{"type": "L", "arg":
      "o"}`).
   b. The subprocess test's `parse_component` expectation, for the same reason.
   c. `test_parse_arg_rejects_unknown_value_symbol` and
      `test_parse_arg_raises_argument_error` may be adapted to the revised
      argument-parsing entry point if its signature changes.
   d. `test_build_logs_debug_records_without_console_output`: the record count
      may change with the new pipeline; keep asserting at least one DEBUG record
      and empty stdout/stderr.
   Everything else — every build/width/bias/batch-norm/dropout/activation test,
   every locked error message, every `describe` content assertion, all of
   `bolt_from_params` — passes byte-for-byte unchanged.
5. **New tests**: engine unit tests (rank-1 linear chains resolve the same
   arguments the tracker produced; `B`/`D`/activations preserve shape; rank-2+
   shapes flow through the engine's data structures; `L` on rank ≥ 2 and scale
   expressions on non-rank-1 shapes raise with clear messages) and parser
   reserved-token tests (a digit after a component, e.g. `Are1L[o]`, and any
   parenthesis raise `ParseError` naming the reserved character).
6. **Config housekeeping**: apply the task-2 conditional exemption removal;
   re-measure coverage and raise `--cov-fail-under` to the new value rounded
   **down** to the nearest 5; never lower it.
7. **`AI_USAGE.md`**: append one line for this work order, following the
   AGENTS.md AI-usage-log rules in full — precise identity, dating, and
   append-only discipline.

If any of this contradicts observed behavior or a locked test outside the
authorized list, STOP and report instead of editing the assertion.

## Acceptance criteria

- All existing tests pass; only the task-4 revisions differ from the committed
  suite.
- `shapes.py` is fully typed, documented, mypy-checked without exemption, and
  the engine's shape rules are metadata-declared.
- The `previous` mechanism is gone from metadata and parser.
- `(`, `)`, and digits raise reserved-syntax `ParseError`s, with tests.
- Built models are structurally identical to the current implementation for
  every documented example (the existing example tests prove this).
- All four gates pass; the coverage floor is ratcheted to the new measured value.

## Deliverables

A stopped, uncommitted working tree containing the engine, the purified parser,
the updated builder and `describe`, revised and new tests, `pyproject.toml`
updates, the `AI_USAGE.md` line, and the updated `docs/ROADMAP.md` status row —
plus a report with the new coverage figure, whether the parser was rewritten or
trimmed (and the exemption decisions that followed), the authorized revisions
actually made, any conflicts encountered, and a proposed Conventional Commit
message of type `feat(shapes):` with the appropriate `Co-Authored-By` trailer.

## Out of scope

Convolutional components, pooling, flatten, and spatial dropout (WO-07); new
activations (WO-08); params-scheme changes (WO-09); public API signature changes
(WO-11); and any new dependency.

## On completion

Update this work order's row in `docs/ROADMAP.md` from `pending` to `done`
(include it in the proposed commit).
