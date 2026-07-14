# WO-08 — Expand the activation set; freeze the code table

Work order 08 of the NNBOLT development series. The work-order process is described
in `docs/work-orders/README.md`; the full sequence (WO-01 through WO-16) is in
`docs/ROADMAP.md`.

Proposed commit type: `feat:`

## Objective

Extend the activation family to cover the element-wise activations in `torch.nn`,
freeze the complete code table as permanent notation, and add the
availability-note mechanism for entries newer than the supported torch floor.
Metadata-only where possible; the one engine-level change is numeric support for
negative argument values.

## The activation code table

The existing eleven codes are unchanged. The thirteen new entries (codes are
lowercase letters only — digits are reserved syntax):

| Code | torch.nn | Named arguments |
|------|----------|-----------------|
| `sw` | SiLU | `i` inplace |
| `mi` | Mish | `i` inplace |
| `sp` | Softplus | `b` beta, `t` threshold |
| `sn` | Softsign | — |
| `ht` | Hardtanh | `n` min_val, `x` max_val, `i` inplace |
| `hw` | Hardswish | `i` inplace |
| `hg` | Hardsigmoid | `i` inplace |
| `lg` | LogSigmoid | — |
| `ce` | CELU | `a` alpha, `i` inplace |
| `rr` | RReLU | `l` lower, `u` upper, `i` inplace |
| `rs` | ReLU6 | `i` inplace |
| `sm` | Softmax | `d` dim |
| `lm` | LogSoftmax | `d` dim |

**The code scheme** (record this in the metadata module docstring alongside the
exclusions): the first letter is the modifier word (`h` hard, `l` log or leaky,
`s` soft, `t` tanh, `r` ReLU-family), the second letter marks the base function
(`r` relu, `s` shrink, `g` sigmoid, `w` swish, `t` tanh, `m` softmax, `p` plus,
`n` sign) — hence the pairs `sw`/`hw` (SiLU-as-Swish/Hardswish), `hg`/`lg`
(Hardsigmoid/LogSigmoid, `hs` being long taken by Hardshrink), and `sm`/`lm`
(Softmax/LogSoftmax). Two acknowledged irregularities: `rs` uses `s` for "six",
and `l` means leaky in `lr` but log in `lg`/`lm`.

After this work order the full table (all twenty-four codes) is **frozen**: codes
are permanent notation and any future renaming is a breaking language change.
Deliberately excluded, with these reasons recorded in the metadata module's
docstring for the eventual grammar and paper: `GLU` (it changes the running
width, which needs its own shape rule — deferred until that rule earns its
place) and `Threshold` (two required arguments and rare use).

## Semantics and mechanics

1. **Value regexes** follow the established style, with ranges appropriate to
   each argument. `ht`'s `n`/`x` and `sm`/`lm`'s `d` accept **negative
   integers/decimals** (`n=-1`, `d=-1` are the idiomatic uses); `rr`'s `l`/`u`
   accept the 0–1 float style used by Dropout's `p`; `sp`'s `b`/`t` accept
   positive decimals.
2. **Negative numbers** require extending the value parser (`_parse_value`):
   signed integers and signed decimals resolve to `int`/`float`. No other value
   semantics change; existing regexes admit no `-`, so no existing behavior can
   be affected.
3. **Availability notes**: metadata entries may carry an optional `min_torch`
   string (e.g. `"2.1"`). When the builder's `getattr` resolution fails and the
   entry has `min_torch`, the `BuildError` message states the layer requires at
   least that torch version; without it, the existing unavailable-layer message
   stands. Every activation in the table above exists at the project's torch
   floor, so no current entry needs the field — implement the mechanism and
   exercise it with synthetic metadata in tests, so a future entry only has to
   add the field.
4. **`describe`** renders the new activations with their names and resolved
   arguments through the existing path — no special-casing.

## Binding constraints

The repository agent ruleset (`AGENTS.md`, repo root) applies in full. In
particular: never run any git command that writes history; stop at the end and
report with a proposed commit message; `ruff check`, `ruff format --check`,
`mypy`, and the full pytest suite must pass before proposing the commit. New and
modified code is fully typed with NumPyDoc docstrings. The coverage floor is 100
and stays there. The exception set is fixed. No new dependencies.

## Tasks

1. Add the thirteen metadata entries per the table, with argument schemas and
   value regexes per the semantics section.
2. Extend `_parse_value` for signed numbers.
3. Implement the `min_torch` availability-note mechanism in the builder.
4. Record the exclusions and the freeze in the metadata module docstring.
5. **Tests**: every new code builds and type-checks (extend the existing
   activation parametrization); named arguments resolve onto the constructed
   modules, including negative values (`Aht[n=-1,x=1]`, `Asm[d=-1]`); invalid
   values for the new regexes raise the standard invalid-named-argument error;
   the `min_torch` and no-`min_torch` unavailable-layer messages both surface
   via synthetic metadata; `describe` includes a new activation's name and
   arguments.
6. **`AI_USAGE.md`**: append one line for this work order, following the
   AGENTS.md AI-usage-log rules in full.

If any of this contradicts observed behavior, a locked test, or PyTorch's actual
constructor semantics, STOP and report instead of improvising.

## Acceptance criteria

- Every pre-existing test passes with assertions untouched.
- All twenty-four activation codes build; the new named arguments land on the
  constructed modules with correct values and types.
- Signed numeric values parse; no unsigned behavior changed.
- The `min_torch` mechanism works and is tested; no current entry carries it.
- All four gates pass; coverage remains 100%.

## Deliverables

A stopped, uncommitted working tree containing the metadata, parser, builder,
and test changes, the `AI_USAGE.md` line, and the updated `docs/ROADMAP.md`
status row — plus a report with the coverage confirmation, any regex or
semantics decisions that needed judgment, any conflicts encountered, and a
proposed Conventional Commit message of type `feat:` with the appropriate
`Co-Authored-By` trailer.

## Out of scope

Width-changing activations (GLU), params-scheme changes (WO-09), the formal
grammar (WO-10), public API changes (WO-11), and any new dependency.

## On completion

Update this work order's row in `docs/ROADMAP.md` from `pending` to `done`
(include it in the proposed commit).
