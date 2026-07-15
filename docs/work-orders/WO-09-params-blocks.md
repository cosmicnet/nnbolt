# WO-09 — Generalize `bolt_from_params` to conv blocks; add `to_params`

Work order 09 of the NNBOLT development series. The work-order process is described
in `docs/work-orders/README.md`; the full sequence (WO-01 through WO-16) is in
`docs/ROADMAP.md`.

Proposed commit type: `feat(params):`

## Objective

Extend the flat parameter encoding to convolutional blocks, switch the default
intra-block emission order to the conventional one (configurable, with the
previous order still reachable), and add `to_params` — the inverse mapping — with
round-trip guarantees in both directions.

## The block scheme

1. A params dict is a sequence of indexed blocks. Block `i` is anchored by
   exactly one of `L{i}` (linear) or `C{i}` (conv); both present is an error.
2. Intra-block emission order is configurable per family, with module-level
   defaults `DEFAULT_LINEAR_ORDER = "LBAD"` and `DEFAULT_CONV_ORDER = "CBAPD"`
   and per-call keyword overrides (`linear_order=`, `conv_order=`). An order
   string must start with its anchor letter and be a permutation of that
   family's letters; anything else raises `ParamsError`. The previous linear
   behavior remains reachable with `linear_order="LBDA"`.
3. Values are strings, as today. `C{i}` values are the conv argument string
   (`"32,k=3,p=1"` → `C[32,k=3,p=1]`). `P{i}` values are composite: first token
   the pool code, remainder its arguments — `"m,k=2"` → `Pm[k=2]`, `"q,1"` →
   `Pq[1]`. `D{i}` values may use the same composite convention to select
   spatial dropout: `"s,p=0.5"` → `Ds[p=0.5]`; a plain value emits `D[...]`.
   `A{i}` values pass through as today (`"re"` → `Are`, `"lr[n=0.2]"` →
   `Alr[n=0.2]`).
4. `P{i}` is valid only in conv blocks; `P` in a linear block raises.
5. The emitter inserts `F` automatically at the first linear block that follows
   a conv block. A conv block after a linear block raises `ParamsError`.
6. Validation retained from the current implementation, with messages
   byte-identical where tests lock them: contiguous indices from 1; the final
   block is linear with width `o`; the final block has no dropout; the
   `max_blocks`/`DEFAULT_MAX_BLOCKS` cap; orphaned/out-of-range key rejection —
   its key pattern now covers `C` and `P` and accepts only canonical decimal
   indices (no leading zeros: `L01` is an invalid key, rejected loudly).

## `to_params`

`to_params(nnstring: str) -> dict[str, str]` — the inverse. Segment the parsed
components into blocks at each `L`/`C` anchor; modifiers attach to the preceding
anchor; the automatic `F` at a conv→linear boundary is dropped (it is implicit).
Strings that cannot be represented raise `ParamsError` with a clear reason:
components before the first anchor, a duplicate modifier type within one block,
`F` anywhere other than a conv→linear boundary, or a conv block after a linear
one. Returned keys follow block order.

Round-trip guarantees, both tested:
- For any valid params dict `p` (no `None` values), `to_params(bolt_from_params(p))
  == p` up to the composite-value canonical forms.
- For any representable string `s` whose blocks follow the configured orders,
  `bolt_from_params(to_params(s))` reproduces `s` exactly; otherwise it
  reproduces the canonical reordering (same components, same blocks). The
  documented image-classifier example is already in canonical order and must
  round-trip byte-for-byte:
  `C[32,k=3,p=1]BArePm[k=2]C[64,k=3,p=1]BArePq[1]FL[128]AreD[p=0.5]L[o]`.

`to_params` gets its final public name now (it is new API); the
`bolt_from_params` rename is deferred as planned.

## Binding constraints

The repository agent ruleset (`AGENTS.md`, repo root) applies in full. In
particular: never run any git command that writes history; stop at the end and
report with a proposed commit message; `ruff check`, `ruff format --check`,
`mypy`, and the full pytest suite must pass before proposing the commit. New and
rewritten code is fully typed with NumPyDoc docstrings; `to_params` is exported
from the package `__init__` (eagerly — it is torch-free) and listed in
`__all__` and the module docstrings. The coverage floor is 100 and stays there.
The exception set is fixed. No new dependencies.

## Authorized test revisions

The default linear order change is a settled design change, so — and only so —
existing expectations that encode the old default may be revised:

- `test_bolt_from_params_emits_current_order`: the case with `B1`, `D1`, and
  `A1` changes its expectation from `L[8]BD[p=0.2]AreL[o]` to
  `L[8]BAreD[p=0.2]L[o]`; rename the test to reflect "default order". Add a
  companion case proving `linear_order="LBDA"` still produces the old string.
- No other existing expectation changes (the four-layer and no-activation cases
  are order-insensitive; verify rather than assume).

## Tasks

1. Rewrite `params.py` per the block scheme; implement `to_params`.
2. Export `to_params`; update `__init__` docstring and `__all__`.
3. Tests: conv-block emission (each value kind, composite `P` and `D` forms);
   automatic `F` insertion; conv-after-linear rejection; `P`-in-linear-block
   rejection; dual-anchor rejection; order-string validation (bad permutation,
   wrong leading letter); module-default order override via `monkeypatch`;
   zero-padded key rejection; `to_params` on documented examples; both
   round-trip guarantees including the image-classifier example; every
   non-representable-string error path.
4. Attempt to remove `nnbolt.params` from the mypy override — the module is
   fully rewritten; if it passes unexempted, drop it from the list.
5. **`AI_USAGE.md`**: append one line for this work order, following the
   AGENTS.md AI-usage-log rules in full.

If any of this contradicts observed behavior or a locked test outside the
authorized list, STOP and report instead of editing the assertion.

## Acceptance criteria

- Every pre-existing test passes; only the authorized revisions differ.
- The block scheme and `to_params` semantics are implemented exactly; both
  round-trip guarantees hold in tests; the image-classifier example
  round-trips byte-for-byte.
- Locked validation messages are byte-identical; new validations raise
  `ParamsError` with tested messages.
- All four gates pass; coverage remains 100%.

## Deliverables

A stopped, uncommitted working tree containing the rewritten `params.py`, the
`__init__` updates, the new and revised tests, any mypy-override change, the
`AI_USAGE.md` line, and the updated `docs/ROADMAP.md` status row — plus a report
with the coverage confirmation, the authorized revisions actually made, any
conflicts encountered, and a proposed Conventional Commit message of type
`feat(params):` with the appropriate `Co-Authored-By` trailer.

## Out of scope

Renaming `bolt_from_params` (planned API polish), the formal grammar (WO-10),
`describe` changes, and any new dependency.

## On completion

Update this work order's row in `docs/ROADMAP.md` from `pending` to `done`
(include it in the proposed commit).
