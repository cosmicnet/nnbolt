# WO-07 — Convolutional components: conv, pooling, flatten, spatial dropout

Work order 07 of the NNBOLT development series. The work-order process is described
in `docs/work-orders/README.md`; the full sequence (WO-01 through WO-16) is in
`docs/ROADMAP.md`.

Proposed commit type: `feat:`

## Objective

Add the convolutional component family — `C` (conv), `P` (pooling: `m`/`a`/`q`),
`F` (flatten), and `Ds` (spatial dropout) — with rank-driven torch-family
selection and spatial shape arithmetic in the shape engine. Golden tests prove
each documented example is structurally identical to hand-written PyTorch and
runs a forward pass end to end. All existing tests pass unchanged.

## Context

- The shape engine (`shapes.py`) resolves constructor arguments through
  metadata-declared rules and currently handles rank-1 chains. This work order
  adds spatial rules and rank-driven family resolution on top of it.
- The engine reads `shape_rule` from the component-letter metadata; pooling
  variants need per-enum rules (`m`/`a` share spatial arithmetic; `q` is
  adaptive), so enum-level metadata must be able to override letter-level fields.
- `D` currently has no enum; `Ds` requires optional enums: a letter that is valid
  bare (plain `Dropout`) and with a code (`Ds` = spatial, rank-driven). `A`
  remains enum-required with its existing error message.
- The public `build(nnstring, d, o)`/`describe(nnstring, d, o)` entry points take
  a scalar `d`. Multi-rank inputs need shaped input: widen `d` to
  `int | tuple[int, ...]` — an `int` stays exactly equivalent to a 1-tuple, so
  every existing call is unaffected. (WO-11 later formalizes the public keyword
  API; this widening is the minimal enabling change.)

## Language semantics to implement

1. **Components and arguments**
   - `C[c, k=…, s=…, p=…, g=…]`: positional out-channels `c` (integer or `o` is
     *not* meaningful here — integers only); named `k` kernel_size, `s` stride,
     `p` padding, `g` groups, all positive integers. `k` is required — the shape
     arithmetic needs it; omitting it raises `ArgumentError` with a clear
     message. Defaults mirror PyTorch: `s=1`, `p=0`, `g=1`.
   - `Pm[k=…, s=…, p=…]` max pooling and `Pa[k=…, s=…, p=…]` average pooling:
     `k` required; `s` defaults to `k` (the PyTorch pooling convention); `p=0`.
   - `Pq[n]`: adaptive average pooling; positional target size `n` (positive
     integer) required; every spatial dimension becomes `n`.
   - `F`: no arguments; collapses the running shape to rank 1 (batch dimension
     preserved — `torch.nn.Flatten`'s default `start_dim=1`). On a rank-1 shape
     it is an identity-shaped no-op and allowed.
   - `Ds[p=…, i=…]`: spatial dropout with `D`'s existing named arguments.
2. **Shape rules**
   - `C`: requires rank ≥ 2 (channels plus at least one spatial dim). Per
     spatial dimension: `out = floor((in + 2p − k) / s) + 1`. Running shape
     becomes `(c, spatial…)`. Any resulting dimension < 1 raises
     `ArgumentError` naming the dimension and the arithmetic inputs.
   - `Pm`/`Pa`: same spatial arithmetic with their own `k`/`s`/`p`; channels
     unchanged; rank ≥ 2 required.
   - `Pq`: spatial dims all become `n`; channels unchanged; rank ≥ 2 required.
   - `F`: shape becomes the product of all dims, as a 1-tuple.
   - `B` (upgraded): reads size *and rank* from the running shape.
   - `Ds`: shape-preserving; requires rank ≥ 2 (spatial dropout is meaningless
     on rank 1 — plain `D` covers that).
3. **Rank-driven torch families** (running-shape rank → `torch.nn` attribute):
   - `C`: 2 → `Conv1d`, 3 → `Conv2d`, 4 → `Conv3d`.
   - `Pm`: 2 → `MaxPool1d`, 3 → `MaxPool2d`, 4 → `MaxPool3d`; `Pa` likewise with
     `AvgPool*`; `Pq` likewise with `AdaptiveAvgPool*`.
   - `B`: 1 and 2 → `BatchNorm1d`, 3 → `BatchNorm2d`, 4 → `BatchNorm3d`.
   - `Ds`: 2 → `Dropout1d`, 3 → `Dropout2d`, 4 → `Dropout3d`.
   - Ranks outside a component's table raise `ArgumentError`.
4. **The `d` symbol** binds only when the input shape is rank 1; with shaped
   input, using `d` in an argument raises `ArgumentError` with a message saying
   the symbol requires a rank-1 input. `o` remains the scalar output width.

## Binding constraints

The repository agent ruleset (`AGENTS.md`, repo root) applies in full. In
particular: never run any git command that writes history; stop at the end and
report with a proposed commit message; `ruff check`, `ruff format --check`,
`mypy`, and the full pytest suite must pass before proposing the commit. New and
modified code is fully typed with NumPyDoc docstrings. The coverage floor is 100
and stays there — write tests for every branch rather than excluding code. The
exception set is fixed — do not add classes. No new dependencies.

## Tasks

1. **Metadata**: add `C`, `P` (enum `m`/`a`/`q`), `F`, and the `s` enum on `D`,
   each carrying its argument schema, shape rule, and rank-keyed torch attribute
   names. Extend the metadata conventions as needed for: enum-level overrides of
   letter-level fields, required named arguments (`k`), value defaults used by
   shape arithmetic, and rank-keyed torch names — keeping every existing entry
   working unchanged.
2. **Parser**: support optional enums (bare `D` valid; `Ds` selects the spatial
   variant; unknown codes after `D` keep raising the existing unknown-enum
   error; bare `A` keeps its existing missing-enum message).
3. **Engine**: implement the spatial rules and rank checks of the semantics
   section; resolve the torch attribute name (and the display name used by
   `describe`) per rank; `ResolvedComponent` carries them. Enum-level
   `shape_rule`/`torch` take precedence over letter-level.
4. **Builder and `describe`**: consume the resolved names. `build` and
   `describe` accept `d: int | tuple[int, ...]` (int ≡ 1-tuple). Every existing
   call pattern and locked assertion still passes.
5. **Golden tests** (a new `tests/test_examples.py` is appropriate): for each
   canonical example below, build the model from the string and construct the
   same model in hand-written PyTorch; assert module-by-module class equality,
   equal total parameter counts, and a successful forward pass on a
   deterministic dummy input of the documented shape, checking the output
   shape:
   - `L[o]`, `L[64]AreL[o]` with `d=10, o=1` (regression anchors).
   - `C[32,k=3,p=1]BAreC[32,k=3,p=1]BArePm[k=2]C[64,k=3,p=1]BArePq[1]FL[128]AreD[p=0.5]L[o]`
     with input shape `(3, 32, 32)`, `o=10`.
   - A rank-2 (sequence) case, e.g. `C[16,k=3]BArePm[k=2]FL[o]` with input
     shape `(8, 64)`, `o=4`.
   - A rank-4 (volumetric) case exercising `Conv3d`/`BatchNorm3d`, e.g.
     `C[8,k=3,p=1]BArePq[2]FL[o]` with input shape `(2, 8, 8, 8)`, `o=3`.
6. **Unit tests**: spatial arithmetic (including stride/padding variants and the
   dimension-collapse error), each rank→family mapping, `k` required, pooling
   `s` defaulting to `k`, `F` on every rank, `Ds` on rank 1 rejected, `d` symbol
   rejected for shaped input, `Pq[n]` positional requirement, and describe
   output showing rank-resolved family names.
7. **`AI_USAGE.md`**: append one line for this work order, following the
   AGENTS.md AI-usage-log rules in full.

If any of this contradicts observed behavior, a locked test, or PyTorch's actual
constructor semantics, STOP and report instead of improvising.

## Acceptance criteria

- Every pre-existing test passes with assertions untouched.
- All golden tests pass: structural equality, parameter-count equality, and
  forward-pass output shapes for all four documented cases.
- The semantics section is implemented exactly (argument requirements, defaults,
  arithmetic, rank tables, `d`-symbol rule).
- Adding these components required no engine special-casing outside the declared
  rules (report any place it did).
- All four gates pass; coverage remains 100%.

## Deliverables

A stopped, uncommitted working tree containing the metadata, parser, engine,
builder, and `describe` changes, the new and extended tests, the `AI_USAGE.md`
line, and the updated `docs/ROADMAP.md` status row — plus a report with the
coverage confirmation, any metadata-convention extensions made, any conflicts
encountered, and a proposed Conventional Commit message of type `feat:` with the
appropriate `Co-Authored-By` trailer.

## Out of scope

New activations (WO-08), params-scheme changes including conv blocks in
`bolt_from_params` (WO-09), the formal grammar (WO-10), public keyword API
(WO-11), and any new dependency.

## On completion

Update this work order's row in `docs/ROADMAP.md` from `pending` to `done`
(include it in the proposed commit).
