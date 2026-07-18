# WO-10c — Argument completeness for existing components

Work order 10c of the NNBOLT development series. The work-order process is
described in `docs/work-orders/README.md`; the full sequence is in
`docs/ROADMAP.md`, whose "WO-10 corrections" section is the origin of this work
order: the implemented components expose fewer arguments than their backend
layers, with no recorded decision.

Proposed commit type: `feat:`

## Objective

Bring every existing component's argument surface up to its backend layer:
dilation, convolution bias, padding modes, ceil-mode, per-dimension geometry
values, the average-pooling extras, and the LeakyReLU slope range. Explicit zero
convolution padding becomes valid. `docs/grammar.md` is updated to match
throughout.

## Language definition (normative deltas)

1. **Per-dimension geometry.** Geometry arguments accept the colon lexeme:
   `k=3:5` is a rectangular kernel `(3, 5)`. Elements are literal positive
   integers (geometry admits no symbols or expressions — the placement rule is
   unchanged); a scalar applies to every spatial dimension; a multi-element
   value MUST have exactly one element per spatial dimension. Applies to `C`'s
   `k`/`s`/`p`/`d` and pooling's `k`/`s`/`p`.
2. **Convolution `C` gains:**
   a. `d=` dilation — positive integer(s), default 1, per-dimension capable.
      The spatial arithmetic becomes
      `out = floor((in + 2p − dil·(k−1) − 1) / s) + 1` (with `dil=1` this
      reduces to the current formula).
   b. `b=` bias — `T`/`F` option, backend `bias`.
   c. `m=` padding mode — mapped option codes `z` zeros (default), `r` reflect,
      `e` replicate, `c` circular; backend `padding_mode`. Shape arithmetic is
      unaffected by mode.
   d. `p=` additionally accepts the mapped codes `s` (backend `"same"`) and `v`
      (backend `"valid"`). `p=s` keeps every spatial dimension unchanged and is
      invalid with any stride other than 1 (mirroring the backend); `p=v`
      is equivalent to `p=0`. A mode code cannot be mixed with per-dimension
      numerics in one value.
   e. Explicit `p=0` becomes valid: the numeric pattern is now `\d+` per
      element.
3. **Max pooling `Pm` gains** `d=` dilation (same arithmetic term) and `c=`
   ceil-mode (`T`/`F`; when true the arithmetic uses ceiling instead of floor
   division). **Average pooling `Pa` gains** `c=` ceil-mode, `u=`
   count-include-pad (`T`/`F`, backend `count_include_pad`), and `v=`
   divisor-override (positive integer, backend `divisor_override`). `Pa` has no
   dilation — its backend has none.
4. **LeakyReLU** `n=` accepts any non-negative decimal (backend allows slopes
   above 1; the current cap at 1 is a legacy accident).

## Binding constraints

The repository agent ruleset (`AGENTS.md`, repo root) applies in full: no git
writes; stop and report with a proposed commit message; all four gates pass
before proposing. New and modified functions — including private helpers — carry
full NumPyDoc docstrings (Parameters/Returns/Raises as applicable); a bare
summary line is acceptable only when there is nothing to document. Coverage
stays 100. The exception set is fixed. No new dependencies.

## Authorized test revisions

Explicit `p=0` changes one documented rejection into acceptance: remove the
explicit-zero-padding invalid-form expectation and replace it with a passing
construction test. The LeakyReLU regex widening changes no existing
expectation (existing slope values remain valid). Everything else is additive;
no other existing assertion changes.

## Tasks

1. Extend the metadata (argument entries, defaults, `default_from` links, maps,
   per-dimension flags), the value parser where geometry per-dimension values
   need it, and the shape engine (dilation term, ceil-mode arithmetic, `same`/
   `valid` handling, per-dimension broadcast with count validation reusing the
   adaptive-target rule).
2. Update `docs/grammar.md`: EBNF where value forms change, the argument
   tables, the arithmetic section (dilation, ceil-mode, `same`/`valid`), the
   invalid-forms rows (geometry count mismatch, `p=s` with stride ≠ 1, mode
   mixed with per-dimension numerics), and remove the explicit-zero-padding
   invalid form. Add worked examples exercising a rectangular kernel and
   `same` padding.
3. Tests:
   a. Arithmetic unit tests: dilation (scalar and per-dimension), ceil-mode on
      and off, `same` keeping dimensions, `valid` ≡ 0, dimension-collapse
      errors including dilation's contribution.
   b. Golden tests against hand-written PyTorch: a rectangular-kernel conv
      (`k=3:5` vs `kernel_size=(3, 5)`), a biased/unbiased conv pair, a
      reflect-padded conv, max pooling with dilation and ceil-mode, average
      pooling with the extras — structure, parameter count, and forward-pass
      shapes.
   c. Error tests: per-dimension count mismatches on geometry, `p=s` with
      `s=2`, mode codes mixed with numerics, invalid mode codes.
   d. A params round-trip carrying the new argument text verbatim.
   e. Property strategies extended over the new argument space (co-generating
      shapes that survive the stack, as established).
4. **`AI_USAGE.md`**: append one line for this work order, following the
   AGENTS.md AI-usage-log rules in full.

If any of this contradicts observed behavior, a locked test outside the
authorized revisions, or the backend's actual constructor semantics, STOP and
report instead of improvising.

## Acceptance criteria

- The semantics above are implemented exactly; every new argument lands on the
  constructed backend module with the correct value and type.
- Explicit `p=0` builds; `p=s` with stride 1 preserves spatial dimensions and
  raises otherwise.
- `docs/grammar.md` matches the implementation everywhere it speaks.
- All four gates pass; coverage remains 100%.

## Deliverables

A stopped, uncommitted working tree with the implementation, grammar updates,
tests, the `AI_USAGE.md` line, and the updated roadmap status row — plus a
report with the coverage confirmation, the authorized revisions actually made,
any conflicts encountered, and a proposed Conventional Commit message of type
`feat:` with the appropriate `Co-Authored-By` trailer.

## Out of scope

New component families and the completeness inventory (WO-10d), the API rename
(planned polish), symbol placement changes, and any new dependency.

## On completion

Update this work order's row in `docs/ROADMAP.md` from `pending` to `done`
(include it in the proposed commit).
