# WO-10b — Expression completeness: input symbols, division, per-dimension values

Work order 10b of the NNBOLT development series. The work-order process is
described in `docs/work-orders/README.md`; the full sequence is in
`docs/ROADMAP.md`, whose "WO-10 corrections" section is the origin of
this work order: owner review of the WO-10 grammar found input-adaptive sizing
missing for shaped inputs, and this work order restores and generalizes it.

Proposed commit type: `feat:`

## Objective

Give the expression layer its full intended power: symbols that bind to the
original input's shape (`c`, generalized `d`, `s1`–`s3`), exact division, general
multipliers, and a per-dimension value lexeme — with one uniform, stated rule for
where expressions are legal. `docs/grammar.md` is updated to match throughout.

## Language definition (normative deltas)

1. **Symbols** — all bind to the *original* model input, never the running shape:
   a. `o` — unchanged: the scalar output width.
   b. `d` — generalized: the **product of all dimensions** of one input sample.
      For rank-1 input this equals the input width, so every existing string
      keeps its exact meaning. For `(3, 32, 32)`, `d = 3072` — giving
      `L[d*0.05]` after `F` a real meaning.
   c. `c` — the original input's channel count (dimension 0) for rank ≥ 2
      inputs; unavailable for rank-1 input (no channel axis).
   d. `s1`, `s2`, `s3` — the original input's spatial dimensions in order, for
      inputs whose rank provides them (`(3, 32, 32)`: `s1 = 32`, `s2 = 32`;
      `s3` unavailable). Digits inside brackets are ordinary value characters,
      so these lexemes conflict with nothing.
   e. Using an unavailable symbol raises `ArgumentError` naming the symbol and
      the input rank that would be required.
2. **Operators** — an expression is one base and at most one operation:
   a. `*` with a multiplier that is any unsigned integer or decimal (`d*10`,
      `c*0.125`) — the legacy single-digit/two-decimal bound is gone.
   b. `/` (new) with a positive-integer divisor, floor semantics: `L[d/3]` on
      `d = 9` gives exactly 3 (which `d*0.33` cannot).
   c. Result conversion is `int()` truncation as today. Chaining
      (`d*2/3`) is not in v0.1; the grammar states this as a documented,
      extensible limit rather than leaving it silent.
3. **Placement rule** (uniform, stated in the grammar): symbols and expressions
   are legal in every position that writes a **size or count** — today that is
   `L` widths, `C` output channels, and `Pq` targets; positions added by later
   work orders inherit the rule through metadata, not per-site decisions.
   Geometry arguments (`k`, `s`, `p`, `g`) remain literal in v0.1, and the
   grammar says so explicitly as a decision. Mechanism: metadata marks each
   argument's value class (size vs geometry vs option), and the value parser
   admits expressions exactly where the class says so.
4. **Per-dimension values**: the lexeme `v1xv2[xv3]` (separator `x`) supplies
   one value per spatial dimension in positions marked per-dimension. In this
   work order that is `Pq` targets: `Pq[4x2]` sets spatial dims to 4 and 2;
   the mapped code `n` means "keep this dimension" (`Pq[4xn]`); a single value
   still applies to all dimensions, so every existing string is unchanged. The
   count must match the spatial rank or raise `ArgumentError`. Expression
   values are legal per element (`Pq[s1/2xn]`). WO-10c reuses this lexeme for
   geometry arguments.

## Binding constraints

The repository agent ruleset (`AGENTS.md`, repo root) applies in full: no git
writes; stop and report with a proposed commit message; all four gates pass
before proposing. New and modified code fully typed with NumPyDoc. Coverage
stays 100. The exception set is fixed. No new dependencies.

## Authorized test revisions

The `d` generalization consciously replaces the shaped-input prohibition, so —
and only so — the WO-07-era expectations that `d` and `d`-scales *raise* for
shaped inputs are replaced by product-semantics assertions. Everything else
passes unchanged (rank-1 `d` semantics are identical by construction). The
grammar property strategies extend to the new expression space.

## Tasks

1. Implement the symbol bindings, operators, placement classes, and
   per-dimension lexeme in the parser, value parser, metadata, and shape
   engine.
2. Update `docs/grammar.md`: the value/expression productions and their
   prose, the symbol-binding section (including why `c`/`s*` exist and the
   product-`d` rationale), the placement rule, the per-dimension lexeme, and
   the invalid-forms rows (unavailable symbols, count mismatches, chained
   expressions). Remove the dotless-multiplier accident note — the general
   multiplier makes it moot.
3. Update the roadmap's settled-decisions paragraph with the symbol and
   placement rules.
4. Tests: proportional conv sizing (`C[c*2,k=3]` builds 2× channels across
   different input channel counts); exact division (`L[d/3]`, `d=9` → 3);
   large and fine multipliers (`d*10`, `d*0.125`); `s1`-based `Pq` targets and
   mixed per-dimension forms; every unavailable-symbol and count-mismatch
   error; placement violations (an expression in a geometry argument raises);
   params round-trips carrying symbolic values verbatim; extended property
   strategies.
5. **`AI_USAGE.md`**: append one line for this work order, following the
   AGENTS.md AI-usage-log rules in full.

If any of this contradicts observed behavior or a locked test outside the
authorized revisions, STOP and report instead of improvising.

## Acceptance criteria

- The semantics above are implemented exactly; rank-1 behavior is bit-identical
  for every existing string.
- `docs/grammar.md` matches the implementation everywhere it speaks.
- All four gates pass; coverage remains 100%.

## Deliverables

A stopped, uncommitted working tree with the implementation, grammar and
roadmap updates, tests, the `AI_USAGE.md` line, and the updated roadmap status
row — plus a report with the coverage confirmation, the authorized revisions
actually made, any conflicts encountered, and a proposed Conventional Commit
message of type `feat:` with the appropriate `Co-Authored-By` trailer.

## Out of scope

New arguments on existing components (WO-10c), new component families and the
completeness inventory (WO-10d), the API rename (WO-11), and any new
dependency.

## On completion

Update this work order's row in `docs/ROADMAP.md` from `pending` to `done`
(include it in the proposed commit).
