# WO-10 — Formal grammar (EBNF + reserved syntax) and property-based tests

Work order 10 of the NNBOLT development series. The work-order process is described
in `docs/work-orders/README.md`; the full sequence (WO-01 through WO-16) is in
`docs/ROADMAP.md`.

Proposed commit type: `docs(grammar):`

## Objective

Write the normative language definition — `docs/grammar.md` — covering the EBNF of
the v0.1 notation, its shape-propagation semantics, the flat parameter encoding as
a projection of the grammar, the invalid-forms catalogue, and the reserved-syntax
appendix with the string stability policy. Back it with hypothesis property tests
that exercise the grammar against the implementation from both directions: valid
constructions parse and build; invalid constructions raise the documented
exception types; the parameter mapping round-trips. The grammar describes the
implementation exactly as it is — where the two disagree, stop and report; do not
change library code in this work order.

## `docs/grammar.md` — required content

1. **EBNF** for the complete v0.1 string language: the component stream; component
   letters; enum codes (including optionality where a component defines a bare
   default); the bracketed argument list; positional and named arguments; value
   forms — the `d` and `o` symbols, unsigned and signed integers and decimals,
   scale expressions, `T`/`F` booleans, and single-letter mapped value codes.
   State the maximal-munch rule for enum scanning. Every terminal set (component
   letters, all twenty-four activation codes, pool codes, named-argument keys per
   component) is enumerated, sourced from the metadata module.
2. **Shape-propagation semantics** as normative specification text (RFC-style
   natural language — the semantics EBNF cannot express), one subsection per
   shape rule as declared in metadata: the linear transition and its rank-1 requirement;
   size-from-shape; preserve and spatial-preserve; the convolution/pooling
   spatial arithmetic (`out = floor((in + 2p − k) / s) + 1`, with each family's
   defaults and required arguments); adaptive pooling; flatten. Include the
   rank→torch-family tables and the symbol-binding rules (`d` only for rank-1
   input; `o` always scalar).
3. **The flat parameter encoding** defined as a projection of the grammar: block
   anchoring, intra-block orders and their configurability, composite values,
   and the validation rules. State the `F` rule from both sides explicitly: in
   the string language `F` is a required, explicit component at every
   conv-to-linear boundary; in the flat encoding it is *derived* — the emitter
   inserts it and the inverse drops it — because an `F` key would be an
   always-empty constant carrying no information.
4. **Invalid forms** (normative list, each naming its exception type): explicit
   input dimensions (`L[d,64]`); digits and parentheses in the component stream;
   unknown components, enum codes, and named arguments; malformed values;
   missing required arguments (`L` widths, conv `k`, `Pq` size); rank
   violations (`L` on shaped input, `C`/`P`/`Ds` on rank-1, scale expressions
   and the `d` symbol on shaped input); spatial-collapse arithmetic; and the
   params-layer violations (dropout on the final block, conv after linear,
   non-canonical or orphaned keys, dual anchors, unrepresentable strings).
5. **Reserved syntax appendix and stability policy** (normative), consistent
   with `docs/ROADMAP.md`:
   - Reserved characters: `(` and `)` (future branching); the digits `0`–`9`
     (future residual ring-closure).
   - Reserved component letters: `E` (embeddings), `M` (merge operators for
     branching), `N` (further normalization families), `R` (recurrent), `T`
     (transposed convolutions), `U` (upsampling). Enum codes for these families
     are not fixed by v0.1.
   - Free, unallocated letters: `G`, `H`, `I`, `J`, `K`, `O`, `Q`, `S`, `V`,
     `W`, `X`, `Y`, `Z`.
   - The stability policy: any string valid in v0.1 remains valid, with
     identical meaning, in every later version.
6. **Non-normative note**: `describe` output is a human-readable convenience and
   not part of the stable language.
7. Include the documented example strings (from the parser's example block and
   the golden tests) as worked examples; every example in the document must be
   exercised by a test somewhere in the suite.

## Property-based tests

A new `tests/test_grammar.py` using hypothesis (already a dev dependency):

1. **Determinism**: register and use a hypothesis profile with
   `derandomize=True` so runs are reproducible; bound example counts and sizes
   so the whole suite stays fast.
2. **Valid-construction property**: composite strategies generate architecture
   strings *together with a compatible input shape* — linear chains with valid
   widths/scales, optionally prefixed by conv/pool stacks whose `k`/`s`/`p`
   values and input sizes are co-generated so every spatial dimension stays
   ≥ 1 through the stack, with a boundary `F`. Property: `parse_component`
   succeeds and `build` constructs a model (shape validity is proven by
   construction succeeding).
3. **Invalid-construction property**: strategies mutate valid strings with
   reserved characters, unknown letters, unknown enum codes, and malformed
   named arguments. Property: the documented exception type (`ParseError` or
   `ArgumentError`, both `NNBoltError`) is raised — never anything else.
4. **Round-trip properties**: generated canonical params dicts satisfy
   `to_params(bolt_from_params(p)) == p`; generated representable strings in
   canonical order satisfy `bolt_from_params(to_params(s)) == s`.

## Binding constraints

The repository agent ruleset (`AGENTS.md`, repo root) applies in full. In
particular: never run any git command that writes history; stop at the end and
report with a proposed commit message; `ruff check`, `ruff format --check`,
`mypy`, and the full pytest suite must pass before proposing the commit. No
library-code changes: this work order adds documentation and tests only. The
coverage floor is 100 and stays there. No new dependencies.

## Acceptance criteria

- `docs/grammar.md` contains all seven content sections; every terminal
  enumeration matches the metadata module exactly; every claim about behavior
  is one the test suite demonstrates.
- The property tests pass deterministically; the invalid-construction property
  confirms documented exception types only.
- Every example string in the grammar document is exercised by a test.
- No diff to `src/`. All four gates pass; coverage remains 100%.

## Deliverables

A stopped, uncommitted working tree containing `docs/grammar.md`,
`tests/test_grammar.py`, the `AI_USAGE.md` line, and the updated
`docs/ROADMAP.md` status row — plus a report with the coverage confirmation, any
implementation/grammar disagreements found (these are STOP-and-report items, not
things to paper over), and a proposed Conventional Commit message of type
`docs(grammar):` with the appropriate `Co-Authored-By` trailer.

## Out of scope

Any change under `src/` (if the grammar exposes a defect, report it for a
follow-up fix), README and user documentation (WO-13), public API changes, and
any new dependency.

## On completion

Update this work order's row in `docs/ROADMAP.md` from `pending` to `done`
(include it in the proposed commit).
