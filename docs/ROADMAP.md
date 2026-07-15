# NNBOLT Roadmap

NNBOLT is a compact string notation for describing, storing, and building neural
network architectures. It began as a hand-written module inside a private research
framework; this repository develops it into a standalone, publishable package with a
formal grammar and an accompanying software paper. Development proceeds through the
work orders below — see [work-orders/README.md](work-orders/README.md) for how each
one is specified, executed, and committed.

This roadmap is the plan of record. Each work order's detailed specification is
committed to `docs/work-orders/` before its implementation begins; the status column
here is updated as part of each work order's implementing commit.

## Version 0.1 — the publishable release

The v0.1 library will: parse a compact sequential architecture string covering linear
and convolutional component families; validate syntax and arguments with clear
errors; propagate shapes automatically (the rank of the running shape selects the
layer family, so the same letters serve tabular, sequence, and image inputs); build
an equivalent `torch.nn.Sequential`; render a human-readable description; convert
both ways between architectures and flat parameter dictionaries for grid search and
database storage; and ship a formal grammar that also reserves syntax for future
versions, so any v0.1 string remains valid forever.

Settled design decisions: layer sizes are output-only (inputs always come from shape
propagation); digits are reserved for future residual ring-closure syntax and
parentheses for future branching, so neither may appear in component or enum codes;
plain dicts as the parsed representation; spatial dropout as `Ds` (rank-inferred);
parameter-dict emission order defaults to linear→norm→activation→dropout and is
configurable; no hard limit on parameter-dict block counts; string-valued named
arguments use single-letter codes mapped in component metadata (e.g. GELU
`a=t` for `approximate="tanh"`), never raw backend strings; activations newer than
the supported torch floor are feature-detected rather than raising import errors;
Python ≥ 3.10.

## Work orders

| WO | Scope | Commit type | Status |
|----|-------|-------------|--------|
| 01 | Packaging and tooling baseline (pyproject, pre-commit, formatting) | `build:` | done |
| 02 | Characterization tests + regression tests for known defects | `test:` | done |
| 03 | Remove `eval()` from argument parsing; repair activation metadata | `fix:` | done |
| 04 | Fix parameter-dict emitter defects; remove hard layer limit | `fix:` | done |
| 05 | Restructure as a src-layout package with an exception hierarchy | `refactor:` | done |
| 06 | Shape engine: shape-tuple tracking with rank-driven rules | `feat:` | done |
| 07 | Convolutional components: conv, pooling, flatten, spatial dropout | `feat:` | done |
| 08 | Expand the activation set; freeze the code table | `feat:` | done |
| 09 | Generalize `from_params` to conv blocks; add `to_params` | `feat:` | done |
| 10 | Formal grammar (EBNF + reserved syntax) and property-based tests | `docs:` | pending |
| 11 | Public API polish (`build`, `parse`, `validate`, `describe`, params) | `feat!:` | pending |
| 12 | Strictness ratchet: full lint/type/coverage targets | `chore:` | pending |
| 13 | Documentation: README, examples, Sphinx, contribution guides | `docs:` | pending |
| 14 | CI workflows, changelog, citation metadata | `ci:` | pending |
| 15 | Release preparation; paper skeleton — journal-required outline and note-form content only, no prose | `docs:` | pending |
| 16 | Paper prose, written by the human author; AI role is review and feedback only, never writing or editing the text | `docs:` | pending |

A `LICENSE` file is deliberately absent until institutional approval for an
open-source release is complete; it will be added before the repository becomes
public, alongside the release workflow.

## Beyond v0.1

The v0.1 grammar (WO-10) reserves syntax for these, so adding them later cannot
invalidate any v0.1 string:

- Residual/skip connections via ring-closure digits (`L[64]1AreL[64]Are1L[o]`).
- Branching via parentheses, with explicit merge operators; a DAG builder beyond
  `nn.Sequential`.
- Additional layer families, with component letters already reserved: recurrent
  (`R`), further normalizations (`N`), transposed convolutions (`T`), embeddings
  (`E`), upsampling (`U`), and merge operators for branching (`M`).
- Letters not yet allocated stay free for future components: `G`, `H`, `I`, `J`,
  `K`, `O`, `Q`, `S`, `V`, `W`, `X`, `Y`, `Z`.
- Backend abstraction, if users need non-PyTorch output.
