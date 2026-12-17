# AI usage log

Append-only, contemporaneous log of AI assistance on this project: one line per
substantive contribution, format
`YYYY-MM-DD | tool + version | scope (files/feature) | nature of assistance`.
Existing entries are never edited or deleted. Per-commit disclosure is additionally
made via `Co-Authored-By` trailers; the process is described in
`docs/work-orders/README.md`.

The initial commit (`d7322a2`) is deliberately human-authored, with no AI
assistance.

2026-07-12 | Claude Fable 5 (Anthropic), Claude Code | AGENTS.md, AI_USAGE.md, docs/ROADMAP.md, docs/work-orders/ | project planning and document drafting under owner direction; owner-reviewed
2026-07-12 | GPT-5.6 Sol Codex (OpenAI) | WO-01 packaging and tooling baseline | implemented packaging, quality-tool configuration, mechanical formatting, and verification
2026-07-12 | GPT-5.6 Sol Codex (OpenAI) | WO-02 characterization and regression tests | rewrote test coverage for current behavior and known defects, updated quality configuration, and verified acceptance gates
2026-07-12 | GPT-5.6 Sol Codex (OpenAI) | WO-03 parser safety and activation metadata | replaced dynamic argument evaluation with explicit parsing, repaired activation options, added logging, and promoted regression coverage
2026-07-12 | GPT-5.6 Sol Codex (OpenAI) | WO-04 parameter-dictionary emitter | rewrote contiguous block handling and validation, added configurable caps, promoted regressions, and expanded tests
2026-07-13 | GPT-5.6 Sol Codex (OpenAI) | WO-05 package restructure | moved the library to a typed src-layout package, introduced public exceptions and lazy PyTorch loading, reorganized tests, and verified packaging and quality gates
2026-07-13 | GPT-5.6 Sol Codex (OpenAI) | WO-06 shape engine | implemented metadata-driven shape propagation, purified component parsing, integrated constructor resolution, added tests, and ratcheted coverage
2026-07-14 | GPT-5.6 Sol Codex (OpenAI) | WO-07 convolutional components | implemented rank-driven convolution, pooling, flatten, spatial dropout, shape propagation, and golden coverage
2026-07-15 | GPT-5.6 Sol Codex (OpenAI) | WO-08 activation expansion | expanded and froze activation metadata, added signed numeric parsing and version availability messaging, and verified coverage
2026-07-15 | GPT-5.6 Sol Codex (OpenAI) | WO-09 parameter-block conversion | generalized parameter emission to convolutional blocks, added inverse conversion and round-trip coverage, and removed the typing relaxation
2026-07-15 | GPT-5.6 Sol Codex (OpenAI) | WO-10 formal grammar and property tests | authored the normative language definition, deterministic grammar properties, metadata checks, and example coverage
2026-07-16 | Claude Fable 5 (Anthropic), Claude Code | WO-01..WO-10 implementation reviews | independent verification of gates and spec compliance for every implementing commit to date, with occasional review-stage corrections included in those commits; owner reviewed and decided throughout
2026-07-18 | GPT-5.6 Sol Codex (OpenAI) | WO-10b expression completeness | implemented original-input symbols, general size expressions, metadata-driven placement, per-dimension adaptive targets, documentation, and tests
2026-07-19 | Claude Fable 5 (Anthropic), Claude Code | WO-10b..WO-10c reviews and in-flight guidance | independent gate and backend verification; review-stage corrections (per-dimension separator revision, grammar normalization, docstring completion); drafted owner-approved design authorizations for implementing-agent backend conflicts (rank-dependent arguments, complete ceil-mode arithmetic); owner reviewed and decided throughout
2026-07-19 | GPT-5.6 Sol Codex (OpenAI) | WO-10c argument completeness | implemented complete existing-component arguments, per-dimension geometry, backend-accurate shape arithmetic, documentation, and tests
2026-07-19 | GPT-5.6 Sol Codex (OpenAI) | WO-10d component completeness | implemented complete Sequential-compatible layer metadata, shape rules, validation, executable inventory, grammar, and tests
2026-07-20 | Claude Fable 5 (Anthropic), Claude Code | WO-10d adversarial review and corrections | five-angle independent review against live torch, including backend-equivalence fuzzing; review-stage corrections to validation gaps, parser argument handling, grammar text, and tests; owner reviewed and decided throughout
2026-07-26 | GPT-5.6 Sol Codex (OpenAI) | WO-11 public API polish | implemented keyword-only public entry points, torch-free validation, component-located argument errors, API documentation and tests, and typing-override removals
2026-07-26 | Claude Fable 5 (Anthropic), Claude Code | WO-11 review | independent gate and live-probe verification of the keyword API, error locations, and torch-free validation; review-stage grammar correction documenting error locations; owner reviewed and decided throughout
2026-07-31 | GPT-5.6 Sol Codex (OpenAI) | WO-12 strictness ratchet | expanded lint and strict typing, added branch coverage and warning gates, completed NumPyDoc validation, and verified all quality gates
2026-07-31 | Claude Fable 5 (Anthropic), Claude Code | WO-12 review | independent verification of every ratcheted gate, behavior-freeze probes for message and signature stability, and configuration audit; owner reviewed and decided throughout
2026-08-02 | GPT-5.6 Sol Codex (OpenAI) | WO-13 user documentation | created the tested examples, README, Sphinx site, API reference, contribution guide, and documentation build configuration under human review
2026-08-02 | Claude Fable 5 (Anthropic), Claude Code | WO-13 review and corrections | independent gate and documentation-build verification with an editorial pass; at owner direction, added notation legends and README clarifications, reflowed documentation prose to the line-fill standard, and rewrote the contribution guide around external contributors with a Contributor Covenant code of conduct
2026-12-16 | GPT-6.3 Astra Codex (OpenAI) | WO-14 licence, CI, changelog and citation | added the BSD 3-Clause licence and package metadata, CI workflow, changelog and citation, updated documentation, repaired pre-commit hooks, and verified the wheel, quality gates and torch 2.3 compatibility with signature-based normalization skips
2026-12-16 | Claude Fable 5.2 (Anthropic), Claude Code | WO-14 specification and review | drafted the specification with measured PyTorch version support; independently verified the gates, package metadata, exact-text files and hooks, and ran the Linux continuous-integration jobs locally
2026-12-16 | GPT-6.3 Astra Codex (OpenAI) | WO-15 release preparation | added release and coverage workflows, a pytest hook, hosted documentation configuration, package classifiers, badges and installation guidance, and verified the distributions, installed wheel, documentation and quality gates
2026-12-17 | Claude Fable 5.2 (Anthropic), Claude Code | WO-15 specification and review | drafted the specification; independently verified the gates, commit hooks, documentation build and README links, and ran the release build and quality jobs locally; replaced a required repository setting in the release workflow with the built-in owner check
