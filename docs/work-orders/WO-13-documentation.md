# WO-13: Documentation

Work order 13 of the NNBOLT development series. The work-order process is described
in `docs/work-orders/README.md`; the full sequence (WO-01 through WO-16) is in
`docs/ROADMAP.md`.

Proposed commit type: `docs:`

## Objective

Give the project its user-facing documentation: a README, a buildable Sphinx site
with a full API reference, runnable examples, and a contribution guide. Nothing in
this work order changes code, tests, or the language; its output is documentation
and the small amount of configuration needed to build it.

## Framing rules (binding for every page)

1. NNBOLT is a notation and library designed and developed by its human author.
   Development used AI assistance under human review; that is disclosed in
   `AI_USAGE.md`, with the human steering record in `docs/STEERING.md`. The
   README's development section states exactly this and links both files. No
   page may frame the project as AI-built.
2. `docs/grammar.md` stays the single normative source for the language. The
   documentation links to or includes it; it MUST NOT restate, summarize, or
   paraphrase normative rules in a second place where they could drift. Informal
   explanation with examples is welcome; duplicated rules are not.
3. Work-order and process vocabulary appears only in the development section of
   the README and the contribution guide, never in user-facing usage pages.
4. All public text stands alone for an outside reader: no private planning
   references, no session context, no development anecdotes beyond what
   `docs/STEERING.md` already records.
5. No em or en dashes in any file; only AGENTS.md and AI_USAGE.md may contain
   them. Line length 88 applies to documentation source files as well as code.

## Deliverable content

1. **`README.md`** (repo root): what NNBOLT is and the problem it solves (compact
   architecture strings that validate, describe, and build torch models, with
   sizes that adapt to the input); a quickstart with install-from-source
   instructions and a worked example covering `build`, `validate`, `describe`,
   and the params round trip; a short feature list (input-adaptive symbols and
   expressions, rank-driven layer families, located errors, torch-free
   validation, flat-parameter conversion); supported versions stated honestly
   (Python floor from `pyproject.toml`, the torch floor, and the torch version
   the completeness inventory pins); a language section that links
   `docs/grammar.md`; the development section per framing rule 1; and a license
   status line matching the ROADMAP statement (LICENSE deliberately absent until
   institutional release approval completes). No badges before WO-14 and no
   PyPI instructions before WO-15.
2. **Sphinx site** under `docs/`: `furo` theme, API reference generated from the
   NumPyDoc docstrings for every public name in `__all__`, the grammar included
   as-is via a markdown bridge, a usage page expanding the README quickstart,
   and pages linking the roadmap, steering log, and AI usage log. The build must
   pass warnings-as-errors (`sphinx-build -W`). Record the exact build command
   in the site's own README note or `docs/conf.py` docstring.
3. **Examples**: every code block shown in the README and the usage page is
   copied from a passing test. Add a test module that pins each documented
   example verbatim (string, input, expected output shape or value), so the
   documentation cannot silently rot. Reuse existing tested examples wherever
   they fit rather than inventing new ones.
4. **`CONTRIBUTING.md`** (repo root): how the project develops (spec-first work
   orders, independent review, human-only git), the gate commands from
   AGENTS.md, the AI-disclosure expectation for contributions, and where design
   authority lives (the grammar and the roadmap).

## Binding constraints

The repository agent ruleset (`AGENTS.md`, repo root) applies in full. In
particular: never run any git command that writes history; stop at the end and
report with a proposed commit message; every gate must pass before proposing
the commit. No changes to `src` or to existing tests beyond the authorized
revisions. Dependency changes are limited to the `docs` extra: add only what
the Sphinx build itself requires (for example a markdown bridge such as
`myst-parser`), each addition named in the report.

## Authorized test revisions

- A new test module MAY be added to pin the documented examples.
- No existing test may be modified, deleted, or weakened.

## Tasks

1. Write `README.md` per the deliverable content and framing rules.
2. Build the Sphinx site: configuration, API reference, grammar inclusion,
   usage page, and linked project records; make `sphinx-build -W` pass.
3. Add the documented-examples test module.
4. Write `CONTRIBUTING.md`.
5. Update the `docs` extra with the build dependencies actually needed.
6. **`AI_USAGE.md`**: append one line for this work order, following the
   AGENTS.md AI-usage-log rules in full.

If any of this contradicts observed behavior or a locked test, STOP and report
instead of improvising.

## Acceptance criteria

- Every gate passes unchanged (ruff, format, mypy strict, pytest with branch
  coverage at 100, numpydoc), plus `sphinx-build -W` completing cleanly.
- Every README and usage-page code block has a verbatim counterpart in the
  documented-examples test module, and all pass.
- `git diff` shows no change under `src` and none to existing tests.
- The framing rules hold on every page, including the dash rule; the grammar
  is not restated anywhere.
- The API reference covers every public name in `__all__` with its docstring
  rendered.

## Deliverables

A stopped, uncommitted working tree containing the README, contribution guide,
Sphinx site, examples test module, `docs` extra update, and the `AI_USAGE.md`
line, plus the updated `docs/ROADMAP.md` status row and a report with the
Sphinx build output summary, any dependency additions, any conflicts
encountered, and a proposed Conventional Commit message of type `docs:` with
the appropriate `Co-Authored-By` trailer.

## Out of scope

CI workflows and badges (WO-14), PyPI packaging, changelog, citation metadata
(WO-14/15), the LICENSE file (post-approval), the software paper (WO-15/16),
and any change to code or language behavior.

## On completion

Update this work order's row in `docs/ROADMAP.md` from `pending` to `done`
(include it in the proposed commit).
