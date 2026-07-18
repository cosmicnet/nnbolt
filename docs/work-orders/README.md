# Work orders

This library began as hand-written code: the initial commit is the human-authored
baseline, extracted from a private research framework where the notation had been
developed and used. Its subsequent development into a releasable package is
co-developed: the human owner makes the design decisions, and increments of work are
implemented by AI agents under human review. Each `WO-NN-*.md` file in this directory
is the specification — in effect, the prompt — given to the implementing agent for
one such increment. The full sequence of planned work orders is in
[../ROADMAP.md](../ROADMAP.md); the rules binding every agent are in the repo-root
`AGENTS.md`.

The process, designed for auditability:

1. The owner and a planning agent draft a work-order spec; the owner reviews and
   commits it here (a `docs:` commit) **before any implementation starts**, so the
   history shows the prompt preceded the code it produced.
2. An implementing agent executes the spec. Agents never commit: at a commit-worthy
   point the agent stops and reports a summary and a proposed Conventional Commit
   message.
3. The owner reviews the diff — a review that may include corrections from the
   owner and from a reviewing agent, disclosed in `AI_USAGE.md` — and makes the
   implementing commit (signed, with a `Co-Authored-By` trailer disclosing the
   implementing AI tool).

Together with `AI_USAGE.md` (the append-only assistance log) and the per-commit
trailers, these specs form the project's contemporaneous record of AI involvement.
