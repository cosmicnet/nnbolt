# Human steering log

This log records the project owner's direction, corrections, and design rulings at
each stage of NNBOLT's development. It is the human-side companion to `AI_USAGE.md`:
that file discloses what AI tools contributed; this one records where human review
changed the outcome. The pattern it documents is consistent. AI assistance was
productive, and it was also repeatedly wrong in ways that only sustained human review
caught: narrowed capability, invented restrictions, process drift, and incomplete work
presented as complete. Entries are condensed from the working sessions, earliest stage
first.

## Process design (before WO-01)

- Defined the transparent work-order process: every work order is specified and
  committed publicly before implementation begins, implemented by an agent, reviewed
  independently, and committed only by the owner. No agent runs any git command that
  writes history.
- Required all public text to stand alone for an outside reader: commit messages and
  documentation must not reference private planning context. Rejected early
  commit-message drafts that failed this test.
- Corrected the framing of the project's documentation from an AI-centric account to
  something that reads better for humans.

## Migration and early work orders (WO-01 through WO-05)

- Caught multiple documentation errors in the initial migrated files that the
  assisting model had missed, and required repeated independent re-checks; each pass
  surfaced further defects. This set the standard that review ends when passes stop
  finding problems, not when the first pass looks clean.
- Enforced the spec-first rule in practice when the sequence began to drift:
  specifications are committed before implementation, not alongside it.
- Ruled on the foundational design decisions: the package name and its expansion,
  the Python version floor, the configurable block limit, the component emission
  order, inclusion of the parameter-dictionary inverse, no compatibility aliases,
  and the syntax reservations for future recurrent and branching support.
- Supplied and interpreted the institutional context (studentship agreement and IP
  position), corrected the assistant's misreading of its dates and terms, and
  directed that the software's non-commercial nature be emphasized in external
  communication.

## Language completeness (WO-06 through WO-10d)

- Discovered that the migration had silently narrowed the original module's defining
  feature, input-adaptive sizing: adaptive size expressions had been reduced to
  fixed forms, and the assisting model initially defended the narrowing. The owner
  rejected every convenience-based justification and set the governing principle:
  every torch.nn capability that composes in nn.Sequential (one tensor in, one
  tensor out) is included unless there is a structural reason otherwise, and every
  exclusion is documented with its reason. This ruling produced work orders 10b,
  10c, and 10d.
- Rejected weak exclusion arguments case by case ("it belongs in a later version",
  "users rarely need it") while accepting structural ones (paired-tensor layers,
  stateful recurrence), and ruled personally on each contested inclusion, including
  the full activation set, embedding, upsampling, and the Lazy-class exclusion.
- Arbitrated implementing-agent conflicts with locked tests three times
  (rank-restricted arguments, the complete ceil-mode arithmetic, the full enum
  list), choosing correctness over test preservation each time.
- Set the code-comment standard after rejecting oversized comment blocks: short
  WHY-comments placed at the code they explain. Twice required restoration of
  explanatory comments that agents had silently dropped while increasing the code's
  complexity.
- Established that comprehension questions receive explanations, never edits, after
  the assistant modified the grammar in response to a question; the change was
  reverted and the boundary held thereafter.
- Required five successive review passes of the WO-10d specification; every pass,
  including the fifth, found real defects the earlier passes missed. This showed that
  even with the latest OpenAI and Anthropic models, human-led review was still vital to
  ensuring defects were detected and dealt with.

## WO-10d review and repair

- Directed a multi-angle adversarial review of the completed implementation rather
  than accepting passing gates: five independent review angles (documentation
  conformance, component interactions, grammar conformance, error paths and
  metadata, and backend-equivalence fuzzing across roughly twelve thousand
  configurations). The review confirmed the shape arithmetic exactly and surfaced
  one critical defect, several major validation gaps, and an integrity defect
  (error messages shaped to keep stale tests passing), all fixed before commit.
- Overruled an undiscussed lexical restriction the review surfaced (a mandatory
  decimal point in upsampling scales), required a full audit of similar cases, and
  ruled on each: integer scales and norm types admitted; the backend-enforced ratio
  form kept; the volumetric pixel-shuffle restriction kept for its structural
  reason.
- Removed work-order and test vocabulary from the grammar document on the principle
  that the grammar describes the language, not the process that produced it.
- Asked why newly added errors lacked the parser's character locations. This aligned
  the new messages immediately and specified full character locations for all
  resolution errors in WO-11, so that a failure among repeated identical components
  in a long string is locatable from the message alone.

## WO-11 and hardening

- Set a code-style rule the tooling had not enforced: plain punctuation only in
  code files.
- Caught incomplete docstrings on newly added private classes that both the
  implementing agent and the reviewing model had passed. This exposed two holes in
  the written standard (private objects were exempt, and completeness was never
  required), producing a tightened AGENTS.md rule recorded as originating from
  human review, and a mechanical docstring-validation gate in the WO-12
  specification.
- Rejected regression tests that assert one-off migration facts (removed names
  staying absent) as automation bloat: removals are verified once during review,
  and lasting tests pin current contracts only. Work-order acceptance criteria are
  now worded so that agents do not automate them into permanent tests.
- Commissioned this log so that the steering itself is part of the public record
  alongside the AI contribution log.

## WO-12

- Arbitrated a fourth implementing-agent conflict: the specification named a
  numpydoc validation command from an older package layout, and the agent stopped
  and reported as required. The owner relayed the verified correction as an
  authorized deviation, recorded in the agent report and the review.
- Questioned duplicated Parameters and Attributes sections on dataclass
  docstrings, exposing a defect in the written docstring rule itself; the rule
  now requires coinciding sections to be documented once, and a validator
  exception the duplication had forced became unnecessary and was removed.
- Rejected as unacceptable the type-level breakage of the parameter round trip
  (strict checking would not accept `to_params` output fed to `from_params`
  without casts) and ruled for accepting any read-only mapping over widening
  the return type, keeping the output contract truthful.
- Flagged the one remaining cast in the tests, which erased a public entry
  point's whole signature to assert its None-return contract; it was replaced
  with a single named, justified suppression that keeps the call type-checked.

## WO-13

- Authorized, when the implementing agent asked, the punctuation cleanup of the
  grammar document required by the documentation style rules.
- Directed the editorial review's focus to voice, audience comprehension,
  coverage, and verbosity, then ruled on its findings: informal notation
  legends now follow each published example, the parameter conversion states
  its grid-search and experiment-record purpose, and the description-stability
  caveat appears alongside the README example.
- Rejected the first contribution guide as describing the project's internal
  process rather than how an outside contributor works, and directed a rewrite
  around contributor entry points. Ruled that AI-assisted contributions must
  follow the project's own transparency flow, with the complete prompt
  published in the pull request, and that a full Contributor Covenant code of
  conduct be adopted.
- Twice caught documentation prose wrapped short of the 88-column standard and
  required a mechanical reflow in place of hand wrapping.

## WO-14

- Obtained institutional approval for the open-source release and the University's
  confirmation of the copyright notice, and chose the BSD 3-Clause licence over MIT
  for its clause protecting contributors' names.
- Overruled a proposal to raise the minimum PyTorch version after tests failed on
  older ones, ruling that notation an older version supports must be allowed to work.
  Building every example on those versions showed that the library already behaved
  this way, so the requirement stayed and the documentation was corrected instead.
- Questioned a specification that wrote out the work instead of describing it. The
  workflow and hook configuration became descriptions, leaving their design to the
  implementing agent and keeping the review independent.
- Replaced the temporary ban on agents adding a licence with a lasting rule that
  licence terms change only at the owner's explicit request.
- Arbitrated a conflict the implementing agent raised before starting: the 88-column
  limit applies to lines a change adds or modifies, not to fixed-format records and
  tables.
- After a failed CI test from a library update, decided to pin version numbers for CI
  libraries.

## Paper planning

- Removed AI-written notes from the plan for the paper after checking the
  University's latest rules on generative AI (which are still evolving) and wanting to
  play safe. Settled on using the chosen journal's own template, and keeping the paper
  out of the repo unless that journal requires a copy in it.
