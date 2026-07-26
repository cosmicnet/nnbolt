# WO-11 — Public API polish

Work order 11 of the NNBOLT development series. The work-order process is described
in `docs/work-orders/README.md`; the full sequence (WO-01 through WO-16) is in
`docs/ROADMAP.md`.

Proposed commit type: `feat!:`

## Objective

Finalize the public API: keyword-based entry points (`input_dim` / `input_shape` /
`output_dim` — the `d` and `o` symbols stay notation-internal), the `parse` and
`from_params` renames with no aliases, and a new torch-free `validate`. Argument
errors also gain the scanner's character location, so a failing argument is
findable in long strings with many repeated components. This is the breaking
commit; after it, the API is what the documentation and paper will describe.

## The public surface after this work order

```python
import nnbolt

components = nnbolt.parse("L[64]AreL[o]")
nnbolt.validate("L[64]AreL[o]", input_dim=10, output_dim=1)
model = nnbolt.build("L[64]AreL[o]", input_dim=10, output_dim=1)
model = nnbolt.build("C[32,k=3]BArePqa[1]FL[o]", input_shape=(3, 32, 32), output_dim=10)
text = nnbolt.describe("L[64]AreL[o]", input_dim=10, output_dim=1)
params = nnbolt.to_params("L[64]AreL[o]")
nnstring = nnbolt.from_params(params)
```

1. `parse(nnstring)` — renamed from `parse_component`; returns the component
   dicts unchanged.
2. `validate(nnstring, *, input_dim=None, input_shape=None, output_dim)` —
   new, torch-free: full syntax, argument, and shape validation (everything
   `build` checks except backend layer construction). Returns `None`; errors
   are raised, not returned.
3. `build(...)` and `describe(...)` — same keyword signature as `validate`.
   The old positional `(nnstring, d, o)` forms are removed.
4. Keyword rules for all three: `nnstring` is the only positional parameter;
   exactly one of `input_dim` (int, equivalent to a 1-tuple) or `input_shape`
   (tuple) must be given — both or neither raises `ArgumentError`;
   `output_dim` is keyword-only and required (its omission is a `TypeError`,
   as for any missing required keyword argument).
5. `from_params` — renamed from `bolt_from_params`, keeping its keyword
   arguments. No alias remains; nothing has been released, and the old name
   dies here.
6. `parse_arg` leaves the public surface (the internal `_parse_arg` remains).
7. Unchanged and still public: `to_params`, the exception hierarchy, and
   `bolt_meta`. `DEFAULT_MAX_BLOCKS` remains public but lives only in
   `nnbolt.params`; the package-level re-export is removed because rebinding
   a re-export is a no-op and can never behave as a setting. The per-call
   `max_blocks` argument stays the primary mechanism. `import nnbolt` stays
   torch-free with `build` lazy; the documented idiom is module-qualified
   calls (`nnbolt.build(...)`).

## Language note

The language repairs once planned here were superseded by the completeness
work orders: WO-10b's general multiplier redesign replaced the multiplier-dot
repair, and WO-10c's padding rework absorbed the explicit-zero-padding fix.
This work order changes no language semantics; it only renames and re-keys the
API surface. Update any signatures or symbol wording in `docs/grammar.md` and
in docstrings that the API change touches.

## Binding constraints

The repository agent ruleset (`AGENTS.md`, repo root) applies in full. In
particular: never run any git command that writes history; stop at the end and
report with a proposed commit message; `ruff check`, `ruff format --check`,
`mypy`, and the full pytest suite must pass before proposing the commit. Changed
functions get full typing and NumPyDoc docstrings; module docstrings and
`__all__` reflect the final surface. The coverage floor is 100 and stays there.
The exception set is fixed. No new dependencies.

## Authorized test revisions

- Every call site updates mechanically to the new names and keyword signatures;
  assertions are otherwise preserved.
- Exact-match argument-error assertions extend with the new character-location
  suffix; assertions are otherwise preserved.
- The torch-free subprocess test extends to `validate` and the renamed
  functions.

## Tasks

1. Implement the public surface and keyword rules; delete the old names.
2. Implement `validate` in a torch-free module, sharing the resolution path
   `build` uses so the two cannot drift.
3. Thread each component's character span from `parse` through argument and
   shape resolution so every `ArgumentError` also reports, in the scanner's
   form, the character index where the failing component begins and the input
   so far. A failure in a long string of repeated identical components must be
   locatable from the message alone.
4. Remove the package-level `DEFAULT_MAX_BLOCKS` re-export so
   `nnbolt.params.DEFAULT_MAX_BLOCKS` is the single live location; update the
   grammar's section 3 wording to match.
5. Apply the grammar and docstring updates that the API renames touch.
6. Update all tests per the authorized revisions; add signature-misuse tests
   (both shape kwargs, neither, missing `output_dim`) and `validate` tests
   (valid returns `None`; each error class propagates; works without torch).
7. Attempt to remove the mypy override for any module this work order
   substantially rewrites; drop per-file ignores that stop firing.
8. **`AI_USAGE.md`**: append one line for this work order, following the
   AGENTS.md AI-usage-log rules in full.

If any of this contradicts observed behavior or a locked test outside the
authorized revisions, STOP and report instead of improvising.

## Acceptance criteria

- The example block in "The public surface" runs exactly as written.
- Old names and positional signatures are gone: `parse_component`,
  `bolt_from_params`, public `parse_arg`, and `build("L[o]", 8, 2)` all fail.
- `validate` catches everything `build` catches short of backend construction,
  torch-free (subprocess-verified).
- Argument and shape errors report the failing component's character index and
  input-so-far prefix; a test distinguishes two identical repeated components
  by their reported indices.
- `docs/grammar.md` and the docstrings reflect the renamed surface.
- All four gates pass; coverage remains 100%.

## Deliverables

A stopped, uncommitted working tree containing the API, repair, documentation,
and test changes, the `AI_USAGE.md` line, and the updated `docs/ROADMAP.md`
status row — plus a report with the coverage confirmation, the mypy-override
outcome, any conflicts encountered, and a proposed Conventional Commit message
of type `feat!:` with the appropriate `Co-Authored-By` trailer.

## Out of scope

The strictness ratchet beyond opportunistic removals (WO-12), README and user
documentation (WO-13), CI (WO-14), and any new dependency.

## On completion

Update this work order's row in `docs/ROADMAP.md` from `pending` to `done`
(include it in the proposed commit).
