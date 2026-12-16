# AGENTS.md — Rules for AI agents

Rules for all AI-agent work on this project. These are absolute; only the human owner
(Lyle Hopkins) may override, explicitly, in-session. Do not fetch external style guides,
PEPs, or tutorials — everything needed is in this file and the repo configs.

## Git and GitHub — hard rules

- NEVER run `git commit`, `git push`, `git merge`, `git rebase`, `git tag`, `git reset`,
  `git cherry-pick`, `git commit --amend`, or any command that writes to git history.
- NEVER create or delete branches. NEVER stage-and-commit "helpfully".
- NEVER install or invoke `gh`, or call any GitHub API. NEVER open PRs or issues.
- Read-only git is fine: `git status`, `git diff`, `git log`, `git show`, `git blame`.
- At a commit-worthy point (feature complete, bug fixed, tests green): STOP. Report
  (1) a summary of the changes, (2) a proposed commit message. The human reviews,
  commits, and pushes. All commits and pushes are human-gated, no exceptions.
- NEVER rewrite, squash, or otherwise disturb existing history, especially any
  pre-AI baseline commit or tag — they are provenance evidence for publication.

## Proposed commit messages

- Conventional Commits: `type(scope): imperative summary` — types: `feat` `fix` `docs`
  `test` `refactor` `perf` `build` `ci` `chore`. Append `!` for breaking changes.
- Summary ≤72 chars. Body explains what and why, not how. Never claim work not done;
  never omit known failures.
- Include the trailer `Co-Authored-By: <model name> <noreply@anthropic.com>` (or the
  equivalent for the tool in use) — AI assistance is disclosed per-commit by policy.

## Publishing and external services — hard rules

- NEVER upload to PyPI or TestPyPI, mint a DOI, trigger a Zenodo archive, create a
  Read the Docs project, or send project content to any external service.
- NEVER add, remove, or change licence terms (the `LICENSE.txt` file, its copyright
  line, or the `license` field in `pyproject.toml`) unless the human owner explicitly
  asks for that change; an agent never decides on its own that the licence needs
  changing.
- CI workflow files may be created/edited in the working tree, but never triggered.

## Code style

- PEP 8. `snake_case` functions/variables/modules, `PascalCase` classes,
  `UPPER_CASE` constants, `_leading_underscore` for private.
- Line length 88. Four-space indents. Imports grouped stdlib / third-party / local.
- Formatting and linting are Ruff's job, using the repo `pyproject.toml` config.
  `ruff check src tests` and `ruff format --check src tests` must pass before
  proposing a commit.
  Never hand-format against Ruff; never add per-line `# noqa` without a stated reason.
- Naming: nouns for classes/modules (`ShapeTracker`), verbs for functions
  (`propagate_shape`), question forms for booleans (`is_stable`, `has_bias`).
- Comments explain WHY (constraints, non-obvious decisions, algorithm/paper names),
  never restate WHAT the code does. No narration comments ("now we loop over..."),
  no comments addressed to the reviewer, no TODO without an owner note.

## Typing

- Type hints on every public function/method signature, including return types.
- Modern syntax: `list[int]`, `dict[str, float]`, `int | None` — not `List`,
  `Optional`, `Union`.
- `mypy src tests` must pass with the repo config before proposing a commit.
- Public packages ship a `py.typed` marker.

## Docstrings — NumPyDoc

- Every module, class, function, and method — public or private — has a
  docstring. First line: one-sentence imperative summary ("Split a dataset...",
  not "Splits..."). Module docstrings list the module's public exports with
  one-line summaries.
- A docstring is complete, not just present: every parameter, attribute,
  return value, yield, and raised exception appears in its section. A class
  docstring documents its constructor parameters under `Parameters` and its
  instance attributes under `Attributes`; when the two coincide, as with
  dataclass fields, document them once under `Attributes` and omit
  `Parameters`. `__init__` itself carries no docstring. A bare one-line class
  docstring is complete only for a class with no constructor parameters and
  no attributes worth naming.
- NumPyDoc format, sections in this order (omit empty ones):
  `Parameters`, `Attributes`, `Returns`, `Yields`, `Raises`, `See Also`,
  `Notes`, `References`, `Examples`.
- Skeleton:

  ```python
  def split_dataset(data: np.ndarray, test_fraction: float = 0.2,
                    seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
      """Split a dataset into training and test partitions.

      Parameters
      ----------
      data : np.ndarray
          Samples to split, shape ``(n_samples, n_features)``.
      test_fraction : float, default 0.2
          Fraction of samples held out for testing.
      seed : int or None, optional
          RNG seed; ``None`` gives a nondeterministic split.

      Returns
      -------
      train, test : np.ndarray
          The two partitions.

      Raises
      ------
      ValueError
          If ``test_fraction`` is not in ``(0, 1)``.
      """
  ```

- Do not restate types the signature already gives beyond the NumPyDoc type line.
- Math goes in `Notes` (`.. math::`); cited papers go in `References`; runnable
  doctest-style usage goes in `Examples`.
- The NumPyDoc completeness gate must pass from the repository root. In PowerShell:

  ```powershell
  python -m numpydoc lint --config . `
      (Get-ChildItem -LiteralPath src -Recurse -Filter *.py)
  ```

  In a POSIX shell (macOS, Linux):

  ```bash
  python -m numpydoc lint --config . $(find src -name '*.py')
  ```

## Testing

- pytest only. New public behaviour gets tests in the same change; bug fixes get a
  regression test that fails without the fix.
- Use `@pytest.mark.parametrize` for case tables, fixtures for shared setup, mocking
  for I/O/network/time/randomness. Tests must not touch the network or real datasets.
- Seed all randomness in tests and examples.
- The full test suite must pass locally with `pytest` before proposing a commit.
  Never weaken, skip, or delete a failing test to get green; report the failure instead.
- Keep coverage at or above the configured threshold; add tests, don't lower it.

## Dependencies and packaging

- `pyproject.toml` (PEP 621) is the single source of truth; hatchling backend.
  Never create `setup.py`, `setup.cfg`, or `requirements.txt`.
- NEVER add, remove, or upgrade a dependency without explicit approval. When
  proposing one: name, why, licence, and what it replaces.
- Version numbers follow SemVer; the human bumps versions.
- User-visible changes add an entry under `## [Unreleased]` in `CHANGELOG.md`; the
  human dates that section at release.

## Research integrity — hard rules

- NEVER produce figures, plots, or numerical results directly from a prompt or by
  hand. Every figure must come from committed, runnable plotting code applied to
  real data, so it is auditable and reproducible. Refining existing plotting code
  is allowed and encouraged.
- NEVER fabricate, estimate, or "fill in" data, metrics, benchmark numbers, or
  citations. Unknown means unknown — say so.
- NEVER write, edit, or rewrite paper or thesis prose. AI contribution to
  publications is limited to structure/outlines taken from journal requirements,
  note-form content, factual checking, and feedback on human-written text.
- NEVER move confidential or non-anonymised research data into this repo, into
  prompts, or to any external tool.
- Experiments: fix and record seeds; record package versions; make runs repeatable.

## AI usage log

- After any substantive AI contribution (new module, significant refactor, test
  scaffolding, generated docs), append one line to `AI_USAGE.md`:
  `YYYY-MM-DD | tool + version | scope (files/feature) | nature of assistance`.
- Identify yourself precisely: the exact model name and version in use, never a
  product family name. If a prior `AI_USAGE.md` entry was made by the same tool
  and model, reuse its identifier string verbatim; if you cannot determine your
  precise identity, ask the human owner instead of guessing. The commit
  message's `Co-Authored-By` trailer uses the same identifier.
- Append-only. Never edit or delete existing entries. Date entries the day the
  work is actually done.

## Secrets

- No tokens, keys, credentials, or personal data in the repo, configs, tests, or
  proposed commits — ever.

## Stop and ask before

- Anything in a "hard rules" section above.
- Adding/changing dependencies, public API signatures, or config thresholds.
- Deleting files you did not create this session.
- Anything that would be visible outside the local machine.
