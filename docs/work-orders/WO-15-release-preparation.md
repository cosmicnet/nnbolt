# WO-15: Release preparation

Work order 15 of the NNBOLT development series. The work-order process is described in
`docs/work-orders/README.md`; the full sequence (WO-01 through WO-16) is in
`docs/ROADMAP.md`.

Proposed commit type: `docs:`

## Objective

Prepare the repository to become public and to release version 0.1.0: a workflow that
publishes the package, configuration for hosted documentation, coverage reporting,
badges, and documentation that reads correctly both on GitHub and on the package index.
It also catches formatting faults in continuous integration. Nothing under `src` or
`tests` changes.

## Design rules (binding)

1. Nothing is published without the owner. Publishing to PyPI starts only when the owner
   publishes a GitHub release, and then waits for the owner's approval through a
   protected GitHub environment.
2. A rehearsal comes first. The same workflow, started by hand, publishes the same build
   to TestPyPI and never to PyPI.
3. Publishing uses Trusted Publishing. No token or password is stored anywhere. Only the
   job that uploads holds the permission to do so; the job that builds does not.
4. A release whose tag does not match the version in `pyproject.toml` fails before
   anything is uploaded.
5. What is uploaded is what was tested. The build job installs the built wheel in a
   clean environment and runs the test suite against it.
6. Hosted documentation builds with warnings as errors, as the documented gate does.
7. Coverage reporting informs; it does not gate. The gate stays the 100% threshold in
   pytest, so an outage of the reporting service cannot fail a commit.
8. Links in the README work wherever the README is shown. PyPI does not resolve links
   relative to the repository.

## Deliverable content

### 1. `.github/workflows/release.yml` (new)

- Runs when a GitHub release is published, and by hand for a rehearsal.
- A build job checks the tag against the package version on a release, builds the wheel
  and the source distribution, confirms that PyPI will accept their metadata, tests the
  wheel per design rule 5, and passes both files to the upload jobs.
- One upload job per index. The PyPI job runs only for a published release, in an
  environment named `pypi`. The TestPyPI job runs only when started by hand, in an
  environment named `testpypi`, and skips files that are already there, because an index
  never accepts the same version twice.
- Uses `pypa/gh-action-pypi-publish@release/v1`, `actions/upload-artifact@v7`, and
  `actions/download-artifact@v8`, with checkout and setup actions at the versions
  `ci.yml` uses.

### 2. `.github/workflows/ci.yml`

- The quality job runs the pre-commit hygiene hooks over every file, so that faults such
  as trailing spaces fail there even when a contributor has not enabled the hooks.
- The quality job sends its coverage report with `codecov/codecov-action@v7`,
  authenticated through GitHub and not with a stored token. It does so only for pushes
  to `main` of the public repository, and a failed upload does not fail the job. The
  permission this needs is granted to that job alone.

### 3. `.pre-commit-config.yaml`

Add a local hook that runs the test suite when a commit touches Python files, so that a
failing test is caught before the commit is made.

### 4. `.readthedocs.yaml` (new)

Builds the Sphinx site on Ubuntu 24.04 with Python 3.14 from the `docs` extra, with
warnings as errors. The build does not download the CUDA packages that a default Linux
install of torch brings; the Sphinx configuration mocks torch.

### 5. `pyproject.toml`

- Classifiers for Python 3.10 through 3.14, scientific and research use, artificial
  intelligence, and typed code. No licence classifier, and no development-status
  classifier.
- `Documentation = "https://nnbolt.readthedocs.io"` and a `Changelog` entry in
  `[project.urls]`.

### 6. `README.md` and `docs/usage.md`

- A badge row under the README title: continuous integration, documentation, coverage,
  PyPI version, Python versions, and licence.
- Installation becomes `python -m pip install nnbolt`, with installing from source kept
  as the alternative for development. The statement that NNBOLT is not on PyPI goes.
- Every relative link in the README becomes an absolute one: user documentation points
  at the hosted site, and repository files point at GitHub.
- The README gains no fenced code block, because the documented-examples test pins its
  code blocks.

### 7. `CONTRIBUTING.md`

Say how to enable the hooks with `pre-commit install`, what they check, and that a
stopped commit may already have been corrected and only needs adding again.

## Binding constraints

The repository agent ruleset (`AGENTS.md`, repo root) applies in full. In particular:
never run any git command that writes history; stop at the end and report with a
proposed commit message; every gate must pass before proposing the commit.

- No change under `src` or `tests`.
- No dependency is added to `pyproject.toml`. A tool that only the release workflow
  needs is installed there.
- The workflows are written only: never pushed and never triggered. Nothing is uploaded
  to any service, and no account, project, or environment is created.
- The version stays `0.1.0`. The changelog date, the citation date, and the DOI are
  added by the owner at release.
- Every created or changed line fits 88 columns, with prose filled toward 88. Markdown
  table rows, URLs, badges, the usage log entry, and code spans that cannot break are
  exempt.

## Authorized test revisions

None. The test suite must pass unchanged.

## Tasks

1. Make the changes in deliverables 1 to 7.
2. Run every gate in the project environment, then `pre-commit run --all-files`.
3. Carry out the build job's steps locally: build both files in a temporary directory,
   check their metadata, install the wheel in a temporary environment, and run the test
   suite against the installed wheel.
4. Show that the version check works, by running it against a matching tag and against
   one that does not match.
5. Run the documentation build in a temporary environment made the way
   `.readthedocs.yaml` makes it, and report the packages it downloads.
6. Confirm that every link in the README is absolute, and that each link into the
   repository names a file that exists.
7. **`AI_USAGE.md`**: append one line for this work order, following the AGENTS.md
   AI-usage-log rules in full.

If any of this contradicts observed behavior or a locked test, STOP and report instead
of improvising.

## Acceptance criteria

- No path through `release.yml` reaches PyPI without both a published release and an
  approval.
- No secret or token appears in any file.
- The build job's steps succeed locally, and the test suite passes against the installed
  wheel.
- Every gate passes, and `git diff` shows no change under `src` or `tests`.

## Deliverables

A stopped, uncommitted working tree containing the changes above, the `AI_USAGE.md`
line, and the updated `docs/ROADMAP.md` status row. With it, a report giving: the gate
results; the local build, version-check, and documentation results; the design choices
made in the workflows and why; whatever only a live run can verify; the settings the
owner must create on GitHub, PyPI, TestPyPI, Read the Docs, and Codecov, with the exact
names the files expect; any conflicts encountered; and a proposed Conventional Commit
message of type `docs:` with the appropriate `Co-Authored-By` trailer.

## Out of scope

Making the repository public, creating accounts, tagging, publishing the release, and
obtaining the DOI (owner actions); the paper; any change under `src` or `tests`; and any
change to the declared Python or torch versions.

## On completion

Update this work order's row in `docs/ROADMAP.md` from `pending` to `done` (include it
in the proposed commit).
