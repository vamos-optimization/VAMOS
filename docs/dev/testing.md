# Testing and validation

Use the smallest test that proves a change while iterating, then run every higher tier required by `/AGENTS.md`. Tests are deterministic, offline, and explicit about optional dependencies. They write under `tmp_path`, never in the checkout: the build smoke builds from a copy of the tree, the Ruff gates run without a cache, and `tests/conftest.py` sends Numba's kernel cache to the system temporary directory unless `NUMBA_CACHE_DIR` is already set.

Repository-shape changes also run `python tools/check_repository_hygiene.py`.
The checker examines tracked content only; generated test output belongs in
`tmp_path` or an ignored artifact directory. See
[Repository hygiene](repository_hygiene.md).

## Documentation toolchain

Install documentation and development extras with `constraints/ci.txt`. The
reviewed set pairs PyMdown 14.0 with mkdocstrings 1.0.8, which is also the
minimum that the `docs` and `dev` extras declare. The Zensical compatibility
workflow uses the same constraints rather than overriding the API renderer.

## Test placement

- `tests/foundation/`: problems, evaluation, kernels, indicators, resources, and base contracts.
- `tests/engine/`: algorithms, operators, archives, hooks, and tuning.
- `tests/experiment/`: orchestration, CLI, studies, artifacts, and diagnostics.
- `tests/ux/`: analysis, visualization, and Studio behavior.
- `tests/integration/` and `tests/e2e/`: cross-layer and command workflows.
- `tests/architecture/`: dependency, import, formatting, packaging, API, and repository policy gates.
- `tests/docs/`: machine-executed learning and CLI documentation.

Use `tmp_path` for writes, seed stochastic code, and keep algorithm budgets tiny. Prefer exact invariants—shape, feasibility, evaluation count, deterministic replay, parity, error type—over fragile incidental samples. Mark optional/slow coverage with the existing markers and use `pytest.importorskip` when absence is valid.

## Canonical tiers

Targeted:

```bash
python -m pytest -q <nearest-test-files>
```

For agent/documentation changes:

```bash
python tools/check_agent_docs.py
python -m pytest -q tests/test_check_agent_docs.py tests/architecture/test_docs_and_workflows.py tests/docs
```

Full local validation:

```bash
python tools/health.py
python -m pytest -q
mkdocs build --strict
```

### Fast and slow tiers in CI

Pull requests and the merge queue run the fast tier, `pytest -m "not slow" -n auto`, on every core of the runner. The nightly `slow-tests.yml` workflow also runs the fast tier in one process (`-p no:xdist`), in file order, to catch a test that depends on what an earlier test left behind. A test that takes more than about 10 seconds goes into `SLOW_TESTS` in `tests/conftest.py`, or carries `@pytest.mark.slow`, and the nightly `slow-tests.yml` workflow runs those with `pytest -m slow`. A test that is the only check of a stable contract, such as the compatibility snapshots, the study CLI, or resume and retry, stays in the fast tier however long it takes. When a slow test checks something every change can break, keep a cheap version of it in the fast tier, as `test_discrete_combos_build_config` does for the exhaustive walks of the configuration spaces: it samples each large space and checks that the sample holds every pair of values of its base parameters. `python -m pytest -q` locally runs both tiers.

**Development after 1.6.0:** `tests/ux/test_notebooks.py` executes every notebook of `notebooks/`, in a temporary folder and from the first cell to the last, and fails on an error in any cell, including a figure that Matplotlib cannot draw. It skips them all unless `VAMOS_RUN_NOTEBOOK_TESTS=1` is set. Pull requests and the merge queue run those of its `QUICK` list: they are notebooks that the README recommends, and each takes a few seconds. The others carry `slow`, and the nightly `slow-tests.yml` workflow runs them; some tune algorithms for minutes and need the `tuning` extra. A notebook uses only packages that an extra installs. To run one after changing it:

```bash
VAMOS_RUN_NOTEBOOK_TESTS=1 python -m pytest -q tests/ux/test_notebooks.py -k 11_constrained
```

Pull requests test Linux, and the merge queue also tests Windows. Nothing runs again when a commit enters `main`: the queue has already tested that exact commit, and `main` changes only through the queue. macOS runs the fast tier once a week, on Sunday night, in `macos-tests.yml`: its runners are scarce, and a pull request that waited too long for one left the queue. A failure there does not block a merge, and GitHub notifies the person who last changed the schedule. Fix it before the next release, and start the workflow by hand after a change that depends on the operating system, such as file paths, processes, or the last digits of floating-point results.

The `build-wheel` job is the CI workflow's required check. Pull requests run only the Linux legs of the matrix, so the required checks cannot name legs one by one. `build-wheel` therefore runs whatever happened before it, and passes only when every other job of its run, each matrix leg by name, succeeded. A leg that failed, was skipped, or was cancelled before it got a runner keeps the merge queue from merging. The jobs API can report a finished job as running for a few seconds after `needs:` has seen it finish, so `build-wheel` asks again, for up to 3 minutes, while any job is not reported finished.

The Ubuntu Python 3.12 job is the only one that measures coverage. It measures branch coverage (`[tool.coverage.run] branch = true`). It runs the Numba kernel tests a second time with `NUMBA_DISABLE_JIT=1`, because compiled kernels are invisible to coverage. It then holds `foundation/problem`, `foundation/quality_indicators`, `engine/algorithm`, and `engine/operators` at the floors in `ci.yml`, and reports all four before failing. A floor only rises: raise it when coverage of its package rises, and add tests instead of lowering it. The floors hold on every runner. Where compiled `pow` differs from `np.power`, which depends on the CPU, the Numba engine keeps its reference paths and the tests of its compiled steady-state steps skip, so `engine/algorithm` measures about four points lower there (80 instead of 84 on the Ubuntu runners).

The `Performance Checks` workflow (`performance.yml`) runs a kernel benchmark smoke on every pull request and merge-queue run. It checks that the benchmarks run; their timings are informational, because shared runners are too noisy to gate on. The nightly run also compares VAMOS with pymoo on ZDT1, DTLZ2 and WFG1 for NSGA-II and MOEA/D with three fixed seeds, and fails when the median hypervolume of VAMOS for a case and an algorithm is more than 5% below pymoo's (`tools/benchmark_compare_pymoo.py --fail-below 5`); with fixed seeds the check is deterministic. `--check REPORT --fail-below PERCENT` applies the same test to a saved report without running anything. The reports are uploaded as the `kernel-benchmarks` artifact even when the check fails.

Release validation adds stable-facade and composite release typing before packaging:

```bash
python tools/typecheck.py --scope stable
python tools/typecheck.py --scope release
python tools/typecheck.py --scope full-zero  # informational; fails while the typing baseline has entries
python -m build
```

Then follow [Release Smoke Verification](../release_smoke.md) for the affected distribution path. `tools/health.py` is a local fast-fail suite; CI uses a separate platform/version matrix and coverage command. Their complete scopes differ. The agent-documentation check itself is intentionally identical in both. The strict and full typecheck commands are also identical between health and the dedicated CI typing job.

## Canonical typing

Install and verify the environment described in [Typing policy](typing.md), then run:

```bash
python tools/typecheck.py --scope strict
python tools/typecheck.py --scope full
```

Strict requires zero diagnostics over the protected path inventory. Stable requires zero diagnostics across every supported public facade. Full development typing passes only when the normalized diagnostic multiset exactly matches `typing/mypy-baseline.json` and changed production files contain no debt. A reduction makes the baseline stale and must be recorded in the same change. Release combines strict/stable zero, the exact full ratchet, and health. `full-zero` checks all production source without the baseline and remains the explicit debt-removal objective.

`tools/check_pre_release_remnants.py` owns the repository-wide semantic scan and shared discarded-token rules. `tools/check_agent_docs.py` imports those shared rules for instruction files and adds scope, adapter, link, declaration, duplicate-body, and agent-policy validation. Health and CI execute both checkers once; neither checker recursively invokes the other.

## Changed Python checks

Run Ruff, format, typing, compilation, and whitespace checks in proportion to the change:

```bash
python -m ruff check <changed-python-and-test-paths>
python -m ruff format --check <changed-python-and-test-paths>
python tools/typecheck.py --scope strict
python tools/typecheck.py --scope full
python -m compileall <changed-python-and-test-paths>
git diff --check
```

When a subprocess imports VAMOS, set `PYTHONPATH` to the intended worktree's `src` directory and verify `vamos.__file__` first. Do not use an editable install to claim a clean wheel smoke.

## Failure reporting

Record the exact command, exit code, and short result. Classify a failure as an implementation/instruction/checker/documentation defect, environment limitation, or pre-existing unrelated failure. Do not hide skipped gates or repair unrelated failures under the current task.

```agent-docs
path: tools/health.py
path: tests/test_check_agent_docs.py
path: tests/architecture/test_docs_and_workflows.py
path: tests/docs
path: docs/release_smoke.md
path: docs/dev/typing.md
path: pyproject.toml
path: tools/typecheck.py
path: typing/mypy-baseline.json
command: python tools/check_agent_docs.py
command: python -m pytest -q tests/test_check_agent_docs.py tests/architecture/test_docs_and_workflows.py tests/docs
command: python tools/health.py
command: python tools/typecheck.py --scope strict
command: python tools/typecheck.py --scope stable
command: python tools/typecheck.py --scope full
command: python tools/typecheck.py --scope release
command: python tools/typecheck.py --scope full-zero
command: python -m pytest -q
command: mkdocs build --strict
command: python -m build
```
