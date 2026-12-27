"""CI installs what users and the release get: declared pins, declared minimums, and the release build."""

from __future__ import annotations

import re
import tomllib
from collections import Counter
from pathlib import Path

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[2]


def _name(requirement: str) -> str:
    return re.sub(r"[-_.]+", "-", re.split(r"[\s<>=!~;\[]", requirement.strip(), maxsplit=1)[0]).lower()


def _pins(path: Path) -> dict[str, list[str]]:
    pins: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            name, _, rest = line.partition("==")
            pins.setdefault(_name(name), []).append(rest.split(";", 1)[0].strip())
    return pins


def _project() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _ci_jobs(workflow: str = "ci.yml") -> dict:
    return yaml.load((ROOT / ".github" / "workflows" / workflow).read_text(encoding="utf-8"), Loader=yaml.BaseLoader)["jobs"]


def _tested_pythons() -> list[str]:
    matrix = _ci_jobs()["tests-full"]["strategy"]["matrix"]
    return sorted({*matrix["python-version"], *(entry["python-version"] for entry in matrix["include"])}, key=Version)


def _ci_requirements() -> list[Requirement]:
    lines = (line.split("#", 1)[0].strip() for line in (ROOT / "constraints" / "ci.txt").read_text(encoding="utf-8").splitlines())
    return [Requirement(line) for line in lines if line]


_PIP_VALUE_OPTIONS = {"-c", "-r", "-e", "--constraint", "--requirement", "--editable"}

# Distributions that constraints/ci.txt pins without a declaration, by the declared distribution that installs them.
_PINNED_DEPENDENCIES = {
    # mkdocs.yml configures the Markdown extensions of PyMdown.
    "pymdown-extensions": "mkdocs-material",
    # tools/typecheck.py requires the version that the typing baseline records.
    "typing-extensions": "mypy",
}


def _workflows() -> list[tuple[str, str]]:
    return [(path.name, path.read_text(encoding="utf-8")) for path in sorted((ROOT / ".github" / "workflows").glob("*.yml"))]


def _pip_installs() -> list[tuple[str, list[str]]]:
    """The arguments of each ``pip install`` command of the workflows, with the workflow's name."""
    installs = []
    for name, text in _workflows():
        for command in text.replace("\\\n", " ").splitlines():
            if "pip install" in command:
                installs.append((name, command.split("pip install", 1)[1].split()))
    return installs


def _installed_by_name(arguments: list[str]) -> list[str]:
    """The distributions that ``pip install`` arguments name directly, not through an extra or a file."""
    names = []
    skip = False
    for argument in arguments:
        if skip or argument in _PIP_VALUE_OPTIONS:
            skip = not skip
            continue
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9._-]*", argument):
            names.append(_name(argument))
    return names


def _installed_extras() -> list[tuple[str, str]]:
    """The extras that the workflows install: ``.[a,b]`` in a command, or the lists of the ``EXTRAS`` variable it expands."""
    found = []
    for name, text in _workflows():
        groups = [
            group
            for workflow, arguments in _pip_installs()
            if workflow == name
            for group in re.findall(r"\.\[([A-Za-z0-9_,-]+)\]", " ".join(arguments))
        ]
        for line in text.splitlines():
            key, _, value = line.strip().partition(":")
            if key == "EXTRAS":
                # The literal lists inside the ${{ }} expressions ('a,b' && 'c' || ',d'), and the text outside them.
                groups += re.findall(r"(?:&&|\|\|)\s*'([^']*)'", value) + [re.sub(r"\$\{\{.*?\}\}", ",", value)]
        found += [(name, extra.strip()) for group in groups for extra in group.split(",") if extra.strip()]
    return found


def test_ci_constraints_pin_only_declared_distributions() -> None:
    data = _project()
    requirements = [
        *data["project"]["dependencies"],
        *(requirement for group in data["project"]["optional-dependencies"].values() for requirement in group),
        *data["build-system"]["requires"],
    ]
    declared = {_name(requirement) for requirement in requirements}
    # A requirement such as dask[distributed] also installs the distribution its extra names.
    declared |= {_name(extra) for requirement in requirements for extra in re.findall(r"\[([^\]]+)\]", requirement)}
    # A maintainer tool's dependency that a workflow installs by name, such as pymoo for tools/benchmark_compare_pymoo.py.
    declared |= {name for _workflow, arguments in _pip_installs() for name in _installed_by_name(arguments)}
    # A pinned dependency of a declared distribution, which pip installs with it.
    declared |= {name for name, installer in _PINNED_DEPENDENCIES.items() if installer in declared}

    undeclared = sorted(set(_pins(ROOT / "constraints" / "ci.txt")) - declared)
    assert undeclared == [], f"constraints/ci.txt pins distributions that nothing installs: {undeclared}"


def test_workflows_install_declared_extras_and_pinned_tools() -> None:
    # pip only warns about an extra that the package does not declare, and installs nothing for it.
    extras = set(_project()["project"]["optional-dependencies"])
    undeclared = sorted({f"{workflow}: {extra}" for workflow, extra in _installed_extras() if extra not in extras})
    assert undeclared == [], f"workflows install extras that pyproject.toml does not declare: {undeclared}"

    pins = set(_pins(ROOT / "constraints" / "ci.txt"))
    unpinned = [
        f"{workflow}: {name}"
        for workflow, arguments in _pip_installs()
        if "constraints/ci.txt" in arguments
        for name in _installed_by_name(arguments)
        if name not in pins
    ]
    assert unpinned == [], f"workflows install by name, with constraints/ci.txt, distributions that it does not pin: {unpinned}"


def test_minimum_profile_uses_declared_minimums() -> None:
    import subprocess
    import sys

    declared = {}
    for requirement in _project()["project"]["dependencies"]:
        match = re.fullmatch(r"([A-Za-z0-9._-]+)>=([0-9.]+)", requirement.strip())
        assert match is not None, f"core dependency without a plain minimum: {requirement}"
        declared[_name(match[1])] = match[2]
    printed = subprocess.run(
        [sys.executable, "tools/minimum_constraints.py"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    assert {_name(pin.split("==")[0]): pin.split("==")[1] for pin in printed} == declared

    job = _ci_jobs()["tests-minimum"]
    # The oldest supported Python. VAMOS 1.3.0 requires Python 3.11, as announced with 1.2.0.
    assert job["strategy"]["matrix"]["python-version"] == ["3.11"]
    assert _project()["project"]["requires-python"] == ">=3.11"
    scripts = "\n".join(step.get("run", "") for step in job["steps"])
    assert "python tools/minimum_constraints.py" in scripts
    assert "constraints/ci.txt ." not in scripts
    # pytest and VAMOS resolve together: a separate pytest install could keep a dependency that needs a newer core pin.
    installs = [line for line in scripts.splitlines() if "pip install" in line and "minimum.txt" in line]
    assert installs and all(" . pytest" in line for line in installs)
    assert "tests-minimum" in _ci_jobs()["build-wheel"]["needs"]


def test_build_wheel_job_builds_like_the_release() -> None:
    steps = _ci_jobs()["build-wheel"]["steps"]
    scripts = "\n".join(step.get("run", "") for step in steps)

    assert "-r release/requirements-build.txt" in scripts
    assert "python -m build --no-isolation" in scripts
    assert "constraints/ci.txt" not in scripts


def test_tests_full_runs_every_python_on_linux_and_the_newest_on_windows() -> None:
    matrix = _ci_jobs()["tests-full"]["strategy"]["matrix"]
    versions = matrix["python-version"]
    excluded = {(entry["os"], entry["python-version"]) for entry in matrix["exclude"]}

    # Only the merge queue adds Windows; pull requests run Linux.
    assert matrix["os"].startswith("${{ fromJSON(github.event_name == 'merge_group' && '[\"ubuntu-latest\", \"windows-latest\"]'")
    assert matrix["os"].endswith("|| '[\"ubuntu-latest\"]') }}")
    assert [version for version in versions if ("ubuntu-latest", version) in excluded] == []
    # Windows skips only the versions older than the primary Python 3.12.
    tested = [version for version in versions if ("windows-latest", version) not in excluded]
    assert tested == [version for version in versions if Version(version) >= Version("3.12")]
    # A single job installs the tuning extra.
    assert matrix["include"] == [{"os": "ubuntu-latest", "python-version": "3.12", "tuning": "true"}]


def test_macos_runs_the_fast_tier_every_week() -> None:
    # The merge queue does not test macOS, so this workflow is what supports the claim that VAMOS runs there.
    workflow = yaml.load((ROOT / ".github" / "workflows" / "macos-tests.yml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    assert workflow["on"]["schedule"] == [{"cron": "30 21 * * 0"}]
    assert "workflow_dispatch" in workflow["on"]

    job = _ci_jobs("macos-tests.yml")["tests-macos"]
    assert job["runs-on"] == "macos-latest"
    tested = _ci_jobs()["tests-full"]["strategy"]["matrix"]["python-version"]
    assert job["strategy"]["matrix"]["python-version"] == [version for version in tested if Version(version) >= Version("3.12")]
    scripts = "\n".join(step.get("run", "") for step in job["steps"])
    assert 'pytest -m "not slow" -n auto' in scripts
    assert "-c constraints/ci.txt" in scripts


@pytest.mark.parametrize("name", ["ci.yml", "performance.yml"])
def test_a_commit_that_enters_main_is_not_tested_again(name: str) -> None:
    # The queue tests the exact commit that becomes main. A push trigger repeated both workflows on it, and those
    # runs took the runners that the queue was waiting for.
    workflow = yaml.load((ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8"), Loader=yaml.BaseLoader)

    assert {"pull_request", "merge_group"} <= set(workflow["on"])
    assert "push" not in workflow["on"]


def test_ci_constraints_pin_each_distribution_at_most_once_for_every_tested_python() -> None:
    requirements = _ci_requirements()
    core = {_name(requirement) for requirement in _project()["project"]["dependencies"]}

    for python in _tested_pythons():
        environment = {"python_version": python, "python_full_version": f"{python}.0"}
        applied = Counter(_name(item.name) for item in requirements if item.marker is None or item.marker.evaluate(environment))
        # Two pins for one Python make pip fail; the core dependencies need one on every tested Python.
        assert sorted(name for name, count in applied.items() if count > 1) == [], python
        assert sorted(name for name in core if applied[name] != 1) == [], python


def test_python_markers_select_a_tested_python() -> None:
    # A requirement or a pin whose marker excludes every tested Python serves only a Python that VAMOS no longer supports.
    data = _project()
    requirements = [
        *(Requirement(requirement) for requirement in data["project"]["dependencies"]),
        *(Requirement(requirement) for group in data["project"]["optional-dependencies"].values() for requirement in group),
        *_ci_requirements(),
    ]
    environments = [{"python_version": python, "python_full_version": f"{python}.0"} for python in _tested_pythons()]

    unused = [
        str(requirement)
        for requirement in requirements
        if requirement.marker is not None and not any(requirement.marker.evaluate(environment) for environment in environments)
    ]
    assert unused == [], f"requirements and pins for no tested Python: {unused}"


def test_tests_full_runs_in_parallel_and_measures_coverage_in_one_job() -> None:
    steps = {step.get("name"): step for step in _ci_jobs()["tests-full"]["steps"]}
    run = steps["Run tests"]["run"]

    assert 'pytest -m "not slow" -n auto' in run
    # Coverage only where the floors are checked: the same condition as the "Coverage floors" step.
    assert "(matrix.os == 'ubuntu-latest' && matrix.python-version == '3.12') && '--cov=src/vamos" in run
    assert steps["Coverage floors"]["if"] == "matrix.os == 'ubuntu-latest' && matrix.python-version == '3.12'"
    dev = _project()["project"]["optional-dependencies"]["dev"]
    assert any(requirement.startswith("pytest-xdist") for requirement in dev)
