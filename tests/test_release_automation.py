from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import release_policy  # noqa: E402
from release_artifacts import create_runtime_environment, inspect_distributions, write_release_manifests, write_runtime_lock  # noqa: E402
from release_policy import document_evidence, license_evidence, scan_files, version_evidence  # noqa: E402

_PYTHON_CLASSIFIER = re.compile(r"Programming Language :: Python :: (3\.\d+)")


def _project() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def _workflow_jobs(name: str) -> dict:
    return yaml.load((ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8"), Loader=yaml.BaseLoader)["jobs"]


def _declared_python_versions() -> list[str]:
    versions = [match[1] for classifier in _project()["classifiers"] if (match := _PYTHON_CLASSIFIER.fullmatch(classifier))]
    return sorted(versions, key=Version)


def _tested_python_versions() -> list[str]:
    matrix = _workflow_jobs("ci.yml")["tests-full"]["strategy"]["matrix"]
    versions = {*matrix["python-version"], *(entry["python-version"] for entry in matrix.get("include", []))}
    return sorted(versions, key=Version)


def test_release_checker_has_human_and_single_json_inventory() -> None:
    completed = subprocess.run(
        [sys.executable, "tools/release_check.py", "--version", "1.0.0", "--list-checks", "--json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    payload = json.loads(completed.stdout)
    assert completed.returncode == 0
    assert payload["document_type"] == "vamos.release-check-inventory"
    assert {
        "repository-identity",
        "stable-api-cli-schema-fixtures",
        "release-typing-policy",
        "complete-tests",
        "runtime-dependency-audit",
        "cyclonedx-sbom",
        "checksums-and-provenance",
    } <= set(payload["checks"])

    checker = (ROOT / "tools" / "release_check.py").read_text(encoding="utf-8")
    assert "os.path.abspath(args.typing_python)" in checker
    assert "Path(args.typing_python).resolve()" not in checker
    assert 'environment["PATH"] = os.pathsep.join(' in checker
    assert "str(self.runtime_python.parent)" in checker
    assert "dir=self.output.parent" in checker


def test_repository_identity_uses_branch_ref_for_detached_actions_checkout(
    monkeypatch,
    tmp_path: Path,
) -> None:
    commit = "a" * 40

    def fake_git(_root: Path, *arguments: str, check: bool = True) -> str:
        del check
        responses = {
            ("status", "--porcelain", "--untracked-files=all"): "",
            ("rev-parse", "HEAD"): commit,
            ("branch", "--show-current"): "",
            ("rev-parse", f"{commit}^{{commit}}"): commit,
        }
        return responses[arguments]

    monkeypatch.setattr(release_policy, "git", fake_git)
    monkeypatch.delenv("GITHUB_HEAD_REF", raising=False)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_REF_TYPE", "branch")
    monkeypatch.setenv("GITHUB_REF_NAME", "main")

    identity = release_policy.repository_identity(tmp_path, "1.0.0", "main", commit)

    assert identity == {"branch": "main", "commit": commit, "clean": True}


def test_repository_identity_does_not_treat_tag_ref_as_branch(monkeypatch, tmp_path: Path) -> None:
    commit = "a" * 40

    def fake_git(_root: Path, *arguments: str, check: bool = True) -> str:
        del check
        responses = {
            ("status", "--porcelain", "--untracked-files=all"): "",
            ("rev-parse", "HEAD"): commit,
            ("branch", "--show-current"): "",
        }
        return responses[arguments]

    monkeypatch.setattr(release_policy, "git", fake_git)
    monkeypatch.delenv("GITHUB_HEAD_REF", raising=False)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_REF_TYPE", "tag")
    monkeypatch.setenv("GITHUB_REF_NAME", "v1.0.0")

    try:
        release_policy.repository_identity(tmp_path, "1.0.0", "main", commit)
    except AssertionError as exc:
        assert "Expected branch 'main', got ''." in str(exc)
    else:
        raise AssertionError("A detached tag checkout was accepted as a branch.")


def test_pre_tag_state_requires_no_public_version_tag(monkeypatch, tmp_path: Path) -> None:
    commit = "a" * 40

    def fake_git(_root: Path, *arguments: str, check: bool = True) -> str:
        del check
        responses = {
            ("rev-parse", "HEAD"): commit,
            ("show-ref", "--tags", "-d"): "",
        }
        return responses[arguments]

    monkeypatch.setattr(release_policy, "git", fake_git)
    monkeypatch.setattr(release_policy, "_remote_tags", lambda _root: "")

    evidence = release_policy.tag_evidence(tmp_path, "1.0.0", "pre-tag")

    assert evidence == {"state": "pre-tag", "head": commit, "local": {}, "remote": {}}


def test_pre_tag_state_rejects_existing_remote_public_version_tag(monkeypatch, tmp_path: Path) -> None:
    commit = "a" * 40
    tag = "b" * 40

    def fake_git(_root: Path, *arguments: str, check: bool = True) -> str:
        del check
        responses = {
            ("rev-parse", "HEAD"): commit,
            ("show-ref", "--tags", "-d"): "",
        }
        return responses[arguments]

    monkeypatch.setattr(release_policy, "git", fake_git)
    monkeypatch.setattr(release_policy, "_remote_tags", lambda _root: f"{tag} refs/tags/v1.0.0")

    try:
        release_policy.tag_evidence(tmp_path, "1.0.0", "pre-tag")
    except AssertionError as exc:
        assert "Expected no public remote version tags" in str(exc)
    else:
        raise AssertionError("An existing remote public version tag was accepted before the release tag gate.")


def test_pre_tag_state_allows_archived_local_tag_away_from_candidate(monkeypatch, tmp_path: Path) -> None:
    commit = "a" * 40
    tag = "b" * 40
    old_commit = "c" * 40

    def fake_git(_root: Path, *arguments: str, check: bool = True) -> str:
        del check
        responses = {
            ("rev-parse", "HEAD"): commit,
            ("show-ref", "--tags", "-d"): (f"{tag} refs/tags/v1.0.0\n{old_commit} refs/tags/v1.0.0^{{}}"),
        }
        return responses[arguments]

    monkeypatch.setattr(release_policy, "git", fake_git)
    monkeypatch.setattr(release_policy, "_remote_tags", lambda _root: "")

    evidence = release_policy.tag_evidence(tmp_path, "1.0.0", "pre-tag")

    assert evidence["local"]["v1.0.0"] == tag


def test_pre_tag_state_rejects_local_tag_at_candidate(monkeypatch, tmp_path: Path) -> None:
    commit = "a" * 40
    tag = "b" * 40

    def fake_git(_root: Path, *arguments: str, check: bool = True) -> str:
        del check
        responses = {
            ("rev-parse", "HEAD"): commit,
            ("show-ref", "--tags", "-d"): f"{tag} refs/tags/v1.0.0\n{commit} refs/tags/v1.0.0^{{}}",
        }
        return responses[arguments]

    monkeypatch.setattr(release_policy, "git", fake_git)
    monkeypatch.setattr(release_policy, "_remote_tags", lambda _root: "")

    try:
        release_policy.tag_evidence(tmp_path, "1.0.0", "pre-tag")
    except AssertionError as exc:
        assert "already resolves to release commit" in str(exc)
    else:
        raise AssertionError("A local candidate tag was accepted before the release tag gate.")


@pytest.mark.parametrize(
    "mutation, message",
    [
        (None, None),
        ("candidate-local", "already exists"),
        ("candidate-remote", "already exists"),
        ("no-previous", "existing public release"),
        ("newer-remote", "must be newer"),
        ("lightweight", "annotated"),
        ("moved-local", "differ"),
        ("not-ancestor", "not an ancestor"),
    ],
)
def test_update_release_preserves_published_tags(monkeypatch, tmp_path: Path, mutation, message) -> None:
    head, tag, previous = "a" * 40, "b" * 40, "c" * 40
    local = {"v1.0.0": tag, "v1.0.0^{}": previous}
    remote = dict(local)
    if mutation == "candidate-local":
        local["v1.0.1"] = tag
    elif mutation == "candidate-remote":
        remote["v1.0.1"] = tag
    elif mutation == "no-previous":
        remote.clear()
    elif mutation == "newer-remote":
        remote["v1.0.2"] = tag
    elif mutation == "lightweight":
        remote.pop("v1.0.0^{}")
    elif mutation == "moved-local":
        local["v1.0.0"] = "d" * 40

    def refs(values):
        return "\n".join(f"{value} refs/tags/{name}" for name, value in values.items())

    def fake_git(_root, *arguments, check=True):
        del check
        if arguments == ("rev-parse", "HEAD"):
            return head
        if arguments == ("show-ref", "--tags", "-d"):
            return refs(local)
        if arguments == ("merge-base", previous, head):
            return "d" * 40 if mutation == "not-ancestor" else previous
        raise AssertionError(arguments)

    monkeypatch.setattr(release_policy, "git", fake_git)
    monkeypatch.setattr(release_policy, "_remote_tags", lambda _root: refs(remote))
    if message:
        with pytest.raises(AssertionError, match=message):
            release_policy.tag_evidence(tmp_path, "1.0.1", "pre-release")
    else:
        result = release_policy.tag_evidence(tmp_path, "1.0.1", "pre-release")
        assert result["state"] == "pre-release"
        assert result["local"]["v1.0.0"] == tag


def test_release_smoke_uses_only_stable_vamos_facade() -> None:
    source = (ROOT / "tools" / "release_smoke.py").read_text(encoding="utf-8")

    assert re.search(r"(?m)^\s*(?:from|import) vamos\.", source) is None
    assert "vamos.optimize(" in source
    assert "vamos.save_result(" in source
    assert "vamos.reproduce(" in source
    assert "vamos.create_study(" in source
    assert ".resume()" in source
    assert ".retry(failed_only=True)" in source
    assert "_network_denied()" in source
    assert 'removed_runtime_name = "Study" + "Runner"' in source
    assert '"vamos.run-manifest"' in source
    assert '"vamos.study-manifest"' in source
    assert "failure_exit_codes" in source
    assert 'shutil.which("vamos")' in source
    assert "Path(sys.executable).with_name" not in source


def test_release_workflows_are_parseable_pinned_and_cover_claimed_matrix() -> None:
    workflows = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
    for path in workflows:
        assert yaml.safe_load(path.read_text(encoding="utf-8")) is not None
        for action in re.findall(r"(?m)^\s*uses:\s*([^\s#]+)", path.read_text(encoding="utf-8")):
            assert re.fullmatch(r"[^@]+@[0-9a-f]{40}", action), f"Unpinned action in {path}: {action}"

    release = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "ubuntu-latest" in release and 'python: "3.11"' in release
    assert "windows-latest" in release and "macos-latest" in release
    assert "primary-maximum-compute" in release
    assert "python -m build --no-isolation --outdir candidate-dist" in release
    assert "path: ${{ runner.temp }}/candidate-dist" in release
    assert 'python -m venv "$RUNNER_TEMP/typing-venv"' in release
    assert '--typing-python "$RUNNER_TEMP/typing-venv/bin/python"' in release
    assert '-e ".[dev,docs,compute,analysis,examples,studio]"' in release
    assert '"tests/architecture/test_ruff_format_gate.py"' in (ROOT / "tools" / "release_check.py").read_text(encoding="utf-8")
    assert "release_smoke.py" in release
    assert "test_security_models.py" in release
    assert "vamos-${{ env.VAMOS_RELEASE_VERSION }}-frozen" in release
    assert "release/final-1.6.0" in release
    assert "--tag-state pre-release" in release


def test_classifiers_match_tested_python_versions() -> None:
    # The stability policy supports the Python versions that CI tests and the package metadata declares; the two lists agree.
    tested = _tested_python_versions()
    declared = _declared_python_versions()

    assert [version for version in tested if version not in declared] == [], "tested in CI without a classifier"
    assert [version for version in declared if version not in tested] == [], "declared without a CI test job"
    assert _project()["requires-python"] == f">={tested[0]}"
    # Python 3.13 and 3.14 are tested and declared since 1.2.0.
    assert {"3.13", "3.14"} <= set(declared)
    # VAMOS 1.3.0 requires Python 3.11, as announced with 1.2.0 (docs/project/stability-and-versioning.md).
    assert declared[0] == "3.11"


def test_installation_guide_lists_the_tested_python_versions() -> None:
    guide = (ROOT / "docs" / "guide" / "installation.md").read_text(encoding="utf-8")
    matrix = _workflow_jobs("ci.yml")["tests-full"]["strategy"]["matrix"]
    excluded = {(entry["os"], entry["python-version"]) for entry in matrix["exclude"]}
    tested = {
        row: [version for version in matrix["python-version"] if (system, version) not in excluded]
        for system, row in (("ubuntu-latest", "Linux"), ("windows-latest", "Windows"))
    }
    # The merge queue does not test macOS; its own workflow does, once a week.
    tested["macOS"] = _workflow_jobs("macos-tests.yml")["tests-macos"]["strategy"]["matrix"]["python-version"]

    for row, versions in tested.items():
        listed = re.search(rf"^\| {row} \| ([^|]+) \|", guide, flags=re.M)
        assert listed is not None and listed[1].strip() == ", ".join(versions), row


def test_release_wheel_matrix_covers_the_declared_python_range() -> None:
    # docs/release_smoke.md: the installed-wheel matrix covers the minimum, primary and declared maximum Python.
    matrix = _workflow_jobs("release.yml")["installed-wheel-matrix"]["strategy"]["matrix"]["include"]
    pythons = {entry["python"] for entry in matrix}
    declared = _declared_python_versions()

    assert {declared[0], "3.12", declared[-1]} <= pythons
    assert pythons <= set(declared)


def test_license_policy_accepts_the_declared_status() -> None:
    # The 1.x series makes compatibility commitments (docs/project/stability-and-versioning.md), which a Beta status contradicts.
    statuses = [classifier for classifier in _project()["classifiers"] if classifier.startswith("Development Status ::")]

    assert statuses == ["Development Status :: 5 - Production/Stable"]
    assert license_evidence(ROOT)["production_stable_classifier"] is True


def test_publication_uses_trusted_publishing_and_never_rebuilds() -> None:
    workflow = (ROOT / ".github" / "workflows" / "upload_pypi.yml").read_text(encoding="utf-8")

    assert "python -m build" not in workflow
    assert workflow.count("id-token: write") == 2
    assert "PYPI_API_TOKEN" not in workflow
    assert "test.pypi.org/legacy/" in workflow
    assert workflow.index("publish-testpypi:") < workflow.index("publish-pypi:")
    assert "testpypi_exists" in workflow
    assert "pypi-smoke:" in workflow
    assert "production-smoke.json" in workflow
    assert "https://pypi.org/simple/" in workflow
    assert "sha256sum --check SHA256SUMS" in workflow
    assert "gh release create" in workflow


def test_compute_extra_excludes_the_reviewed_distributed_advisory() -> None:
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    constraints = (ROOT / "constraints" / "ci.txt").read_text(encoding="utf-8")

    assert pyproject.count('"dask[distributed]>=2026.1.0"') == 2
    # The CI pins stay above the advisory, whatever release Dependabot moves them to; dask and
    # distributed are released together and must keep the same version.
    pins = _exact_pins(constraints)
    assert pins["dask"] >= Version("2026.1.0")
    assert pins["distributed"] == pins["dask"]
    assert 'requires = ["setuptools>=83", "wheel>=0.46.2"]' in pyproject
    # The build-system requirements and the dev extra; all holds only the user extras.
    assert pyproject.count('"setuptools>=83"') == 2
    assert pyproject.count('"wheel>=0.46.2"') == 2


def _exact_pins(text: str) -> dict[str, Version]:
    return {
        match["name"].lower(): Version(match["version"])
        for match in re.finditer(r"^(?P<name>[A-Za-z0-9._-]+)==(?P<version>\S+)", text, re.M)
    }


def test_build_pins_agree_between_ci_and_release() -> None:
    # Dependabot bumps both files together; any reviewed version above the declared minimum is accepted.
    constraints = _exact_pins((ROOT / "constraints" / "ci.txt").read_text(encoding="utf-8"))
    build_requirements = _exact_pins((ROOT / "release" / "requirements-build.txt").read_text(encoding="utf-8"))

    for name, minimum in (("setuptools", Version("83")), ("wheel", Version("0.46.2"))):
        assert constraints[name] == build_requirements[name]
        assert constraints[name] >= minimum


def test_ci_constraints_pin_one_documentation_and_notebook_toolchain() -> None:
    # Python 3.10 needed older IPython, mkdocstrings and PyMdown; every supported Python takes the same pin.
    constraints = (ROOT / "constraints" / "ci.txt").read_text(encoding="utf-8")
    requirements = [Requirement(line) for line in constraints.splitlines() if line and not line.startswith("#")]

    for package in ("ipython", "mkdocstrings", "pymdown-extensions"):
        pins = [requirement for requirement in requirements if requirement.name == package]
        assert len(pins) == 1 and pins[0].marker is None, package


def test_notebook_execution_dependencies_include_a_pinned_kernel() -> None:
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    constraints = (ROOT / "constraints" / "ci.txt").read_text(encoding="utf-8")

    assert pyproject.count('"ipykernel>=7.3"') == 2
    # Dependabot bumps the pin; any reviewed version at or above the declared minimum is accepted.
    assert _exact_pins(constraints)["ipykernel"] >= Version("7.3")


@pytest.mark.parametrize(
    ("package", "minimum"),
    [("pytest", "9.1.1"), ("nbconvert", "7.17.1"), ("panel", "1.9.6"), ("bokeh", "3.9.2"), ("pymdown-extensions", "12.1")],
)
def test_ci_constraints_use_reviewed_security_fixed_tooling(package: str, minimum: str) -> None:
    constraints = (ROOT / "constraints" / "ci.txt").read_text(encoding="utf-8")
    requirements = [Requirement(line) for line in constraints.splitlines() if line and not line.startswith("#")]
    pins = [requirement for requirement in requirements if requirement.name == package]

    assert pins, f"Missing reviewed constraint for {package}"
    for requirement in pins:
        specifiers = list(requirement.specifier)
        assert len(specifiers) == 1 and specifiers[0].operator == "=="
        assert Version(specifiers[0].version) >= Version(minimum)


@pytest.mark.parametrize("extra", ["studio", "all"])
def test_studio_does_not_accept_panel_versions_with_published_faults(extra: str) -> None:
    """Panel fixed them in 1.9.6, 1.10.2 and 1.11.2, and an upgrade of VAMOS keeps any Panel that it accepts."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    (panel,) = [item for item in map(Requirement, project["optional-dependencies"][extra]) if item.name == "panel"]
    faulty, fixed = ["1.9.4", "1.9.5", "1.10.0", "1.10.1", "1.11.0", "1.11.1"], ["1.9.6", "1.10.2", "1.11.2", "1.12.0"]

    assert list(panel.specifier.filter(faulty + fixed)) == fixed


def test_version_documents_and_license_policy(tmp_path: Path) -> None:
    (tmp_path / "src" / "vamos" / "foundation").mkdir(parents=True)
    (tmp_path / "docs" / "project").mkdir(parents=True)
    (tmp_path / "src" / "vamos" / "foundation" / "version.py").write_text('__version__ = "1.0.0"\n', encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(
        """
[project]
name = "vamos-optimization"
dynamic = ["version"]
license = "MIT"
license-files = ["LICENSE"]
classifiers = ["Development Status :: 5 - Production/Stable"]
[tool.setuptools.dynamic]
version = {attr = "vamos.foundation.version.__version__"}
""".strip(),
        encoding="utf-8",
    )
    (tmp_path / "CITATION.cff").write_text("version: 1.0.0\n", encoding="utf-8")
    (tmp_path / "CHANGELOG.md").write_text("## [Unreleased]\n\n## [1.0.0]\n", encoding="utf-8")
    (tmp_path / "LICENSE").write_text("MIT\n", encoding="utf-8")
    (tmp_path / "docs" / "roadmap.md").write_text(
        "status motivation completion criterion dependency; not a compatibility promise\n", encoding="utf-8"
    )
    (tmp_path / "docs" / "project" / "known-limitations.md").write_text(
        "single-owner distributed exact replay bitwise trusted local typing\n", encoding="utf-8"
    )
    (tmp_path / "docs" / "project" / "release-notes-1.0.0.md").write_text("VAMOS 1.0.0\n", encoding="utf-8")

    assert version_evidence(tmp_path, "1.0.0")["runtime"] == "1.0.0"
    assert license_evidence(tmp_path)["spdx"] is True
    assert len(document_evidence(tmp_path, "1.0.0")["documents"]) == 6


@pytest.mark.parametrize(
    "classifiers",
    [[], ["Development Status :: 4 - Beta"], ["Development Status :: 4 - Beta", "Development Status :: 5 - Production/Stable"]],
    ids=["none", "beta", "two-statuses"],
)
def test_license_policy_requires_the_production_stable_status_alone(tmp_path: Path, classifiers: list[str]) -> None:
    (tmp_path / "LICENSE").write_text("MIT\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(
        f'[project]\nlicense = "MIT"\nlicense-files = ["LICENSE"]\nclassifiers = {json.dumps(classifiers)}\n', encoding="utf-8"
    )

    with pytest.raises(AssertionError, match="production_stable_classifier"):
        license_evidence(tmp_path)


def test_path_and_secret_scan_detects_material_without_disclosing_it(tmp_path: Path) -> None:
    clean = tmp_path / "clean.txt"
    clean.write_text("ordinary release evidence with task-level-failure outcomes\n", encoding="utf-8")
    assert scan_files([clean], root=tmp_path)["credential_hits"] == 0

    personal = tmp_path / "personal.txt"
    personal.write_text("C:/" + "Users/example/private/project\n", encoding="utf-8")
    try:
        scan_files([personal], root=tmp_path)
    except AssertionError as exc:
        assert "personal.txt" in str(exc)
        assert "example" not in str(exc)
    else:
        raise AssertionError("Personal path was not detected.")

    credential = tmp_path / "credential.txt"
    credential.write_text("sk-" + "a" * 32, encoding="utf-8")
    try:
        scan_files([credential], root=tmp_path)
    except AssertionError as exc:
        assert "openai-key" in str(exc)
        assert "a" * 32 not in str(exc)
    else:
        raise AssertionError("Credential material was not detected.")


def test_distribution_inspection_checks_metadata_content_and_manifests(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    wheel = dist / "vamos_optimization-1.0.0-py3-none-any.whl"
    metadata = (
        b"Metadata-Version: 2.4\nName: vamos-optimization\nVersion: 1.0.0\n"
        b"License-Expression: MIT\nLicense-File: LICENSE\nRequires-Python: >=3.10\n\n"
    )
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("vamos/py.typed", b"")
        archive.writestr("vamos_optimization-1.0.0.dist-info/METADATA", metadata)
        archive.writestr(
            "vamos_optimization-1.0.0.dist-info/entry_points.txt", "[console_scripts]\nvamos = vamos.experiment.cli.main:main\n"
        )
        archive.writestr("vamos_optimization-1.0.0.dist-info/licenses/LICENSE", "MIT\n")
    sdist = dist / "vamos_optimization-1.0.0.tar.gz"
    with tarfile.open(sdist, "w:gz") as archive:
        for name, payload in {
            "vamos_optimization-1.0.0/PKG-INFO": metadata,
            "vamos_optimization-1.0.0/LICENSE": b"MIT\n",
            "vamos_optimization-1.0.0/README.md": b"# VAMOS\n",
            "vamos_optimization-1.0.0/pyproject.toml": b"[project]\n",
            "vamos_optimization-1.0.0/src/vamos/py.typed": b"",
        }.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))

    evidence = inspect_distributions(dist, "1.0.0")
    sbom = tmp_path / "SBOM.cdx.json"
    sbom.write_text('{"bomFormat":"CycloneDX"}\n', encoding="utf-8")
    manifests = write_release_manifests(tmp_path, dist, sbom, "1.0.0", "a" * 40)

    assert evidence["metadata"]["license_expression"] == "MIT"
    assert (tmp_path / manifests["checksums"]).read_text(encoding="utf-8").count("  ") == 3
    assert json.loads((tmp_path / manifests["manifest"]).read_text(encoding="utf-8"))["source_commit"] == "a" * 40
    for name in ("manifest", "provenance"):
        payload = json.loads((tmp_path / manifests[name]).read_text(encoding="utf-8"))
        assert payload["repository"] == "vamos-optimization/VAMOS"
        assert payload["source_commit"] == "a" * 40


def test_clean_wheel_install_and_lock_ignore_checkout_metadata(monkeypatch, tmp_path: Path) -> None:
    shadow = tmp_path / "checkout"
    metadata_dir = shadow / "vamos_optimization-1.0.0.dist-info"
    metadata_dir.mkdir(parents=True)
    metadata = "Metadata-Version: 2.1\nName: vamos-optimization\nVersion: 1.0.0\n"
    (metadata_dir / "METADATA").write_text(metadata, encoding="utf-8")
    unrelated = shadow / "checkout_only-1.0.0.dist-info"
    unrelated.mkdir()
    (unrelated / "METADATA").write_text("Metadata-Version: 2.1\nName: checkout-only\nVersion: 1.0.0\n", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(shadow))
    monkeypatch.setenv("PIP_NO_INDEX", "1")
    wheel = tmp_path / "vamos_optimization-1.0.0-py3-none-any.whl"
    dist_info = "vamos_optimization-1.0.0.dist-info"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("vamos/__init__.py", '__version__ = "1.0.0"\n')
        archive.writestr(f"{dist_info}/METADATA", metadata)
        archive.writestr(f"{dist_info}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        archive.writestr(f"{dist_info}/RECORD", "")
    constraints = tmp_path / "constraints.txt"
    constraints.write_text("", encoding="utf-8")

    _, python = create_runtime_environment(tmp_path / "venv", wheel, constraints, extras="")
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    installed = subprocess.run(
        [str(python), "-c", "import vamos; print(vamos.__file__)"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "site-packages" in installed.stdout
    assert str(shadow) not in installed.stdout
    lock = tmp_path / "runtime-lock.txt"
    write_runtime_lock(python, lock)
    assert "checkout-only" not in lock.read_text(encoding="utf-8")
