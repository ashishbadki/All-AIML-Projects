
"""Verify MathForge wheel and source-distribution structure and metadata."""

from __future__ import annotations

import argparse
import email
import re
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import venv
import zipfile
from pathlib import Path, PurePosixPath

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COPYRIGHT_NOTICE = "Copyright (c) 2026 Ashish Badki"
DEVELOPMENT_DIRECTORY_NAMES = frozenset(
    {
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".hypothesis",
        ".cache",
        "build",
        "dist",
        "site",
        "htmlcov",
    }
)
DEVELOPMENT_FILE_NAMES = frozenset({".coverage", "coverage.xml"})
BYTECODE_SUFFIXES = (".pyc", ".pyo")


def project_metadata() -> tuple[str, str]:
    """Read the authoritative package name and version from pyproject.toml."""
    pyproject_path = PROJECT_ROOT / "pyproject.toml"

    try:
        configuration = tomllib.loads(
            pyproject_path.read_text(encoding="utf-8")
        )
        project = configuration["project"]
        name = project["name"]
        version = project["version"]
    except (OSError, KeyError, TypeError, tomllib.TOMLDecodeError) as exc:
        raise SystemExit(
            f"Could not read valid project metadata from {pyproject_path}: {exc}"
        ) from exc

    if not isinstance(name, str) or not name.strip():
        raise SystemExit("Project name must be a non-empty string.")

    if not isinstance(version, str) or not version.strip():
        raise SystemExit("Project version must be a non-empty string.")

    return name, version


def normalized_name(name: str, separator: str) -> str:
    """Normalize a distribution name using the requested separator."""
    return re.sub(r"[-_.]+", separator, name).lower()


def metadata_from_wheel(wheel: Path) -> tuple[str, list[str]]:
    """Read wheel metadata and return it with the archive member names."""
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        metadata_files = [
            name for name in names
            if name.endswith(".dist-info/METADATA")
        ]

        if len(metadata_files) != 1:
            raise SystemExit(
                f"Expected exactly one METADATA file in {wheel.name}."
            )

        metadata_name = metadata_files[0]
        return archive.read(metadata_name).decode("utf-8"), names


def development_artifacts(member_names: list[str]) -> list[str]:
    """Return generated or development-only members in a distribution archive."""
    artifacts: list[str] = []
    for name in member_names:
        path = PurePosixPath(name.rstrip("/"))
        if (
            any(part in DEVELOPMENT_DIRECTORY_NAMES for part in path.parts)
            or path.name in DEVELOPMENT_FILE_NAMES
            or path.name.endswith(BYTECODE_SUFFIXES)
        ):
            artifacts.append(name)
    return artifacts


def machine_learning_members(member_names: list[str]) -> list[str]:
    """Return any archived member belonging to the intentionally absent ML package."""
    return [
        name
        for name in member_names
        if any(
            current == "mathforge" and following == "ml"
            for current, following in zip(
                PurePosixPath(name.rstrip("/")).parts,
                PurePosixPath(name.rstrip("/")).parts[1:],
            )
        )
    ]


def reject_unwanted_members(member_names: list[str], artifact_name: str) -> None:
    """Fail when an artifact includes development files or the excluded ML package."""
    development_files = development_artifacts(member_names)
    if development_files:
        raise SystemExit(
            f"{artifact_name} contains generated or development files: "
            + ", ".join(development_files)
        )
    ml_files = machine_learning_members(member_names)
    if ml_files:
        raise SystemExit(
            f"{artifact_name} contains the intentionally excluded mathforge/ml package: "
            + ", ".join(ml_files)
        )


def verify_clean_wheel_install(wheel: Path) -> None:
    """Install a wheel in a new virtual environment and run public API smoke tests."""
    with tempfile.TemporaryDirectory(prefix="mathforge-wheel-check-") as temporary_directory:
        environment = Path(temporary_directory) / "environment"
        venv.EnvBuilder(with_pip=True).create(environment)
        python = environment / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        subprocess.run(
            [str(python), "-m", "pip", "install", "--no-index", "--no-deps", str(wheel.resolve())],
            check=True,
        )
        smoke_test = (
            "from mathforge import Matrix, Vector\n"
            "from mathforge.differential_equations import runge_kutta4\n"
            "from mathforge.signal_processing import fft\n"
            "assert (Matrix([[2]]) @ Matrix([[3]])).values == ((6.0,),)\n"
            "assert Vector([1]).dimension == 1\n"
            "assert fft([1, 2, 3, 4])[0] == 10\n"
            "assert runge_kutta4(lambda time, value: value, 0, 1, 0.1, 0.1).values[-1] > 1"
        )
        subprocess.run([str(python), "-c", smoke_test], check=True)


def verify(distribution_directory: Path) -> None:
    """Check release files against pyproject metadata and package structure."""
    if not distribution_directory.exists():
        raise SystemExit(
            f"Distribution directory does not exist: {distribution_directory}"
        )
    if not distribution_directory.is_dir():
        raise SystemExit(
            f"Distribution path is not a directory: {distribution_directory}"
        )

    project_name, project_version = project_metadata()

    wheel_name = normalized_name(project_name, "_")
    source_name = normalized_name(project_name, "-")

    wheels = sorted(distribution_directory.glob(f"{wheel_name}-*.whl"))
    archives = sorted(
        distribution_directory.glob(f"{source_name}-*.tar.gz")
    )

    if len(wheels) != 1 or len(archives) != 1:
        raise SystemExit(
            "Expected exactly one project wheel and one source distribution."
        )

    expected_wheel_prefix = f"{wheel_name}-{project_version}-"
    expected_source_name = f"{source_name}-{project_version}.tar.gz"
    if not wheels[0].name.startswith(expected_wheel_prefix):
        raise SystemExit(
            f"Wheel filename does not match declared version {project_version}: "
            f"{wheels[0].name}"
        )
    if archives[0].name != expected_source_name:
        raise SystemExit(
            f"Source distribution filename does not match declared version "
            f"{project_version}: {archives[0].name}"
        )

    metadata_text, wheel_names = metadata_from_wheel(wheels[0])
    metadata = email.message_from_string(metadata_text)

    if (
        metadata["Name"] != project_name
        or metadata["Version"] != project_version
    ):
        raise SystemExit(
            f"Wheel metadata does not identify "
            f"{project_name} {project_version}."
        )

    if "License-Expression: MIT" not in metadata_text:
        raise SystemExit(
            "Wheel metadata does not retain the declared MIT license expression."
        )

    required_urls = {"Repository", "Issues", "Changelog"}
    recorded_urls = {
        value.partition(",")[0]
        for value in metadata.get_all("Project-URL", [])
    }

    if not required_urls.issubset(recorded_urls):
        raise SystemExit(
            "Wheel metadata does not retain all configured project URLs."
        )

    if "mathforge/__init__.py" not in wheel_names:
        raise SystemExit(
            "Wheel does not contain the mathforge package root."
        )

    license_members = [
        name for name in wheel_names
        if name.endswith(".dist-info/licenses/LICENSE")
    ]

    if len(license_members) != 1:
        raise SystemExit(
            "Wheel does not contain exactly one packaged LICENSE file."
        )

    with zipfile.ZipFile(wheels[0]) as archive:
        wheel_license = archive.read(license_members[0]).decode("utf-8")

    if COPYRIGHT_NOTICE not in wheel_license:
        raise SystemExit(
            "Wheel LICENSE does not contain the confirmed copyright notice."
        )

    reject_unwanted_members(wheel_names, "Wheel")

    prefix = f"{source_name}-{project_version}/"

    with tarfile.open(archives[0]) as archive:
        source_names = archive.getnames()

        required_source_files = {
            prefix + "pyproject.toml",
            prefix + "src/mathforge/__init__.py",
            prefix + "README.md",
            prefix + "LICENSE",
        }

        missing = sorted(required_source_files.difference(source_names))

        if missing:
            raise SystemExit(
                f"Source distribution is missing: {', '.join(missing)}"
            )

        reject_unwanted_members(source_names, "Source distribution")

        try:
            source_license_member = archive.getmember(prefix + "LICENSE")
        except KeyError as exc:
            raise SystemExit(
                "Source distribution is missing LICENSE."
            ) from exc

        source_license_file = archive.extractfile(source_license_member)

        if source_license_file is None:
            raise SystemExit(
                "Could not read LICENSE from source distribution."
            )

        source_license = source_license_file.read().decode("utf-8")

    if COPYRIGHT_NOTICE not in source_license:
        raise SystemExit(
            "Source distribution LICENSE does not contain "
            "the confirmed copyright notice."
        )

    print(
        f"Verified {wheels[0].name} and {archives[0].name}."
    )
    print(
        f"Verified package metadata: {project_name} {project_version}."
    )
    print(
        "Verified MIT LICENSE inclusion in both distribution artifacts."
    )
    print("Verified both distribution artifacts exclude development files and mathforge/ml.")
    verify_clean_wheel_install(wheels[0])
    print("Installed the wheel in a clean temporary environment and passed API smoke tests.")


def main() -> None:
    """Parse CLI input and verify a build directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "distribution_directory",
        type=Path,
        nargs="?",
        default=Path("dist"),
    )
    arguments = parser.parse_args()
    verify(arguments.distribution_directory)


if __name__ == "__main__":
    main()
