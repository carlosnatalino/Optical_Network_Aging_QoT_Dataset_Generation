"""Provenance of a run: software versions, repo commit, the gym commit and the scenario."""

from __future__ import annotations

import json
import platform
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from enum import Enum
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path
from typing import Any

import optical_networking_gym
from optical_networking_gym import ScenarioConfig

GYM_DISTRIBUTION = "optical-networking-gym"


def package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def gym_commit() -> str:
    """Commit of the installed gym, from its PEP 610 ``direct_url.json``."""
    try:
        text = distribution(GYM_DISTRIBUTION).read_text("direct_url.json")
    except PackageNotFoundError:
        return "unknown"
    if not text:
        return "unknown"
    vcs_info = json.loads(text).get("vcs_info", {})
    return str(vcs_info.get("commit_id", "unknown"))


def repo_commit() -> str:
    """Commit of this repository (``git rev-parse HEAD``), or ``unknown``."""
    root = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except OSError, subprocess.CalledProcessError:
        return "unknown"
    dirty = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=root,
        capture_output=True,
        text=True,
    )
    if dirty.returncode == 0 and dirty.stdout.strip():
        return f"{commit}-dirty"
    return commit or "unknown"


def scenario_config_json(config: ScenarioConfig) -> str:
    """The full gym ``ScenarioConfig`` as JSON (enums as values, paths as strings)."""

    def default(value: Any) -> Any:
        if isinstance(value, Enum):
            return value.value
        if isinstance(value, Path):
            return _portable_path(value)
        if hasattr(value, "tolist"):
            return value.tolist()
        return repr(value)

    return json.dumps(asdict(config), default=default, sort_keys=True)


def _portable_path(path: Path) -> str:
    """A path without machine-specific parts: relative to the installed gym
    package when inside it (e.g. its built-in topologies), else the file name."""
    package = Path(optical_networking_gym.__file__).parent
    try:
        return f"{package.name}/{path.resolve().relative_to(package.resolve()).as_posix()}"
    except ValueError:
        return path.name


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def software_attrs() -> dict[str, str]:
    return {
        "software_qot_aging": package_version("qot-aging"),
        "software_qot_aging_commit": repo_commit(),
        "software_optical_networking_gym": package_version(GYM_DISTRIBUTION),
        "software_optical_networking_gym_commit": gym_commit(),
        "software_python": platform.python_version(),
        "software_numpy": package_version("numpy"),
        "software_xarray": package_version("xarray"),
        "software_h5netcdf": package_version("h5netcdf"),
    }
