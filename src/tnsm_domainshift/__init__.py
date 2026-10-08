"""QoT datasets of an aging optical network (TNSM 2026 domain-shift study)."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("tnsm-domainshift")
except PackageNotFoundError:  # pragma: no cover - source tree without installation
    __version__ = "0+unknown"

__all__ = ["__version__"]
