"""PEP 517 / PEP 660 build backend for Blood Python extensions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .builder import build_editable_wheel_file, build_sdist_file, build_wheel_file


def get_requires_for_build_wheel(config_settings: dict[str, Any] | None = None) -> list[str]:
    return []


def get_requires_for_build_editable(config_settings: dict[str, Any] | None = None) -> list[str]:
    return []


def get_requires_for_build_sdist(config_settings: dict[str, Any] | None = None) -> list[str]:
    return []


def build_wheel(
    wheel_directory: str,
    config_settings: dict[str, Any] | None = None,
    metadata_directory: str | None = None,
) -> str:
    release = True
    if config_settings and config_settings.get("profile") == "dev":
        release = False
    return build_wheel_file(Path.cwd(), Path(wheel_directory), release=release)


def build_editable(
    wheel_directory: str,
    config_settings: dict[str, Any] | None = None,
    metadata_directory: str | None = None,
) -> str:
    release = True
    if config_settings and config_settings.get("profile") == "dev":
        release = False
    return build_editable_wheel_file(Path.cwd(), Path(wheel_directory), release=release)


def build_sdist(
    sdist_directory: str,
    config_settings: dict[str, Any] | None = None,
) -> str:
    return build_sdist_file(Path.cwd(), Path(sdist_directory))
