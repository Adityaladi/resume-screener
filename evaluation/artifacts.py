"""Local, single-writer experiments. No configurable destination or replacement."""

import re
from pathlib import Path, PureWindowsPath
from uuid import uuid4

from utils.runtime_assets import PROJECT, bundle_dir


def _root() -> Path:
    root = PROJECT / ".experiments"
    if root.resolve() != root or root.is_relative_to(bundle_dir().resolve()):
        raise ValueError("unsafe experiment root")
    return root


def new_run() -> Path:
    path = _root() / f"v1-{uuid4().hex}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def write(run: Path, name: str, payload: bytes) -> None:
    if (
        run.parent != _root()
        or not re.fullmatch(r"v1-[a-f0-9]{32}", run.name)
        or run.resolve(strict=True) != run
        or run.is_relative_to(bundle_dir().resolve())
        or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}\.(json|npy|txt)", name)
        or PureWindowsPath(name).is_reserved()
    ):
        raise ValueError("unsafe experiment destination")
    with (run / name).open("xb") as output:
        output.write(payload)
