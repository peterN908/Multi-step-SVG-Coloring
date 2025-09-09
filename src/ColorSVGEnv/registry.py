from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional


def _discover_repo_root(start: Optional[Path] = None) -> Optional[Path]:
    """Find nearest directory containing pyproject.toml starting from CWD.

    Returns None if not found.
    """
    current = (start or Path.cwd()).resolve()
    for parent in [current, *current.parents]:
        if (parent / "pyproject.toml").exists():
            return parent
    return None


def _resolve_storage_home() -> Path:
    # 1) Prefer explicit env override
    env_home = os.getenv("LUCIDE_HOME")
    if env_home:
        return Path(env_home).expanduser().resolve()

    # 2) If running inside a repo (has pyproject.toml), use repo-local 'lucide/'
    repo_root = _discover_repo_root()
    if repo_root is not None:
        return repo_root / "lucide"

    # 3) Fallback to user home directory
    return Path.home() / ".lucide"


DEFAULT_HOME = _resolve_storage_home()
DEFAULT_ICONS_DIR = DEFAULT_HOME / "icons"
DEFAULT_REGISTRY_PATH = DEFAULT_HOME / "registry.json"


def ensure_storage(home: Path = DEFAULT_HOME) -> None:
    home.mkdir(parents=True, exist_ok=True)
    (home / "icons").mkdir(parents=True, exist_ok=True)
    if not (home / "registry.json").exists():
        with open(home / "registry.json", "w", encoding="utf-8") as f:
            json.dump({"icons": []}, f, indent=2)


@dataclass
class IconRegistry:
    icons: List[str]

    @staticmethod
    def load(path: Path = DEFAULT_REGISTRY_PATH) -> "IconRegistry":
        ensure_storage(path.parent)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return IconRegistry(icons=sorted(set(data.get("icons", []))))

    def save(self, path: Path = DEFAULT_REGISTRY_PATH) -> None:
        ensure_storage(path.parent)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)

    def list_icons(self) -> List[str]:
        return list(self.icons)

    def add_icon(self, name: str) -> bool:
        name = name.strip()
        if not name:
            return False
        if name in self.icons:
            return False
        self.icons.append(name)
        self.icons.sort()
        return True

    def remove_icon(self, name: str) -> bool:
        if name in self.icons:
            self.icons.remove(name)
            return True
        return False


