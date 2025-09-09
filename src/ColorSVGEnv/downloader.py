from __future__ import annotations

from pathlib import Path
import requests

from .registry import DEFAULT_ICONS_DIR, ensure_storage


def icon_svg_url(name: str) -> str:
    # Raw SVGs are provided by the lucide-static package
    # Example: https://unpkg.com/lucide-static@latest/icons/rabbit.svg
    return f"https://unpkg.com/lucide-static@latest/icons/{name}.svg"


def download_icon_svg(name: str, dest_dir: Path | None = None, overwrite: bool = True) -> Path | None:
    ensure_storage()
    if dest_dir is None:
        dest_dir = DEFAULT_ICONS_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / f"{name}.svg"
    if dest_path.exists() and not overwrite:
        return dest_path

    url = icon_svg_url(name)
    response = requests.get(url, timeout=20)
    if response.status_code == 404:
        # Skip icons that don't exist under this name
        return None
    response.raise_for_status()
    # Basic sanity check
    content_type = response.headers.get("Content-Type", "")
    if "svg" not in content_type and not response.text.strip().startswith("<svg"):
        raise ValueError(f"Unexpected content when fetching {name}: {content_type}")

    dest_path.write_text(response.text, encoding="utf-8")
    return dest_path


def download_missing(icons: list[str], dest_dir: Path | None = None) -> list[Path]:
    ensure_storage()
    if dest_dir is None:
        dest_dir = DEFAULT_ICONS_DIR
    downloaded: list[Path] = []
    for name in icons:
        path = dest_dir / f"{name}.svg"
        if not path.exists():
            result = download_icon_svg(name, dest_dir=dest_dir)
            if result is not None:
                downloaded.append(result)
    return downloaded


