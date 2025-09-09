from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image, ImageChops, ImageOps
import csv


@dataclass
class ScoreResult:
    name: str
    output_path: str
    target_path: str
    mse: float
    psnr: float
    ssim: Optional[float]  # placeholder; simplified scorer may omit SSIM


def _to_rgb(img: Image.Image) -> Image.Image:
    if img.mode == "RGB":
        return img
    if img.mode == "RGBA":
        # composite onto white background
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        return bg
    return img.convert("RGB")


def mse(a: Image.Image, b: Image.Image) -> float:
    # Mean squared error per pixel across RGB channels
    diff = ImageChops.difference(a, b)
    # Convert to raw bytes and compute MSE efficiently
    sq_sum = 0
    pixels = list(diff.getdata())
    n = len(pixels)
    if n == 0:
        return 0.0
    for r, g, b in pixels:
        sq_sum += r * r + g * g + b * b
    # Normalize by total number of color values
    return sq_sum / (n * 3)


def psnr_from_mse(mse_value: float, max_i: float = 255.0) -> float:
    if mse_value <= 1e-12:
        return 99.0
    import math
    return 20.0 * math.log10(max_i) - 10.0 * math.log10(mse_value)


def save_diff_heatmap(output_path: Path, target_path: Path, save_path: Path) -> None:
    a = _to_rgb(Image.open(output_path))
    b = _to_rgb(Image.open(target_path))
    if a.size != b.size:
        b = b.resize(a.size, Image.NEAREST)
    diff = ImageChops.difference(a, b)
    gray = diff.convert("L")
    heat = ImageOps.colorize(gray, black="black", white="red")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    heat.save(save_path)


def score_pair(output_path: Path, target_path: Path) -> ScoreResult:
    out_img = _to_rgb(Image.open(output_path))
    tgt_img = _to_rgb(Image.open(target_path))
    if out_img.size != tgt_img.size:
        tgt_img = tgt_img.resize(out_img.size, Image.NEAREST)
    m = mse(out_img, tgt_img)
    p = psnr_from_mse(m)
    return ScoreResult(
        name=output_path.stem,
        output_path=str(output_path),
        target_path=str(target_path),
        mse=m,
        psnr=p,
        ssim=None,
    )


def score_composition_dir(
    comp_dir: Path,
    save_diffs: bool = True,
    diff_dirname: str = "diffs",
    out_csv: Optional[Path] = None,
) -> Dict[str, object]:
    comp_dir = Path(comp_dir)
    meta_path = comp_dir / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"metadata.json not found in {comp_dir}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    instructions = meta.get("instructions", [])
    items = meta.get("items", [])

    results: List[ScoreResult] = []
    rows: List[Dict[str, object]] = []
    if save_diffs:
        (comp_dir / diff_dirname).mkdir(exist_ok=True)

    for idx, instr in enumerate(instructions):
        tgt = comp_dir / f"target_{idx:02d}.png"
        out = comp_dir / f"output_{idx:02d}.png"
        if out.exists() and tgt.exists():
            res = score_pair(out, tgt)
            results.append(res)
            diff_path = None
            if save_diffs:
                diff_path = comp_dir / diff_dirname / f"diff_{idx:02d}.png"
                save_diff_heatmap(out, tgt, diff_path)

            # Fetch size of the icon referenced in this instruction
            size_val = None
            for it in items:
                if it.get("name") == instr.get("icon"):
                    size_val = it.get("size")
                    break

            rows.append({
                "step": idx + 1,
                "name": res.name,
                "Icon changed": instr.get("icon"),
                "Color Changed": instr.get("color_name"),
                "size": size_val,
                "mse": res.mse,
                "psnr": res.psnr,
                "diff_path": str(diff_path) if diff_path else None,
            })

    overall = {
        "count": len(results),
        "avg_mse": float(sum(r.mse for r in results) / len(results)) if results else None,
        "avg_psnr": float(sum(r.psnr for r in results) / len(results)) if results else None,
    }

    report = {
        "overall": overall,
        "results": [asdict(r) for r in results],
    }

    # Overall row appended at end
    rows.append({
        "step": "overall",
        "name": "overall",
        "Icon changed": None,
        "Color Changed": None,
        "size": None,
        "mse": overall["avg_mse"],
        "psnr": overall["avg_psnr"],
        "diff_path": None,
    })

    # Optional CSV
    if out_csv is not None:
        fieldnames = [
            "step", "name", "Icon changed", "Color Changed", "size", "mse", "psnr", "diff_path",
        ]
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        report["csv_path"] = str(out_csv)

    report["rows"] = rows
    return report


