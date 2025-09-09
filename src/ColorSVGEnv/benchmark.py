from __future__ import annotations

import json
import mimetypes
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

from google import genai
from google.genai import types
import base64

from .composer import ComposeConfig, build_dataset
from .scorer import score_composition_dir


PROMPT_SUFFIX = " - Fill the icon only - Keep the outline black"


def ensure_api_key() -> str:
    # Support either GEMINI_API_KEY or GOOGLE_API_KEY
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:
        pass
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY or GOOGLE_API_KEY in environment")
    return api_key


def _generate_with_history(client: genai.Client, model: str, history: list[types.Content], user_parts: list[types.Part]) -> tuple[bytes | None, str | None]:
    contents = [*history, types.Content(role="user", parts=user_parts)]
    config = types.GenerateContentConfig(response_modalities=["IMAGE", "TEXT"])
    generated_bytes: bytes | None = None
    mime: str | None = None
    for chunk in client.models.generate_content_stream(model=model, contents=contents, config=config):
        if not chunk.candidates or not chunk.candidates[0].content or not chunk.candidates[0].content.parts:
            continue
        part = chunk.candidates[0].content.parts[0]
        if getattr(part, "inline_data", None) and getattr(part.inline_data, "data", None):
            generated_bytes = part.inline_data.data
            mime = part.inline_data.mime_type or "image/png"
            break
    return generated_bytes, mime


def _clean_dataset_root(out_root: Path) -> None:
    if not out_root.exists():
        return
    for p in out_root.iterdir():
        if p.is_dir() and p.name.startswith("comp_"):
            # remove directory tree
            import shutil
            shutil.rmtree(p, ignore_errors=True)


def _copy_dataset(dataset_root: Path, out_root: Path) -> None:
    """Copy a prepared dataset (base.png, metadata.json, target_XX.png) into out_root.

    - Removes existing comp_* in out_root first to avoid mixing
    - Skips copying any output_*.png and diffs
    """
    dataset_root = Path(dataset_root)
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    # Clean existing comps in out_root
    for p in out_root.iterdir():
        if p.is_dir() and p.name.startswith("comp_"):
            import shutil
            shutil.rmtree(p, ignore_errors=True)

    # Copy filtered files
    import shutil
    for comp_dir in sorted(p for p in dataset_root.iterdir() if p.is_dir() and p.name.startswith("comp_")):
        dst = out_root / comp_dir.name
        dst.mkdir(parents=True, exist_ok=True)
        # Copy required files if present
        for fname in ["base.png", "metadata.json"]:
            srcf = comp_dir / fname
            if srcf.exists():
                shutil.copy2(srcf, dst / fname)
        # Copy targets only
        for item in comp_dir.iterdir():
            if item.is_file() and item.name.startswith("target_") and item.suffix.lower() == ".png":
                shutil.copy2(item, dst / item.name)


def generate_small_dataset(out_root: Path, instances: int = 2, instructions_per_comp: int = 2, seed: int = 123, fresh: bool = True) -> Path:
    if fresh:
        _clean_dataset_root(out_root)
    cfg = ComposeConfig()
    return build_dataset(out_root, instances=instances, config=cfg, seed=seed, instructions_per_comp=instructions_per_comp)


def _ensure_openai_key() -> str:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:
        pass
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("Missing OPENAI_API_KEY in environment")
    return key


def run_benchmark(
    dataset_root: Path,
    provider: str = "gemini",
    gemini_model: str = "gemini-2.0-flash-preview-image-generation",
    openai_model: str = "gpt-image-1",
    openai_size: str = "1024x1024",
) -> Dict[str, object]:
    dataset_root = Path(dataset_root)
    if provider.lower() == "gemini":
        # Iterate subfolders comp_*/ and create outputs via Gemini with conversational context
        client = genai.Client(api_key=ensure_api_key())
        model = gemini_model
        for comp_dir in sorted(p for p in dataset_root.iterdir() if p.is_dir() and p.name.startswith("comp_")):
            meta = json.loads((comp_dir / "metadata.json").read_text(encoding="utf-8"))
            base_path = comp_dir / "base.png"
            base_bytes = base_path.read_bytes()
            # Start a history with the base image and a brief system framing
            history: list[types.Content] = [
                types.Content(role="user", parts=[
                    types.Part.from_text(text="You are an image editor. Apply step-by-step edits to the provided image."),
                    types.Part.from_bytes(data=base_bytes, mime_type="image/png"),
                ])
            ]
            for idx, instr in enumerate(meta.get("instructions", [])):
                prompt_text = instr.get("text", "") + PROMPT_SUFFIX
                out_path = comp_dir / f"output_{idx:02d}.png"
                if out_path.exists():
                    continue
                try:
                    generated_bytes, mime = _generate_with_history(
                        client, model, history, [types.Part.from_text(text=prompt_text)]
                    )
                    if generated_bytes:
                        out_path.with_suffix(mimetypes.guess_extension(mime) or ".png").write_bytes(generated_bytes)
                        # Append the model's produced image back to history to maintain context
                        history.append(types.Content(role="model", parts=[types.Part.from_bytes(data=generated_bytes, mime_type=mime or "image/png")]))
                except Exception as e:
                    print(f"[Gemini] generation failed for {out_path} :: {e}", file=sys.stderr)
                    continue
    elif provider.lower() == "openai":
        try:
            from openai import OpenAI
        except Exception:
            print("[OpenAI] openai package not available; please install openai>=1.0", file=sys.stderr)
            return {"overall": {"compositions": 0, "avg_mse": None, "avg_psnr": None}, "compositions": []}
        client = OpenAI(api_key=_ensure_openai_key())
        for comp_dir in sorted(p for p in dataset_root.iterdir() if p.is_dir() and p.name.startswith("comp_")):
            meta = json.loads((comp_dir / "metadata.json").read_text(encoding="utf-8"))
            base_path = comp_dir / "base.png"
            for idx, instr in enumerate(meta.get("instructions", [])):
                prompt_text = instr.get("text", "") + PROMPT_SUFFIX
                out_path = comp_dir / f"output_{idx:02d}.png"
                if out_path.exists():
                    continue
                src = base_path if idx == 0 else (comp_dir / f"output_{idx-1:02d}.png")
                if not src.exists():
                    src = base_path
                try:
                    with open(src, "rb") as f:
                        resp = client.images.edits(
                            model=openai_model,
                            image=f,
                            prompt=prompt_text,
                            size=openai_size,
                        )
                    if resp and getattr(resp, "data", None) and resp.data[0].b64_json:
                        img_bytes = base64.b64decode(resp.data[0].b64_json)
                        out_path.write_bytes(img_bytes)
                except Exception as e:
                    print(f"[OpenAI] generation failed for {out_path} :: {e}", file=sys.stderr)
                    continue
    else:
        print(f"Unknown provider: {provider}", file=sys.stderr)

    # Score each composition
    reports = []
    all_step_rows = []
    for comp_dir in sorted(p for p in dataset_root.iterdir() if p.is_dir() and p.name.startswith("comp_")):
        csv_path = comp_dir / "scores.csv"
        report = score_composition_dir(comp_dir, out_csv=csv_path)
        reports.append({"comp": comp_dir.name, **report["overall"]})
        # Collect per-step rows
        try:
            for row in report.get("rows", []):
                step = row.get("step")
                if isinstance(step, int):
                    all_step_rows.append(row)
        except Exception:
            pass

    # Overall across compositions
    import math
    all_mse = [r["avg_mse"] for r in reports if r.get("avg_mse") is not None]
    all_psnr = [r["avg_psnr"] for r in reports if r.get("avg_psnr") is not None]
    overall = {
        "compositions": len(reports),
        "avg_mse": float(sum(all_mse) / len(all_mse)) if all_mse else None,
        "avg_psnr": float(sum(all_psnr) / len(all_psnr)) if all_psnr else None,
    }
    # Write summary CSV across all comps
    try:
        import csv as _csv
        summary_csv = dataset_root / "summary.csv"
        with open(summary_csv, "w", newline="", encoding="utf-8") as f:
            writer = _csv.DictWriter(f, fieldnames=["comp", "avg_mse", "avg_psnr", "count"])
            writer.writeheader()
            for r in reports:
                writer.writerow({
                    "comp": r.get("comp"),
                    "avg_mse": r.get("avg_mse"),
                    "avg_psnr": r.get("avg_psnr"),
                    "count": r.get("count"),
                })
    except Exception as e:
        print(f"[Summary] failed to write summary.csv :: {e}", file=sys.stderr)

    # Write per-step summary CSV
    try:
        from collections import defaultdict
        import csv as _csv
        agg = defaultdict(lambda: {"mse_sum": 0.0, "psnr_sum": 0.0, "count": 0})
        for r in all_step_rows:
            s = r.get("step")
            m = r.get("mse")
            p = r.get("psnr")
            if isinstance(s, int) and isinstance(m, (int, float)) and isinstance(p, (int, float)):
                agg[s]["mse_sum"] += float(m)
                agg[s]["psnr_sum"] += float(p)
                agg[s]["count"] += 1
        step_csv = dataset_root / "summary_by_step.csv"
        with open(step_csv, "w", newline="", encoding="utf-8") as f:
            writer = _csv.DictWriter(f, fieldnames=["step", "avg_mse", "avg_psnr", "count"])
            writer.writeheader()
            for step in sorted(agg.keys()):
                cnt = agg[step]["count"] or 1
                writer.writerow({
                    "step": step,
                    "avg_mse": agg[step]["mse_sum"] / cnt,
                    "avg_psnr": agg[step]["psnr_sum"] / cnt,
                    "count": agg[step]["count"],
                })
    except Exception as e:
        print(f"[Summary] failed to write summary_by_step.csv :: {e}", file=sys.stderr)

    return {
        "overall": overall,
        "compositions": reports,
        "summary_csv": str(dataset_root / "summary.csv"),
        "summary_by_step_csv": str(dataset_root / "summary_by_step.csv"),
    }


