from __future__ import annotations

import argparse
from typing import Iterable
import json
from pathlib import Path

from .registry import IconRegistry
from .downloader import download_missing


def main() -> None:
    parser = argparse.ArgumentParser(prog="ColorSVGEnv", description="Compose PNGs from Lucide icons using registry.json")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("download-missing", help="Download any icons in registry.json that are not present on disk")

    comp = sub.add_parser("compose", help="Compose one or more PNGs from random unique icons")
    comp.add_argument("--out", help="Output PNG path (used if --instances=1)")
    comp.add_argument("--out-dir", default="outputs", help="Directory to save outputs (used when --instances>1 or when --out omitted)")
    comp.add_argument("--instances", type=int, default=1, help="Number of PNGs to generate")
    comp.add_argument("--width", type=int, default=1024)
    comp.add_argument("--height", type=int, default=1024)
    comp.add_argument("--min", dest="min_px", type=int, default=64)
    comp.add_argument("--max", dest="max_px", type=int, default=256)
    comp.add_argument("--max-icons", dest="max_icons", type=int, default=9)
    comp.add_argument("--seed", type=int, default=None)

    ds = sub.add_parser("dataset", help="Build a dataset of compositions with metadata and color-instructions")
    ds.add_argument("--out-dir", required=True, help="Output directory for the dataset")
    ds.add_argument("--instances", type=int, default=10)
    ds.add_argument("--width", type=int, default=1024)
    ds.add_argument("--height", type=int, default=1024)
    ds.add_argument("--min", dest="min_px", type=int, default=100)
    ds.add_argument("--max", dest="max_px", type=int, default=356)
    ds.add_argument("--max-icons", dest="max_icons", type=int, default=9)
    ds.add_argument("--seed", type=int, default=None)
    ds.add_argument("--instructions-per-comp", type=int, default=4, help="How many instructions per composition (defaults to number of items)")

    sheet = sub.add_parser("review-sheet", help="Render a sheet with all icons across standard colors")
    sheet.add_argument("--out", required=True, help="Output PNG path for the review sheet")
    sheet.add_argument("--icon-size", type=int, default=64)
    sheet.add_argument("--padding", type=int, default=8)

    score = sub.add_parser("score", help="Score outputs against targets for a composition directory")
    score.add_argument("--comp-dir", required=True, help="Path to composition directory with metadata.json, targets and outputs")
    score.add_argument("--out-json", help="Optional path to save JSON scores")
    score.add_argument("--csv", help="Optional CSV path for per-step/object/overall metrics")
    score.add_argument("--no-diffs", action="store_true", help="Disable saving diff heatmaps")

    bench = sub.add_parser("benchmark", help="Generate a small dataset, call a provider to produce outputs, and score")
    bench.add_argument("--out-dir", required=True, help="Evaluation working directory (outputs and scores will be written here)")
    bench.add_argument("--dataset-dir", help="Existing dataset root (copied into --out-dir); skips generation and ignores dataset params")
    bench.add_argument("--instances", type=int, default=2)
    bench.add_argument("--instructions-per-comp", type=int, default=2)
    bench.add_argument("--seed", type=int, default=123)
    bench.add_argument("--provider", choices=["gemini", "openai"], default="gemini")
    bench.add_argument("--gemini-model", default="gemini-2.5-flash-image-preview")
    bench.add_argument("--openai-model", default="gpt-image-1")
    bench.add_argument("--openai-size", default="1024x1024")
    bench.add_argument("--no-generate", action="store_true", help="Skip dataset generation; benchmark existing dataset in --out-dir")

    args = parser.parse_args()

    registry = IconRegistry.load()

    if args.cmd == "download-missing":
        downloaded = download_missing(registry.list_icons())
        for p in downloaded:
            print(f"downloaded {p.name} -> {p}")
        return

    if args.cmd == "compose":
        # Lazy import to avoid requiring Cairo unless composing
        from .composer import compose_random_grid, ComposeConfig

        cfg = ComposeConfig(
            canvas_width=args.width,
            canvas_height=args.height,
            min_icon_px=args.min_px,
            max_icon_px=args.max_px,
            max_icons=args.max_icons,
        )
        instances = max(1, int(args.instances))
        base_seed = args.seed

        outputs: list[Path] = []
        if instances == 1 and args.out:
            out_path = Path(args.out)
            outputs.append(compose_random_grid(out_path, cfg, seed=base_seed))
        else:
            out_dir = Path(args.out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            for i in range(instances):
                seed_i = (base_seed + i) if base_seed is not None else None
                out_path = out_dir / f"compose_{i:03d}.png"
                outputs.append(compose_random_grid(out_path, cfg, seed=seed_i))

        for p in outputs:
            print(f"wrote {p}")
        return

    if args.cmd == "dataset":
        from .composer import build_dataset, ComposeConfig
        cfg = ComposeConfig(
            canvas_width=args.width,
            canvas_height=args.height,
            min_icon_px=args.min_px,
            max_icon_px=args.max_px,
            max_icons=args.max_icons,
        )
        out_dir = Path(args.out_dir)
        path = build_dataset(
            out_dir=out_dir,
            instances=args.instances,
            config=cfg,
            seed=args.seed,
            instructions_per_comp=args.instructions_per_comp,
        )
        print(f"dataset -> {path}")
        return

    if args.cmd == "review-sheet":
        from .composer import render_review_sheet
        out = Path(args.out)
        path = render_review_sheet(out, icon_size=args.icon_size, padding=args.padding)
        print(f"review-sheet -> {path}")
        return

    if args.cmd == "score":
        from .scorer import score_composition_dir
        comp_dir = Path(args.comp_dir)
        report = score_composition_dir(
            comp_dir,
            save_diffs=not args.no_diffs,
            out_csv=Path(args.csv) if args.csv else None,
        )
        if args.out_json:
            outp = Path(args.out_json)
            outp.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"score -> {outp}")
        else:
            import pprint
            pprint.pprint(report)
        return

    if args.cmd == "benchmark":
        from .benchmark import generate_small_dataset, run_benchmark
        root = Path(args.out_dir)
        if args.dataset_dir:
            from .benchmark import _copy_dataset
            print("Using --dataset-dir; skipping dataset generation and copying dataset to --out-dir. Any dataset params are ignored.")
            _copy_dataset(Path(args.dataset_dir), root)
        elif not args.no_generate:
            generate_small_dataset(root, instances=args.instances, instructions_per_comp=args.instructions_per_comp, seed=args.seed)
        summary = run_benchmark(
            root,
            provider=args.provider,
            gemini_model=args.gemini_model,
            openai_model=args.openai_model,
            openai_size=args.openai_size,
        )
        print(json.dumps(summary, indent=2))
        return


if __name__ == "__main__":
    main()


