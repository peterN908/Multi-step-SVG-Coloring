# Multi-turn SVG Colouring Environment

## Concept
Evaluate a model's ability to make successive edits to a base image.

Process:
- Generate a base image composed of non-overlapping SVG icons (e.g., dog, cat, tree)
- Produce an instruction targeting one icon (e.g., "color the cat brown")
- Send the base image and the instruction to a model to produce an edited image
- Score the edited image against the ideal using MSE and PSNR
- Repeat for a fixed number of steps

## Sample Data and results

### Base Image
<img src="images/base.png" alt="Base image" width="400">

### Target vs Actual outcomes
<img src="images/Steps.png" alt="Target vs actual outcomes" width="700">

### Gemini Flash 2.0 vs 2.5
<img src="images/gemini_2.0_vs_2.5.png" alt="Gemini Flash 2.0 vs 2.5" width="600">
*As measured across 10 instances with 4 steps in each.*

A small sample dataset is provided in [sample_data_and_benchmarking](sample_data_and_benchmarking/)

## Quick start

- Download missing icons from `lucide/registry.json`:
  
  ```bash
  ColorSVGEnv download-missing
  ```

- Compose a single image:
  
  ```bash
  ColorSVGEnv compose --out out.png --width 1024 --height 1024 --min 64 --max 256 --max-icons 9 --seed 123
  ```

- Compose multiple images:
  
  ```bash
  ColorSVGEnv compose --instances 10 --out-dir outputs --seed 123
  ```

- Generate a dataset:
  
  ```bash
  ColorSVGEnv dataset --out-dir data --instances 10 --width 1024 --height 1024 --min 84 --max 256 --max-icons 9 --seed 123 --instructions-per-comp 3
  ```

- Create a review sheet:
  
  ```bash
  ColorSVGEnv review-sheet --out review_sheet.png --icon-size 48 --padding 6
  ```

- Score a composition directory:
  
  ```bash
  ColorSVGEnv score --comp-dir path/to/comp_xxxx --out-json scores.json --csv scores.csv
  ```

- Benchmark (generate + evaluate, or evaluate-only with `--no-generate`):
  
  ```bash
  ColorSVGEnv benchmark --out-dir bench_run --instances 2 --instructions-per-comp 2 --seed 123
  ```
  
  Options: `--provider {gemini|openai}` (default gemini), `--openai-model gpt-image-1`, `--openai-size 1024x1024`.

### Notes
- `compose` auto-downloads any missing icons listed in `lucide/registry.json` before rendering.
- `dataset` writes each composition into its own folder with:
  - `base.png`: the base composition
  - `metadata.json`: placed items (name, x, y, size), config, and generated instructions
  - `target_XX.png`: colored-in versions per instruction
- Default output folder is `./outputs` when `--out` is omitted or `--instances > 1`.
- Placement is non-overlapping within the canvas; sizes are random in `[--min, --max]`; icons are unique; at most `--max-icons` are used.
- All renders include a top color bar legend (red, orange, green, purple, blue, yellow). Icons are placed below this bar.
- Coloring uses only these standard colors and preserves black outlines of the SVGs.
- PNGs are saved with an opaque white background (no transparency).

## Scoring
`ColorSVGEnv score` compares `output_XX.png` to `target_XX.png` in a composition folder and can save:
- JSON summary (`--out-json`): per-step metrics plus overall averages
- CSV (`--csv`): one row per step and one final overall row with columns:
  - `step`, `name`, `Icon changed`, `Color Changed`, `size`, `mse`, `psnr`, `diff_path`
- Difference heatmaps are saved to `<comp_dir>/diffs/` unless `--no-diffs` is used

## Benchmarking
`ColorSVGEnv benchmark` will:
- Generate a small dataset (instances × instructions-per-comp)
- Call the selected provider to produce `output_XX.png` per step (`gemini-2.5-flash-image-preview` or `gpt-image-1` edits)
- Score each composition and print an overall summary
- Save `summary.csv` (PSNR/MSE across compositions) in the dataset root

Run separately (generate first, then benchmark):
- Generate:
  
  ```bash
  ColorSVGEnv dataset --out-dir data --instances 10 --instructions-per-comp 3 --seed 123
  ```
- Benchmark in-place:
  
  ```bash
  ColorSVGEnv benchmark --out-dir data --no-generate --provider gemini
  ```
- Copy from a source dataset into a fresh working directory and benchmark:
  
  ```bash
  ColorSVGEnv benchmark --dataset-dir data --out-dir eval_work --no-generate --provider openai
  ```

Conversation flow:
- Sends `base.png` once to start the session
- Each subsequent step sends only the textual instruction; the model’s last image stays in context
- Model outputs are fed back into the chat history so edits build cumulatively
- Instruction suffix appended for clarity: ` - Fill the icon only - Keep the outline black`

API keys: place in a `.env` at the repo root (auto-loaded) or export in your shell.

```bash
# .env example
GEMINI_API_KEY=your_key_here   # or GOOGLE_API_KEY
OPENAI_API_KEY=your_key_here   # for OpenAI

# Shell example
export GEMINI_API_KEY=your_key_here
```

## Prerequisites (rendering)
- macOS (Homebrew): `brew install cairo`
- or Conda: `conda install -y -c conda-forge cairo`

## Storage
- Registry: `lucide/registry.json` (repo-local)
- SVGs: `lucide/icons/*.svg` (created at first use)
- Override with `LUCIDE_HOME=/custom/path` if desired; falls back to `~/.lucide` if not in a repo

## Icons
- Uses Lucide icons (ISC license). See `https://lucide.dev` and icon docs like [lucide.dev/icons/rabbit](https://lucide.dev/icons/rabbit).
