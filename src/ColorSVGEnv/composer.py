from __future__ import annotations

import random
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, List, Tuple, Dict, Optional

from PIL import Image, ImageDraw, ImageFont
from lxml import etree as ET
from copy import deepcopy
import cairosvg

from .registry import IconRegistry, DEFAULT_ICONS_DIR
from .downloader import download_missing


@dataclass
class ComposeConfig:
    canvas_width: int = 1024
    canvas_height: int = 1024
    min_icon_px: int = 84
    max_icon_px: int = 256
    max_icons: int = 9
    header_height: int = 72
    background_rgba: Tuple[int, int, int, int] = (255, 255, 255, 255)  # opaque white
    guidance_enabled: bool = True
    guidance_height: int = 40
    guidance_text: str = "EDIT BELOW HERE ONLY"
    heading_enabled: bool = True
    heading_height: int = 36
    heading_text: str = "GUIDANCE FOR COLORING"
    sample_enabled: bool = True
    sample_height: int = 90
    sample_fill_rgb: Tuple[int, int, int] = (255, 0, 0)


@dataclass
class PlacedIcon:
    name: str
    x: int
    y: int
    size: int


def _load_registry_icons() -> list[str]:
    reg = IconRegistry.load()
    # ensure uniqueness and stable order
    return list(dict.fromkeys(reg.icons))


def _try_place(non_overlapping_boxes: list[Tuple[int, int, int, int]],
               canvas_w: int,
               canvas_h: int,
               size: int,
               y_min: int = 0,
               max_attempts: int = 200) -> Tuple[int, int] | None:
    if y_min > canvas_h - size:
        return None
    for _ in range(max_attempts):
        x = random.randint(0, canvas_w - size)
        y = random.randint(y_min, canvas_h - size)
        new_box = (x, y, x + size, y + size)
        if all(not _intersects(new_box, b) for b in non_overlapping_boxes):
            return x, y
    return None


def _intersects(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (ax2 <= bx1 or bx2 <= ax1 or ay2 <= by1 or by2 <= ay1)


def _render_svg_to_png_bytes(svg_path: Path, pixel_size: int) -> bytes:
    return cairosvg.svg2png(url=str(svg_path), output_width=pixel_size, output_height=pixel_size)


def _render_colored_svg_to_png_bytes(svg_path: Path, pixel_size: int, fill_rgb: Tuple[int, int, int]) -> bytes:
    svg_text = svg_path.read_text(encoding="utf-8")
    try:
        root = ET.fromstring(svg_text.encode("utf-8"))
    except ET.XMLSyntaxError:
        # Fallback: just tinting via overlay will at least color something
        return _render_svg_to_png_bytes(svg_path, pixel_size)

    color_str = f"rgb({fill_rgb[0]},{fill_rgb[1]},{fill_rgb[2]})"

    def set_attrs(el: ET.Element) -> None:
        # Force stroke black
        el.set("stroke", "#000000")
        # Force fill to desired color
        el.set("fill", color_str)
        # If style attribute includes fill or stroke, we override by appending explicit attrs above
        # which generally take precedence in rendering libraries.

    def iter_all(el: ET.Element):
        yield el
        for c in el:
            yield from iter_all(c)

    # Apply to root and all children for common shape tags
    for el in iter_all(root):
        tag = el.tag
        if isinstance(tag, str):
            if tag.endswith(("svg", "g", "path", "rect", "circle", "ellipse", "polygon", "polyline", "line")):
                set_attrs(el)

    # Serialize and render
    svg_bytes = ET.tostring(root)
    return cairosvg.svg2png(bytestring=svg_bytes, output_width=pixel_size, output_height=pixel_size)


def _render_colored_layers(svg_path: Path, pixel_size: int, fill_rgb: Tuple[int, int, int]) -> Tuple[Image.Image, Image.Image]:
    """Render separate fill-only and stroke-only layers, so strokes always sit on top."""
    svg_text = svg_path.read_text(encoding="utf-8")
    try:
        root = ET.fromstring(svg_text.encode("utf-8"))
    except ET.XMLSyntaxError:
        # Fallback: single colored render and stroke from original render
        from io import BytesIO
        colored = Image.open(BytesIO(_render_colored_svg_to_png_bytes(svg_path, pixel_size, fill_rgb))).convert("RGBA")
        base = Image.open(BytesIO(_render_svg_to_png_bytes(svg_path, pixel_size))).convert("RGBA")
        # Approximate stroke as difference; but to keep simple, return colored as fill and base as stroke overlay
        return colored, base

    fill_root = deepcopy(root)
    stroke_root = deepcopy(root)

    color_str = f"rgb({fill_rgb[0]},{fill_rgb[1]},{fill_rgb[2]})"

    def iter_all(el: ET.Element):
        yield el
        for c in el:
            yield from iter_all(c)

    fillable_tags = ("path", "rect", "circle", "ellipse", "polygon")

    for el in iter_all(fill_root):
        tag = el.tag if isinstance(el.tag, str) else ""
        if tag.endswith(fillable_tags):
            el.set("fill", color_str)
            el.set("stroke", "none")
        else:
            # Avoid painting lines/polylines/groups in fill layer
            el.set("fill", "none")
            if tag.endswith(("line", "polyline")):
                el.set("stroke", "none")

    for el in iter_all(stroke_root):
        tag = el.tag if isinstance(el.tag, str) else ""
        # Stroke layer: keep only strokes
        el.set("fill", "none")
        el.set("stroke", "#000000")

    from io import BytesIO
    fill_png = cairosvg.svg2png(bytestring=ET.tostring(fill_root), output_width=pixel_size, output_height=pixel_size)
    stroke_png = cairosvg.svg2png(bytestring=ET.tostring(stroke_root), output_width=pixel_size, output_height=pixel_size)
    return Image.open(BytesIO(fill_png)).convert("RGBA"), Image.open(BytesIO(stroke_png)).convert("RGBA")

def _relative_luminance(rgb: Tuple[int, int, int]) -> float:
    r, g, b = rgb
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


_STANDARD_COLORS: List[Tuple[str, Tuple[int, int, int]]] = [
    ("red", (255, 0, 0)),
    ("orange", (255, 165, 0)),
    ("green", (0, 255, 0)),
    ("purple", (160, 32, 240)),
    ("blue", (65, 105, 225)),
    ("yellow", (255, 215, 0)),
]


def _get_font(point_size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=point_size)
    except Exception:
        try:
            return ImageFont.truetype("Arial.ttf", size=point_size)
        except Exception:
            return ImageFont.load_default()


def _draw_color_bar(canvas: Image.Image, cfg: ComposeConfig, y_start: int) -> None:
    if cfg.header_height <= 0:
        return
    draw = ImageDraw.Draw(canvas)
    font_size = max(12, int(cfg.header_height * 0.45))
    font = _get_font(font_size)
    w, _ = canvas.size
    n = len(_STANDARD_COLORS)
    cell_w = max(1, w // n)
    y0 = y_start
    y1 = min(y_start + cfg.header_height, canvas.size[1])
    for i, (name, rgb) in enumerate(_STANDARD_COLORS):
        x0 = i * cell_w
        x1 = w if i == n - 1 else (i + 1) * cell_w
        draw.rectangle([(x0, y0), (x1, y1)], fill=rgb)
        # Choose text color by luminance threshold
        text_color = (255, 255, 255) if _relative_luminance(rgb) < 128 else (0, 0, 0)
        # Center label
        bbox = draw.textbbox((0, 0), name, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        tx = x0 + (x1 - x0 - tw) // 2
        ty = y0 + (y1 - y0 - th) // 2
        draw.text((tx, ty), name, fill=text_color, font=font)


def _draw_guidance(canvas: Image.Image, cfg: ComposeConfig, top_y: int) -> None:
    if not cfg.guidance_enabled or cfg.guidance_height <= 0:
        return
    draw = ImageDraw.Draw(canvas)
    w, _ = canvas.size
    top = min(top_y, canvas.size[1])
    area_h = min(cfg.guidance_height, max(0, canvas.size[1] - top))
    font = _get_font(max(12, int(area_h * 0.45)))

    # First line: guidance text centered
    bbox1 = draw.textbbox((0, 0), cfg.guidance_text, font=font)
    tw1 = bbox1[2] - bbox1[0]
    th1 = bbox1[3] - bbox1[1]
    tx1 = max(0, (w - tw1) // 2)
    ty1 = top + max(0, (area_h // 2) - th1)
    draw.text((tx1, ty1), cfg.guidance_text, fill=(0, 0, 0), font=font)

    # Second line: dashed marker using hyphens across width, centered below
    dash_text = "- " * max(8, w // 20)
    bbox2 = draw.textbbox((0, 0), dash_text, font=font)
    tw2 = bbox2[2] - bbox2[0]
    th2 = bbox2[3] - bbox2[1]
    tx2 = max(0, (w - tw2) // 2)
    ty2 = min(canvas.size[1] - th2, ty1 + th1 + max(2, area_h // 10))
    draw.text((tx2, ty2), dash_text, fill=(0, 0, 0), font=font)


def _draw_heading(canvas: Image.Image, cfg: ComposeConfig, y_start: int) -> None:
    if not cfg.heading_enabled or cfg.heading_height <= 0:
        return
    draw = ImageDraw.Draw(canvas)
    w, _ = canvas.size
    font = _get_font(max(14, int(cfg.heading_height * 0.6)))
    bbox = draw.textbbox((0, 0), cfg.heading_text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = max(0, (w - tw) // 2)
    ty = y_start + max(0, (cfg.heading_height - th) // 2)
    draw.text((tx, ty), cfg.heading_text, fill=(0, 0, 0), font=font)


def _draw_sample_row(canvas: Image.Image, cfg: ComposeConfig, icon_names: List[str], y_start: int) -> None:
    if not cfg.sample_enabled or cfg.sample_height <= 0 or not icon_names:
        return
    draw = ImageDraw.Draw(canvas)
    w, _ = canvas.size
    row_h = cfg.sample_height
    icon_px = max(24, int(row_h * 0.6))
    label_font = _get_font(max(10, int(row_h * 0.25)))
    n = len(icon_names)
    cell_w = max(icon_px + 16, w // max(1, n))
    x = 0
    from io import BytesIO
    for idx, name in enumerate(icon_names):
        svg_file = DEFAULT_ICONS_DIR / f"{name}.svg"
        if not svg_file.exists():
            continue
        # Render filled and stroke layers
        fill_img, stroke_img = _render_colored_layers(svg_file, icon_px, cfg.sample_fill_rgb)
        # Center each icon in its cell horizontally
        cx0 = idx * cell_w
        cx1 = w if idx == n - 1 else (idx + 1) * cell_w
        icon_x = cx0 + (cx1 - cx0 - icon_px) // 2
        icon_y = y_start + max(0, (row_h - icon_px) // 2) - max(0, int(row_h * 0.1))
        canvas.alpha_composite(fill_img, dest=(icon_x, icon_y))
        canvas.alpha_composite(stroke_img, dest=(icon_x, icon_y))
        # Label below icon
        bbox = draw.textbbox((0, 0), name, font=label_font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        tx = cx0 + (cx1 - cx0 - tw) // 2
        ty = min(y_start + row_h - th, icon_y + icon_px + 2)
        draw.text((tx, ty), name, fill=(0, 0, 0), font=label_font)


def _pick_and_place_icons(
    cfg: ComposeConfig,
    seed: Optional[int] = None,
    candidate_icons: Iterable[str] | None = None,
) -> List[PlacedIcon]:
    if seed is not None:
        random.seed(seed)
    icon_names = list(candidate_icons) if candidate_icons is not None else _load_registry_icons()
    download_missing(icon_names)
    icon_names = [n for n in icon_names if (DEFAULT_ICONS_DIR / f"{n}.svg").exists()]
    random.shuffle(icon_names)
    icon_names = icon_names[: cfg.max_icons]

    placements: List[PlacedIcon] = []
    placed_boxes: list[Tuple[int, int, int, int]] = []
    for icon_name in icon_names:
        size = random.randint(cfg.min_icon_px, cfg.max_icon_px)
        y_min = (
            (cfg.heading_height if cfg.heading_enabled else 0)
            + (cfg.sample_height if cfg.sample_enabled else 0)
            + cfg.header_height
            + (cfg.guidance_height if cfg.guidance_enabled else 0)
        )
        pos = _try_place(placed_boxes, cfg.canvas_width, cfg.canvas_height, size, y_min=y_min)
        if pos is None:
            continue
        x, y = pos
        placements.append(PlacedIcon(name=icon_name, x=x, y=y, size=size))
        placed_boxes.append((x, y, x + size, y + size))
    return placements


def _render_layout(
    output_png_path: Path,
    cfg: ComposeConfig,
    placements: List[PlacedIcon],
    color_overrides: Optional[Dict[str, Tuple[int, int, int]]] = None,
) -> Path:
    canvas = Image.new("RGBA", (cfg.canvas_width, cfg.canvas_height), cfg.background_rgba)
    # draw heading, sample row, header legend and guidance banner
    y_cursor = 0
    _draw_heading(canvas, cfg, y_cursor)
    y_cursor += cfg.heading_height if cfg.heading_enabled else 0
    # sample row based on placed icons
    sample_icons = [p.name for p in placements]
    _draw_sample_row(canvas, cfg, sample_icons, y_cursor)
    y_cursor += cfg.sample_height if cfg.sample_enabled else 0
    _draw_color_bar(canvas, cfg, y_cursor)
    y_cursor += cfg.header_height
    _draw_guidance(canvas, cfg, y_cursor)

    for p in placements:
        svg_file = DEFAULT_ICONS_DIR / f"{p.name}.svg"
        if not svg_file.exists():
            continue
        png_bytes = _render_svg_to_png_bytes(svg_file, p.size)
        from io import BytesIO
        icon_img = Image.open(BytesIO(png_bytes)).convert("RGBA")

        if color_overrides and p.name in color_overrides:
            r, g, b = color_overrides[p.name]
            # Render separate fill and stroke layers to ensure strokes are visible
            fill_img, stroke_img = _render_colored_layers(svg_file, p.size, (r, g, b))
            canvas.alpha_composite(fill_img, dest=(p.x, p.y))
            canvas.alpha_composite(stroke_img, dest=(p.x, p.y))
        else:
            canvas.alpha_composite(icon_img, dest=(p.x, p.y))

    output_png_path.parent.mkdir(parents=True, exist_ok=True)
    if "A" in canvas.getbands():
        rgb = Image.new("RGB", canvas.size, (255, 255, 255))
        rgb.paste(canvas, mask=canvas.split()[3])
        rgb.save(output_png_path)
    else:
        canvas.convert("RGB").save(output_png_path)
    return output_png_path


def compose_random_grid(
    output_png_path: Path,
    config: ComposeConfig | None = None,
    seed: int | None = None,
    candidate_icons: Iterable[str] | None = None,
) -> Path:
    cfg = config or ComposeConfig()
    placements = _pick_and_place_icons(cfg, seed=seed, candidate_icons=candidate_icons)
    return _render_layout(output_png_path, cfg, placements)


# Dataset utilities
_COLOR_PALETTE: Dict[str, Tuple[int, int, int]] = {name: rgb for name, rgb in _STANDARD_COLORS}


def build_dataset(
    out_dir: Path,
    instances: int,
    config: ComposeConfig | None = None,
    seed: Optional[int] = None,
    instructions_per_comp: Optional[int] = None,
) -> Path:
    cfg = config or ComposeConfig()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    for i in range(max(1, instances)):
        seed_i = (seed + i) if seed is not None else None
        # Layout
        placements = _pick_and_place_icons(cfg, seed=seed_i)
        comp_dir = out_dir / f"comp_{i:04d}"
        comp_dir.mkdir(parents=True, exist_ok=True)

        # Base image
        base_path = comp_dir / "base.png"
        _render_layout(base_path, cfg, placements)

        # Metadata with items
        items = [asdict(p) for p in placements]

        # Instructions: choose subset or all
        num_instr = instructions_per_comp if instructions_per_comp is not None else len(placements)
        chosen = placements.copy()
        rng.shuffle(chosen)
        chosen = chosen[: max(0, min(num_instr, len(placements)))]

        instructions = []
        current_colors: Dict[str, Tuple[int, int, int]] = {}
        for j, p in enumerate(chosen):
            color_name = rng.choice(list(_COLOR_PALETTE.keys()))
            color_rgb = _COLOR_PALETTE[color_name]
            text = f"make the {p.name} {color_name} - fill only - keep the outline black"
            tgt_path = comp_dir / f"target_{j:02d}.png"
            current_colors[p.name] = color_rgb
            _render_layout(tgt_path, cfg, placements, color_overrides=dict(current_colors))
            instructions.append({
                "text": text,
                "icon": p.name,
                "color_name": color_name,
                "color_rgb": color_rgb,
                "output": str(tgt_path)
            })

        meta = {
            "config": asdict(cfg),
            "items": items,
            "base": str(base_path),
            "instructions": instructions,
        }
        (comp_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return out_dir


# Review sheet: show every icon in each standard color
def render_review_sheet(
    output_png_path: Path,
    icon_size: int = 64,
    padding: int = 8,
) -> Path:
    icons = _load_registry_icons()
    download_missing(icons)
    icons = [n for n in icons if (DEFAULT_ICONS_DIR / f"{n}.svg").exists()]

    if not icons:
        # Create a tiny placeholder
        img = Image.new("RGBA", (256, 64), (255, 255, 255, 255))
        draw = ImageDraw.Draw(img)
        font = ImageFont.load_default()
        draw.text((8, 24), "No icons available", fill=(0, 0, 0), font=font)
        output_png_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(output_png_path)
        return output_png_path

    font = _get_font(max(12, int(icon_size * 0.5)))
    # Compute label column width for color names
    label_w = 0
    for name, _ in _STANDARD_COLORS:
        bbox = ImageDraw.Draw(Image.new("RGB", (1, 1))).textbbox((0, 0), name, font=font)
        label_w = max(label_w, bbox[2] - bbox[0])
    label_w += 2 * padding

    cols = len(icons)
    rows = len(_STANDARD_COLORS)
    width = label_w + padding + cols * (icon_size + padding)
    height = padding + rows * (icon_size + padding)

    sheet = Image.new("RGBA", (width, height), (255, 255, 255, 255))
    draw = ImageDraw.Draw(sheet)

    for row_idx, (color_name, rgb) in enumerate(_STANDARD_COLORS):
        y = padding + row_idx * (icon_size + padding)

        # Left label swatch and text
        swatch_h = icon_size
        swatch_w = min(label_w - 2 * padding, 48)
        swatch_x0 = padding
        swatch_y0 = y
        draw.rectangle([(swatch_x0, swatch_y0), (swatch_x0 + swatch_w, swatch_y0 + swatch_h)], fill=rgb)
        draw.text((swatch_x0 + swatch_w + 6, y + (icon_size - 10) // 2), color_name, fill=(0, 0, 0), font=font)

        for col_idx, icon_name in enumerate(icons):
            x = label_w + padding + col_idx * (icon_size + padding)
            svg_file = DEFAULT_ICONS_DIR / f"{icon_name}.svg"
            if not svg_file.exists():
                continue
            # Fill and stroke layers
            fill_img, stroke_img = _render_colored_layers(svg_file, icon_size, rgb)
            sheet.alpha_composite(fill_img, dest=(x, y))
            sheet.alpha_composite(stroke_img, dest=(x, y))

    output_png_path.parent.mkdir(parents=True, exist_ok=True)
    if "A" in sheet.getbands():
        rgb = Image.new("RGB", sheet.size, (255, 255, 255))
        rgb.paste(sheet, mask=sheet.split()[3])
        rgb.save(output_png_path)
    else:
        sheet.convert("RGB").save(output_png_path)
    return output_png_path


