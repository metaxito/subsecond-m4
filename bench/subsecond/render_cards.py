#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow>=10.0"]
# ///
"""Reproducible generator for subsecond v1 (v015) visual cards.

Reads /Users/maxitomini/hq/subsecond/ship/publish/v1_data.json if present,
deep-merging any overrides onto built-in v014 defaults, and outputs:
  - speed_card_v9.png (1080x1620)    (v014: speed_card_v8.png)
  - speed_story_v6.png (1080x1350)   (v014: speed_story_v5.png)
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

PUBLISH_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PUBLISH_DIR / "v1_data.json"

# Palette matched to subsecond visual identity
BG = (0, 0, 0, 255)
WHITE = (234, 238, 238, 255)
MINT = (60, 250, 189, 255)
GRAY_LIGHT = (172, 178, 181, 255)
GRAY = (129, 135, 137, 255)
RULE = (34, 38, 39, 255)
TRACK = (62, 68, 70, 255)
GRID = (28, 32, 34, 255)

SUPERSAMPLE = 4

DEFAULT_DATA: dict[str, Any] = {
    "brand_left": "metaxito",
    "brand_right": "subsecond",
    "model": "Qwen4-35B-A3B",
    "hardware": "Mac mini M4 Pro · 64 GB",
    "hero_tok_s": "94",
    "hero_unit": "tok/s",
    "memory": {
        "title": "32–40 GB in use",
        "subtitle": "22 GB weights + 10–18 GB runtime",
    },
    "quant": {
        "title": "W4 experts · W8 dense",
        "subtitle": "DankAttn W4-g64 pack by Dankpaws",
    },
    "long_context": {
        "badge": "4× context  →  1.7× memory",
        "bars": [
            {"label": "64K", "gb": 10.7, "gb_text": "10.7 GB", "highlight": False},
            {"label": "256K", "gb": 18.0, "gb_text": "18 GB", "highlight": True},
        ],
        "footnote": "+ 22 GB weights · recall 15/15 up to 240K",
    },
    "speed_range": {
        "scale_max": 155.0,
        "start": 32.0,
        "start_label": "32",
        "typical": 94.0,
        "typical_label": "94",
        "peak": 144.5,
        "peak_label": "144.5",
        "agent_min": 84.0,
        "agent_label": "84",
        "agent_sub": "agent tasks",
        "tools_pos": 114.5,
        "tools_label": "113–116",
        "tools_sub": "tool calls",
    },
    "stats_v7": [
        {"value": "19/30", "label": "Terminal-Bench 2.1", "sub": ""},
        {"value": "0", "label": "broken", "sub": "tool calls", "sub_white": True},
        {"value": "92.1%", "label": "HumanEval+", "sub": "151/164"},
        {"value": "81.8%", "label": "GPQA-Diamond", "sub": "162/198"},
    ],
    "story": {
        "start_tok_s": "25",
        "end_tok_s": "94",
        "speedup": "2.9×",
        "headline_suffix": "faster",
        "subtitle": "Qwen4-35B-A3B · Mac mini M4 Pro · 64 GB",
        "version_label": "v014",
        "milestones": [
            {"name": "B0", "hours": "0h", "tok_s": 25.0, "label": "25", "highlight": False},
            {"name": "r025", "hours": "2h", "tok_s": 66.0, "label": "66", "highlight": False},
            {"name": "q003", "hours": "10h", "tok_s": 72.0, "label": "72", "highlight": False},
            {"name": "v003", "hours": "18h", "tok_s": 82.0, "label": "82", "highlight": False},
            {"name": "v008", "hours": "20h", "tok_s": 89.0, "label": "89", "highlight": False},
            {"name": "v009/v014", "hours": "23–38h", "tok_s": 94.0, "label": "94 tok/s", "highlight": True},
        ],
        "stats": [
            {"value": "19/30", "label": "Terminal-Bench 2.1"},
            {"value": "84", "label": "agent tok/s"},
            {"value": "92.1%", "label": "HumanEval+", "sub": "151 of 164"},
            {"value": "81.8%", "label": "GPQA-Diamond", "sub": "162 of 198"},
        ],
    },
}


def deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override keys into a deep copy of base."""
    out = copy.deepcopy(base)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _from_canonical_v1_json(raw: dict[str, Any]) -> dict[str, Any]:
    """Map canonical v1_data.json (schema_version 1.0) into card rendering data."""
    out = copy.deepcopy(DEFAULT_DATA)
    if "project" in raw:
        out["brand_right"] = str(raw["project"])

    hw = raw.get("hardware", {})
    if isinstance(hw, dict):
        mem_gib = hw.get("unified_memory_gib")
        soc = str(hw.get("soc", "Apple M4 Pro")).replace("Apple ", "")
        if mem_gib:
            out["hardware"] = f"Mac mini {soc} · {mem_gib} GB"

    tm = raw.get("target_model", {})
    if isinstance(tm, dict):
        if tm.get("model_id"):
            out["model"] = str(tm["model_id"])
        q = tm.get("quantization", {})
        if isinstance(q, dict) and q.get("mapped_weights_gb"):
            w_gb = round(float(q["mapped_weights_gb"]))
            out["memory"]["subtitle"] = f"{w_gb} GB weights + 10–18 GB runtime"

    bm = raw.get("benchmarks", {})
    if isinstance(bm, dict):
        lc = bm.get("long_context_256k", {})
        if isinstance(lc, dict):
            ma = lc.get("memory_accounting", {})
            c64 = ma.get("cap_65536", {})
            c256 = ma.get("cap_262144", {})
            gb64 = round(float(c64.get("peak_60k_prompt_gib", 10.7)), 1)
            gb256 = round(float(c256.get("peak_240k_gib", 18.0)))
            sn = lc.get("single_needle_32k_to_240k", {})
            passed = sn.get("passed", 15)
            total = sn.get("total", 15)
            w_gb = round(float(c256.get("mapped_weights_gb", 21.7)))
            out["long_context"]["bars"] = [
                {"label": "64K", "gb": gb64, "gb_text": f"{gb64:.1f} GB", "highlight": False},
                {"label": "256K", "gb": float(gb256), "gb_text": f"{gb256} GB", "highlight": True},
            ]
            out["long_context"]["footnote"] = f"+ {w_gb} GB weights · recall {passed}/{total} up to 240K"

        tb = bm.get("terminal_bench_2_1", {})
        tb_q = tb.get("qwen4_v013", {}) if isinstance(tb, dict) else {}
        tb_pass = tb_q.get("passed", 19)
        tb_tot = tb_q.get("total", 30)
        agent_tok = round(float(tb_q.get("server_decode_tok_s", 83.8)))

        tc = bm.get("tool_calling", {})
        tc_p = tc.get("probe_50_requests", {}) if isinstance(tc, dict) else {}
        malformed = tc_p.get("malformed_tool_calls", 0)
        tc_dec = tc_p.get("decode_tok_s", {})
        if isinstance(tc_dec, dict) and "messages_tool_named" in tc_dec and "chat_tools_required" in tc_dec:
            t_lo = int(float(tc_dec["messages_tool_named"]))
            t_hi = int(float(tc_dec["chat_tools_required"]))
            out["speed_range"]["tools_label"] = f"{t_lo}–{t_hi}"
            out["speed_range"]["tools_pos"] = (t_lo + t_hi) / 2.0

        he = bm.get("humaneval_plus", {})
        he_on = he.get("thinking_on_v014", {}) if isinstance(he, dict) else {}
        he_off = he.get("thinking_off_v008_v009", {}) if isinstance(he, dict) else {}
        he_pass = he_on.get("pass", 151)
        he_tot = he_on.get("total", 164)
        he_pct = float(he_on.get("pass_pct", 92.07))
        he_sub_card, he_sub_story = f"{he_pass}/{he_tot}", f"{he_pass} of {he_tot}"
        he_qs = he.get("qwen_sampling_32k_3seeds", {}) if isinstance(he, dict) else {}
        if he_qs.get("pass_pct_mean"):  # Qwen card sampling, mean of 3 seeds
            he_pct = float(he_qs["pass_pct_mean"])
            n = len(he_qs.get("pass_per_seed", []))
            he_sub_card = he_sub_story = f"mean of {n} runs"
        he_off15 = he.get("thinking_off_v015", {}) if isinstance(he, dict) else {}
        peak_src = he_off15.get("decode_tok_s") or he_off.get("v009_decode_tok_s")
        if peak_src:
            peak = round(float(peak_src), 1)
            out["speed_range"]["peak"] = peak
            out["speed_range"]["peak_label"] = f"{peak:.1f}"

        gpqa = bm.get("gpqa_diamond", {})
        gp_fc = gpqa.get("v014_8k_force_close", {}) if isinstance(gpqa, dict) else {}
        gp_pass = gp_fc.get("correct", 162)
        gp_tot = gp_fc.get("total", 198)
        gp_pct = float(gp_fc.get("accuracy_pct", 81.82))
        gp_sub_card, gp_sub_story = f"{gp_pass}/{gp_tot}", f"{gp_pass} of {gp_tot}"
        gp_qs = gpqa.get("v014_qwen_sampling_32k", {}) if isinstance(gpqa, dict) else {}
        if gp_qs.get("accuracy_pct"):  # Qwen card sampling; compare with the card's own value
            gp_pct = float(gp_qs["accuracy_pct"])
            ref = gp_qs.get("model_card_reference_pct")
            gp_sub_card = gp_sub_story = f"Qwen card {ref}" if ref else f"{gp_qs['correct']} of {gp_qs['total']}"

        out["speed_range"]["agent_min"] = float(agent_tok)
        out["speed_range"]["agent_label"] = str(agent_tok)

        out["stats_v7"] = [
            {"value": f"{tb_pass}/{tb_tot}", "label": "Terminal-Bench 2.1"},
            {"value": str(malformed), "label": "broken tool calls"},
            {"value": f"{he_pct:.1f}%", "label": "HumanEval+"},
            {"value": f"{gp_pct:.1f}%", "label": "GPQA-Diamond"},
        ]
        out["story"]["stats"] = [  # no competitor comparisons on the cards
            {"value": f"{tb_pass}/{tb_tot}", "label": "Terminal-Bench 2.1"},
            {"value": str(agent_tok), "label": "agent tok/s"},
            {"value": f"{he_pct:.1f}%", "label": "HumanEval+"},
            {"value": f"{gp_pct:.1f}%", "label": "GPQA-Diamond"},
        ]

    # Progression milestones from v1_data.json if present
    prog = raw.get("progression", [])
    if isinstance(prog, list) and prog:
        by_stage = {str(item.get("stage", "")): item for item in prog if isinstance(item, dict)}
        b0 = by_stage.get("B0 (r000)")
        r025 = by_stage.get("r025")
        q003 = by_stage.get("q003")
        v008 = by_stage.get("v008")
        if b0 and b0.get("tok_s_2k"):
            v = round(float(b0["tok_s_2k"]))
            out["story"]["milestones"][0]["tok_s"] = float(v)
            out["story"]["milestones"][0]["label"] = str(v)
            out["story"]["start_tok_s"] = str(v)
        if r025 and r025.get("tok_s_2k"):
            v = round(float(r025["tok_s_2k"]))
            out["story"]["milestones"][1]["tok_s"] = float(v)
            out["story"]["milestones"][1]["label"] = str(v)
        if q003 and q003.get("tok_s_8k"):
            v = round(float(q003["tok_s_8k"]))
            out["story"]["milestones"][2]["tok_s"] = float(v)
            out["story"]["milestones"][2]["label"] = str(v)
        if v008:
            if v008.get("tok_s_2k"):
                v = round(float(v008["tok_s_2k"]))
                out["story"]["milestones"][4]["tok_s"] = float(v)
                out["story"]["milestones"][4]["label"] = str(v)

    return out


def _with_speedup(out: dict[str, Any]) -> dict[str, Any]:
    """Story "N× faster" = headline end / start tok/s (not a ruler scalar)."""
    st = out["story"]
    st["speedup"] = f"{float(st['end_tok_s']) / float(st['start_tok_s']):.1f}×"
    return out


def load_data(data_path: Path) -> dict[str, Any]:
    """Load data from JSON if present, supporting both canonical v1_data.json and card overrides."""
    if data_path.exists():
        with data_path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        if isinstance(raw, dict):
            if "schema_version" in raw or "benchmarks" in raw:
                out = _from_canonical_v1_json(raw)
                if isinstance(raw.get("card_overrides"), dict):
                    out = deep_merge(out, raw["card_overrides"])
                return _with_speedup(out)
            return _with_speedup(deep_merge(DEFAULT_DATA, raw))
    return _with_speedup(copy.deepcopy(DEFAULT_DATA))


class FontBank:
    """Cached font loader preferring macOS Helvetica Neue, falling back to SFNS."""

    _HN_PATH = "/System/Library/Fonts/HelveticaNeue.ttc"
    _SF_PATH = "/System/Library/Fonts/SFNS.ttf"
    _HN_INDEX = {"regular": 0, "bold": 1, "medium": 10, "light": 7}
    _SF_VAR = {"regular": "Regular", "medium": "Medium", "bold": "Bold", "light": "Light"}

    def __init__(self) -> None:
        self._cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}

    def get(self, weight: str, size: int) -> ImageFont.FreeTypeFont:
        key = (weight, size)
        if key in self._cache:
            return self._cache[key]

        if Path(self._HN_PATH).exists():
            idx = self._HN_INDEX.get(weight, 0)
            font = ImageFont.truetype(self._HN_PATH, size=size, index=idx)
        elif Path(self._SF_PATH).exists():
            font = ImageFont.truetype(self._SF_PATH, size=size)
            font.set_variation_by_name(self._SF_VAR.get(weight, "Regular"))
        else:
            font = ImageFont.load_default(size=size)

        self._cache[key] = font
        return font

    def get_sf(self, weight: str, size: int) -> ImageFont.FreeTypeFont:
        key = (f"sf_{weight}", size)
        if key in self._cache:
            return self._cache[key]
        if Path(self._SF_PATH).exists():
            font = ImageFont.truetype(self._SF_PATH, size=size)
            font.set_variation_by_name(self._SF_VAR.get(weight, "Regular"))
        else:
            font = self.get(weight, size)
        self._cache[key] = font
        return font


def _split_runs(text: str) -> list[tuple[str, bool]]:
    """Split text into runs, flagging glyphs absent from Helvetica Neue (e.g. '→')."""
    if "→" not in text:
        return [(text, False)]
    runs: list[tuple[str, bool]] = []
    buf: list[str] = []
    for ch in text:
        if ch == "→":
            if buf:
                runs.append(("".join(buf), False))
                buf.clear()
            runs.append((ch, True))
        else:
            buf.append(ch)
    if buf:
        runs.append(("".join(buf), False))
    return runs


def measure_text(fonts: FontBank, weight: str, size: int, text: str) -> float:
    f_main = fonts.get(weight, size)
    if "→" not in text:
        return float(f_main.getlength(text))
    f_sf = fonts.get_sf(weight, size)
    return sum(
        float((f_sf if is_sf else f_main).getlength(chunk))
        for chunk, is_sf in _split_runs(text)
    )


def draw_mixed_text(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    text: str,
    fonts: FontBank,
    weight: str,
    size: int,
    fill: tuple[int, int, int, int],
    anchor: str = "lt",
) -> None:
    f_main = fonts.get(weight, size)
    if "→" not in text:
        draw.text((x, y), text, font=f_main, fill=fill, anchor=anchor)
        return
    f_sf = fonts.get_sf(weight, size)
    cur_x = x
    for chunk, is_sf in _split_runs(text):
        font = f_sf if is_sf else f_main
        draw.text((cur_x, y), chunk, font=font, fill=fill, anchor=anchor)
        cur_x += float(font.getlength(chunk))


def text_width(font: ImageFont.FreeTypeFont, text: str) -> float:
    return float(font.getlength(text))


def draw_text_right(
    draw: ImageDraw.ImageDraw,
    x_right: float,
    y: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int, int],
    anchor: str = "la",
) -> None:
    w = text_width(font, text)
    draw.text((x_right - w, y), text, font=font, fill=fill, anchor=anchor)


def draw_text_center(
    draw: ImageDraw.ImageDraw,
    x_center: float,
    y: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int, int],
    anchor: str = "la",
) -> None:
    w = text_width(font, text)
    draw.text((x_center - w / 2.0, y), text, font=font, fill=fill, anchor=anchor)


def draw_header(
    draw: ImageDraw.ImageDraw,
    fonts: FontBank,
    width: int,
    pad_x: int,
    y: int,
    left: str,
    right: str,
) -> None:
    draw.text((pad_x, y), left, font=fonts.get("bold", 34), fill=WHITE, anchor="lt")
    draw_text_right(
        draw,
        width - pad_x,
        y + 2,
        right,
        fonts.get("regular", 31),
        GRAY,
        anchor="lt",
    )


def draw_rule(
    sdraw: ImageDraw.ImageDraw,
    pad_x: int,
    width: int,
    y: float,
    thickness: float = 2.0,
) -> None:
    s = SUPERSAMPLE
    y0 = int(round((y - thickness / 2.0) * s))
    y1 = int(round((y + thickness / 2.0) * s))
    sdraw.rectangle([pad_x * s, y0, (width - pad_x) * s, max(y0 + 1, y1)], fill=RULE)


def draw_speed_range(
    sdraw: ImageDraw.ImageDraw,
    tdraw: ImageDraw.ImageDraw,
    fonts: FontBank,
    sr: dict[str, Any],
    x_left: float,
    x_right: float,
    track_y: float,
    show_axis_ticks: bool = False,
) -> None:
    """Draw the horizontal speed range track with markers and labels."""
    s = SUPERSAMPLE
    scale_max = float(sr["scale_max"])

    def x_of(val: float) -> float:
        return x_left + (val / scale_max) * (x_right - x_left)

    x_start = x_of(float(sr["start"]))
    x_typ = x_of(float(sr["typical"]))
    x_peak = x_of(float(sr["peak"]))
    x_agent = x_of(float(sr["agent_min"]))
    x_tools = x_of(float(sr["tools_pos"]))

    # Base thin track
    ty0 = int(round((track_y - 2.0) * s))
    ty1 = int(round((track_y + 2.0) * s))
    sdraw.rounded_rectangle(
        [int(x_left * s), ty0, int(x_right * s), ty1],
        radius=2 * s,
        fill=TRACK,
    )

    # Highlighted active mint range (agent -> peak)
    my0 = int(round((track_y - 5.5) * s))
    my1 = int(round((track_y + 5.5) * s))
    sdraw.rounded_rectangle(
        [int(x_agent * s), my0, int(x_peak * s), my1],
        radius=5 * s,
        fill=MINT,
    )

    # Circle markers on track
    def circle(cx: float, cy: float, r: float, fill: tuple[int, int, int, int], outline: tuple[int, int, int, int] | None = None, width_px: float = 0.0) -> None:
        bbox = [
            int(round((cx - r) * s)),
            int(round((cy - r) * s)),
            int(round((cx + r) * s)),
            int(round((cy + r) * s)),
        ]
        sdraw.ellipse(bbox, fill=fill, outline=outline, width=int(round(width_px * s)))

    circle(x_start, track_y, 8.5, BG, outline=GRAY, width_px=3.0)
    circle(x_typ, track_y, 11.5, BG, outline=WHITE, width_px=4.0)
    circle(x_peak, track_y, 8.5, WHITE)

    # Tick lines below track for agent & tool calls
    for tx in (x_agent, x_tools):
        sdraw.rectangle(
            [
                int(round((tx - 1.5) * s)),
                int(round((track_y + 10.0) * s)),
                int(round((tx + 1.5) * s)),
                int(round((track_y + 24.0) * s)),
            ],
            fill=MINT,
        )

    # Labels above track
    f_val = fonts.get("bold", 32)
    f_sub = fonts.get("regular", 28)
    draw_text_center(tdraw, x_start, track_y - 78, sr["start_label"], f_val, GRAY, anchor="lt")
    draw_text_center(tdraw, x_start, track_y - 42, "start", f_sub, GRAY, anchor="lt")

    draw_text_center(tdraw, x_typ, track_y - 78, sr["typical_label"], f_val, WHITE, anchor="lt")
    draw_text_center(tdraw, x_typ, track_y - 42, "typical", f_sub, GRAY, anchor="lt")

    draw_text_center(tdraw, x_peak, track_y - 78, sr["peak_label"], f_val, WHITE, anchor="lt")
    draw_text_center(tdraw, x_peak, track_y - 42, "peak", f_sub, GRAY, anchor="lt")

    # Labels below track
    f_mint = fonts.get("bold", 33)
    f_gsub = fonts.get("regular", 28)
    draw_text_center(tdraw, x_agent, track_y + 34, sr["agent_label"], f_mint, MINT, anchor="lt")
    draw_text_center(tdraw, x_agent, track_y + 74, sr["agent_sub"], f_gsub, GRAY, anchor="lt")

    draw_text_center(tdraw, x_tools, track_y + 34, sr["tools_label"], f_mint, MINT, anchor="lt")
    draw_text_center(tdraw, x_tools, track_y + 74, sr["tools_sub"], f_gsub, GRAY, anchor="lt")

    if show_axis_ticks:
        f_tick = fonts.get("regular", 28)
        for v in (0, 50, 100, 150):
            vx = x_of(float(v))
            sdraw.rectangle(
                [
                    int(round((vx - 1.0) * s)),
                    int(round((track_y + 4.0) * s)),
                    int(round((vx + 1.0) * s)),
                    int(round((track_y + 11.0) * s)),
                ],
                fill=TRACK,
            )
            if v in (0, 150):
                draw_text_center(tdraw, vx, track_y + 16, str(v), f_tick, GRAY, anchor="lt")


def draw_bottom_stats_4col(
    tdraw: ImageDraw.ImageDraw,
    fonts: FontBank,
    stats: list[dict[str, Any]],
    x_left: int,
    x_right: int,
    y_top: int,
) -> None:
    """Render 4 bottom stat columns with computed non-overlapping horizontal placement."""
    f_val = fonts.get("bold", 44)
    f_lbl = fonts.get("regular", 28)
    f_sub = fonts.get("regular", 28)

    col_widths: list[float] = []
    for item in stats:
        w = max(
            text_width(f_val, item["value"]),
            text_width(f_lbl, item["label"]),
            text_width(f_sub, item.get("sub", "")) if item.get("sub") else 0.0,
        )
        col_widths.append(w)

    total_span = float(x_right - x_left)
    total_cols = sum(col_widths)
    gap = max(24.0, (total_span - total_cols) / max(1, len(stats) - 1))

    # If tight, scale gap cleanly while keeping left-aligned start
    cur_x = float(x_left)
    for idx, item in enumerate(stats):
        tdraw.text((cur_x, y_top), item["value"], font=f_val, fill=WHITE, anchor="lt")
        tdraw.text((cur_x, y_top + 64), item["label"], font=f_lbl, fill=WHITE, anchor="lt")
        sub = item.get("sub", "")
        if sub:
            sub_fill = WHITE if item.get("sub_white") else GRAY
            tdraw.text((cur_x, y_top + 96), sub, font=f_sub, fill=sub_fill, anchor="lt")
        cur_x += col_widths[idx] + gap


def render_speed_card_v7(data: dict[str, Any], fonts: FontBank, out_path: Path) -> None:
    """Render speed_card_v7.png (1080x1620)."""
    width, height = 1080, 1620
    pad_x = 70
    col_right_x = 328

    shapes = Image.new("RGBA", (width * SUPERSAMPLE, height * SUPERSAMPLE), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shapes)

    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    tdraw = ImageDraw.Draw(canvas)

    # Header
    draw_header(tdraw, fonts, width, pad_x, 62, data["brand_left"], data["brand_right"])

    # Hero
    tdraw.text((pad_x, 154), data["model"], font=fonts.get("bold", 52), fill=WHITE, anchor="lt")
    f_hero_num = fonts.get("bold", 190)
    f_hero_unit = fonts.get("medium", 54)
    hero_y_baseline = 368
    tdraw.text((pad_x - 6, hero_y_baseline), data["hero_tok_s"], font=f_hero_num, fill=MINT, anchor="ls")
    num_w = text_width(f_hero_num, data["hero_tok_s"])
    tdraw.text((pad_x + num_w + 26, hero_y_baseline), data["hero_unit"], font=f_hero_unit, fill=WHITE, anchor="ls")
    tdraw.text((pad_x, 408), data["hardware"], font=fonts.get("bold", 50), fill=WHITE, anchor="lt")

    # Memory
    draw_rule(sdraw, pad_x, width, 502)
    tdraw.text((pad_x, 536), "Memory", font=fonts.get("regular", 32), fill=GRAY, anchor="lt")
    tdraw.text((col_right_x, 534), data["memory"]["title"], font=fonts.get("medium", 36), fill=WHITE, anchor="lt")
    tdraw.text((col_right_x, 582), data["memory"]["subtitle"], font=fonts.get("regular", 30), fill=GRAY, anchor="lt")

    # Quant
    draw_rule(sdraw, pad_x, width, 646)
    tdraw.text((pad_x, 678), "Quant", font=fonts.get("regular", 32), fill=GRAY, anchor="lt")
    tdraw.text((col_right_x, 676), data["quant"]["title"], font=fonts.get("medium", 36), fill=WHITE, anchor="lt")
    tdraw.text((col_right_x, 724), data["quant"]["subtitle"], font=fonts.get("regular", 30), fill=GRAY, anchor="lt")

    # Long context
    draw_rule(sdraw, pad_x, width, 788)
    tdraw.text((pad_x, 822), "Long context", font=fonts.get("medium", 34), fill=WHITE, anchor="lt")
    badge_text = data["long_context"]["badge"]
    badge_w = measure_text(fonts, "bold", 33, badge_text)
    draw_mixed_text(
        tdraw,
        width - pad_x - badge_w,
        823,
        badge_text,
        fonts,
        "bold",
        33,
        MINT,
        anchor="lt",
    )

    bars = data["long_context"]["bars"]
    max_gb = max(float(b["gb"]) for b in bars)
    max_bar_w = 560.0
    bar_h = 28.0
    bar_ys = [888, 956]
    f_ctx_lbl = fonts.get("bold", 34)
    f_ctx_gb = fonts.get("medium", 32)
    s = SUPERSAMPLE
    for idx, bar in enumerate(bars):
        by = bar_ys[idx]
        tdraw.text((pad_x, by - 2), bar["label"], font=f_ctx_lbl, fill=WHITE, anchor="lt")
        bw = max_bar_w * (float(bar["gb"]) / max_gb)
        fill = MINT if bar.get("highlight") else GRAY_LIGHT
        sdraw.rectangle(
            [
                int(col_right_x * s),
                int((by + 4) * s),
                int((col_right_x + bw) * s),
                int((by + 4 + bar_h) * s),
            ],
            fill=fill,
        )
        tdraw.text((col_right_x + bw + 20, by), bar["gb_text"], font=f_ctx_gb, fill=WHITE, anchor="lt")

    tdraw.text((pad_x, 1020), data["long_context"]["footnote"], font=fonts.get("regular", 30), fill=GRAY, anchor="lt")

    # Speed range
    draw_rule(sdraw, pad_x, width, 1084)
    tdraw.text((pad_x, 1116), "Speed range", font=fonts.get("medium", 34), fill=WHITE, anchor="lt")
    draw_speed_range(sdraw, tdraw, fonts, data["speed_range"], x_left=76, x_right=1004, track_y=1246)

    # Bottom stats
    draw_rule(sdraw, pad_x, width, 1384)
    draw_bottom_stats_4col(tdraw, fonts, data["stats_v7"], x_left=pad_x, x_right=width - pad_x, y_top=1420)

    # Composite supersampled shapes beneath text
    shapes_down = shapes.resize((width, height), Image.Resampling.LANCZOS)
    out = Image.alpha_composite(Image.new("RGBA", (width, height), BG), shapes_down)
    out = Image.alpha_composite(out, canvas_text_only(canvas))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path, format="PNG")


def canvas_text_only(canvas: Image.Image) -> Image.Image:
    """Return canvas RGBA as-is (transparent background with crisp anti-aliased text)."""
    return canvas


def monotone_cubic_samples(xs: list[float], ys: list[float], samples_per_seg: int = 32) -> list[tuple[float, float]]:
    """Fritsch-Carlson monotone cubic interpolation in pure Python."""
    n = len(xs)
    if n < 2:
        return list(zip(xs, ys))

    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    delta = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]

    m = [0.0] * n
    m[0] = delta[0]
    m[-1] = delta[-1]
    for i in range(1, n - 1):
        if delta[i - 1] * delta[i] <= 0.0:
            m[i] = 0.0
        else:
            w1 = 2.0 * h[i] + h[i - 1]
            w2 = h[i] + 2.0 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i])

    # Clamp tangents to prevent overshoot
    for i in range(n - 1):
        if abs(delta[i]) < 1e-9:
            m[i] = 0.0
            m[i + 1] = 0.0
        else:
            alpha = m[i] / delta[i]
            beta = m[i + 1] / delta[i]
            s = alpha * alpha + beta * beta
            if s > 9.0:
                tau = 3.0 / (s**0.5)
                m[i] = tau * alpha * delta[i]
                m[i + 1] = tau * beta * delta[i]

    pts: list[tuple[float, float]] = []
    for i in range(n - 1):
        for step in range(samples_per_seg):
            t = step / samples_per_seg
            t2 = t * t
            t3 = t2 * t
            h00 = 2 * t3 - 3 * t2 + 1
            h10 = t3 - 2 * t2 + t
            h01 = -2 * t3 + 3 * t2
            h11 = t3 - t2
            x = xs[i] + t * h[i]
            y = h00 * ys[i] + h10 * h[i] * m[i] + h01 * ys[i + 1] + h11 * h[i] * m[i + 1]
            pts.append((x, y))
    pts.append((xs[-1], ys[-1]))
    return pts


def render_speed_story_v3(data: dict[str, Any], fonts: FontBank, out_path: Path) -> None:
    """Render speed_story_v3.png (1080x1350)."""
    width, height = 1080, 1350
    pad_x = 70
    story = data["story"]
    s = SUPERSAMPLE

    shapes = Image.new("RGBA", (width * s, height * s), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shapes)

    text_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    tdraw = ImageDraw.Draw(text_layer)

    # Header
    draw_header(tdraw, fonts, width, pad_x, 62, data["brand_left"], data["brand_right"])

    # Hero headline: 25 -> 94 tok/s | 2.9x faster
    f_big = fonts.get("bold", 118)
    f_arrow = fonts.get_sf("medium", 92)
    f_unit = fonts.get("medium", 38)
    y_hero_base = 242
    x_cur = float(pad_x - 4)
    start_str = story["start_tok_s"]
    end_str = story["end_tok_s"]

    tdraw.text((x_cur, y_hero_base), start_str, font=f_big, fill=WHITE, anchor="ls")
    x_cur += text_width(f_big, start_str) + 26
    tdraw.text((x_cur, y_hero_base - 8), "→", font=f_arrow, fill=WHITE, anchor="ls")
    x_cur += text_width(f_arrow, "→") + 26
    tdraw.text((x_cur, y_hero_base), end_str, font=f_big, fill=MINT, anchor="ls")
    x_cur += text_width(f_big, end_str) + 20
    tdraw.text((x_cur, y_hero_base), "tok/s", font=f_unit, fill=WHITE, anchor="ls")

    f_mult = fonts.get("bold", 54)
    f_fast = fonts.get("medium", 52)
    y_sub = 274
    tdraw.text((pad_x, y_sub), story["speedup"], font=f_mult, fill=MINT, anchor="lt")
    mult_w = text_width(f_mult, story["speedup"])
    tdraw.text((pad_x + mult_w + 18, y_sub + 2), story["headline_suffix"], font=f_fast, fill=WHITE, anchor="lt")
    tdraw.text((pad_x, 344), story["subtitle"], font=fonts.get("regular", 30), fill=GRAY, anchor="lt")

    # Progression Chart
    chart_x0 = 152.0
    chart_x1 = 944.0
    chart_y0 = 456.0  # top (y = 105 tok/s)
    chart_y1 = 768.0  # bottom (y = 0 tok/s)
    y_max = 108.0

    def map_y(tok_s: float) -> float:
        return chart_y1 - (tok_s / y_max) * (chart_y1 - chart_y0)

    # Y-axis title and gridlines
    tdraw.text((pad_x, 404), "tok/s", font=fonts.get("regular", 28), fill=GRAY, anchor="lt")
    f_yax = fonts.get("regular", 28)
    for tick in (0, 25, 50, 75, 100):
        gy = map_y(float(tick))
        line_col = TRACK if tick == 0 else GRID
        sdraw.rectangle(
            [int((chart_x0 - 24) * s), int((gy - 1) * s), int((chart_x1 + 26) * s), int((gy + 1) * s)],
            fill=line_col,
        )
        draw_text_right(tdraw, chart_x0 - 40, gy - 13, str(tick), f_yax, GRAY, anchor="lt")

    milestones = story["milestones"]
    n_ms = len(milestones)
    xs = [chart_x0 + (chart_x1 - chart_x0) * (i / max(1, n_ms - 1)) for i in range(n_ms)]
    ys = [map_y(float(m["tok_s"])) for m in milestones]

    # Subtle vertical gradient fill under the monotone spline
    curve_pts = monotone_cubic_samples(xs, ys, samples_per_seg=36)
    grad_img = Image.new("RGBA", (width * s, height * s), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(grad_img)
    top_px = int(min(ys) * s)
    bot_px = int(chart_y1 * s)
    span_px = max(1, bot_px - top_px)
    # Build vertical alpha ramp mask inside polygon
    poly = [(int(px * s), int(py * s)) for px, py in curve_pts] + [
        (int(xs[-1] * s), bot_px),
        (int(xs[0] * s), bot_px),
    ]
    mask = Image.new("L", (width * s, height * s), 0)
    ImageDraw.Draw(mask).polygon(poly, fill=255)
    ramp = Image.new("RGBA", (1, span_px))
    ramp_px = []
    for row in range(span_px):
        t = 1.0 - (row / span_px)
        alpha = int(round(68 * (t**1.6)))
        ramp_px.append((60, 250, 189, alpha))
    ramp.putdata(ramp_px)
    ramp_full = ramp.resize((width * s, span_px), Image.Resampling.NEAREST)
    grad_img.paste(ramp_full, (0, top_px))
    grad_clipped = Image.composite(grad_img, Image.new("RGBA", (width * s, height * s), (0, 0, 0, 0)), mask)
    shapes = Image.alpha_composite(shapes, grad_clipped)
    sdraw = ImageDraw.Draw(shapes)

    # Subtle vertical guide lines from nodes to x-axis
    for mx, my in zip(xs, ys):
        y_curr = my + 14.0
        while y_curr < chart_y1 - 4.0:
            y_end = min(chart_y1 - 2.0, y_curr + 5.0)
            sdraw.rectangle(
                [int((mx - 1) * s), int(y_curr * s), int((mx + 1) * s), int(y_end * s)],
                fill=(45, 58, 54, 255),
            )
            y_curr += 11.0

    # Glow + crisp spline stroke
    s_pts = [(px * s, py * s) for px, py in curve_pts]
    sdraw.line(s_pts, fill=(60, 250, 189, 55), width=14 * s, joint="curve")
    sdraw.line(s_pts, fill=MINT, width=5 * s, joint="curve")

    # Nodes and labels
    f_pt_val = fonts.get("bold", 30)
    f_pt_name = fonts.get("medium", 28)
    f_pt_name_hi = fonts.get("bold", 28)
    for idx, (ms, mx, my) in enumerate(zip(milestones, xs, ys)):
        hi = bool(ms.get("highlight"))
        r = 11.0 if hi else 8.5
        if hi:
            # Outer mint halo
            halo_r = 18.0
            sdraw.ellipse(
                [
                    int((mx - halo_r) * s),
                    int((my - halo_r) * s),
                    int((mx + halo_r) * s),
                    int((my + halo_r) * s),
                ],
                fill=(60, 250, 189, 70),
            )
            sdraw.ellipse(
                [int((mx - r) * s), int((my - r) * s), int((mx + r) * s), int((my + r) * s)],
                fill=MINT,
                outline=WHITE,
                width=3 * s,
            )
        else:
            sdraw.ellipse(
                [int((mx - r) * s), int((my - r) * s), int((mx + r) * s), int((my + r) * s)],
                fill=BG,
                outline=MINT,
                width=4 * s,
            )

        # Value label above node
        val_col = MINT if hi else WHITE
        val_y = my - 46 if idx > 0 else my - 46
        draw_text_center(tdraw, mx, val_y, ms["label"], f_pt_val, val_col, anchor="lt")

        # Milestone name and elapsed hours below baseline
        name_col = MINT if hi else GRAY_LIGHT
        name_font = f_pt_name_hi if hi else f_pt_name
        draw_text_center(tdraw, mx, chart_y1 + 14, ms["name"], name_font, name_col, anchor="lt")
        if ms.get("hours"):
            hrs_col = MINT if hi else GRAY
            hw = measure_text(fonts, "regular", 28, ms["hours"])  # may contain "→" (not in Helvetica Neue)
            draw_mixed_text(tdraw, mx - hw / 2.0, chart_y1 + 50, ms["hours"], fonts, "regular", 28, hrs_col, anchor="lt")

    # Speed range at the shipped version
    draw_rule(sdraw, pad_x, width, 862)
    tdraw.text(
        (pad_x, 892),
        f"Speed range at {story['version_label']}",
        font=fonts.get("medium", 32),
        fill=WHITE,
        anchor="lt",
    )
    draw_speed_range(sdraw, tdraw, fonts, data["speed_range"], x_left=76, x_right=1004, track_y=1016)

    # Bottom stats row
    draw_rule(sdraw, pad_x, width, 1148)
    draw_bottom_stats_4col(tdraw, fonts, story["stats"], x_left=pad_x, x_right=width - pad_x, y_top=1182)

    shapes_down = shapes.resize((width, height), Image.Resampling.LANCZOS)
    out = Image.alpha_composite(Image.new("RGBA", (width, height), BG), shapes_down)
    out = Image.alpha_composite(out, text_layer)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path, format="PNG")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render subsecond v1 PNG cards.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Optional JSON overrides path")
    parser.add_argument("--out-dir", type=Path, default=PUBLISH_DIR, help="Output directory for PNG cards")
    args = parser.parse_args()

    data = load_data(args.data)
    fonts = FontBank()

    v7_path = args.out_dir / "speed_card_v9.png"
    story_path = args.out_dir / "speed_story_v6.png"

    render_speed_card_v7(data, fonts, v7_path)
    render_speed_story_v3(data, fonts, story_path)
    print(f"Wrote {v7_path}")
    print(f"Wrote {story_path}")


if __name__ == "__main__":
    main()
