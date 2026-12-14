#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow>=10.0"]
# ///
"""Day-update card for subsecond (one card per shipped update): hardware big, per area "from -> to tok/s" with the
gain, three one-line changes with where the idea came from, and a pointer to the full report.
  render_update.py [--data update_v015.json] [--out update_v015.png]"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from render_cards import BG, GRAY, GRAY_LIGHT, MINT, RULE, WHITE, FontBank, draw_mixed_text, measure_text

PUBLISH_DIR = Path(__file__).resolve().parent
S = 2  # supersample
W, H = 1080, 1350


def render(d: dict, out: Path) -> None:
    fonts = FontBank()
    img = Image.new("RGBA", (W * S, H * S), BG)
    dr = ImageDraw.Draw(img)
    f = lambda w, sz: fonts.get(w, sz * S)
    px = 70 * S
    right = W * S - px

    def text(x, y, s, w, sz, fill, anchor="ls"):
        draw_mixed_text(dr, x, y, s, fonts, w, sz * S, fill, anchor=anchor)

    def rule(y):
        dr.line([(px, y * S), (right, y * S)], fill=RULE, width=2 * S)

    # brand row
    dr.text((px, 88 * S), d["brand_left"], font=f("bold", 32), fill=WHITE, anchor="ls")
    dr.text((right, 88 * S), d["brand_right"], font=f("regular", 32), fill=GRAY, anchor="rs")

    # hero: hardware
    dr.text((px - 4 * S, 228 * S), d["hardware"], font=f("bold", 104), fill=WHITE, anchor="ls")
    dr.text((px, 290 * S), d["subtitle"], font=f("regular", 34), fill=GRAY_LIGHT, anchor="ls")
    rule(340)

    # areas: label, from -> to (tok/s), gain of this update, gain since day 1
    x0, col_u = 390 * S, 806 * S
    y = 340 + 52
    dr.text((x0, y * S), d.get("col_speed", "tok/s"), font=f("regular", 30), fill=GRAY, anchor="ls")
    dr.text((col_u, y * S), d.get("col_update", "update"), font=f("regular", 30), fill=GRAY, anchor="rs")
    dr.text((right, y * S), d.get("col_total", "total"), font=f("regular", 30), fill=GRAY, anchor="rs")
    for a in d["areas"]:
        y += 96
        dr.text((px, (y - 36) * S), a["label"], font=f("regular", 36), fill=GRAY_LIGHT, anchor="ls")
        dr.text((px, (y + 8) * S), a.get("sub", ""), font=f("regular", 30), fill=GRAY, anchor="ls")
        frm, to = str(a["from"]), str(a["to"])
        text(x0, y * S, frm, "regular", 52, GRAY_LIGHT)
        x1 = x0 + measure_text(fonts, "regular", 52 * S, frm) + 14 * S
        text(x1, y * S, "→", "regular", 44, GRAY)
        x2 = x1 + measure_text(fonts, "regular", 44 * S, "→") + 14 * S
        dr.text((x2, y * S), to, font=f("bold", 52), fill=WHITE, anchor="ls")
        dr.text((col_u, y * S), a["gain"], font=f("bold", 44), fill=MINT, anchor="rs")
        dr.text((right, y * S), a["total"], font=f("bold", 44), fill=WHITE, anchor="rs")
        y += 26
        rule(y)

    # what changed
    y += 70
    dr.text((px, y * S), d["changes_title"], font=f("bold", 38), fill=WHITE, anchor="ls")
    for c in d["changes"]:
        y += 58
        dr.text((px, y * S), c["what"], font=f("regular", 36), fill=WHITE, anchor="ls")
        dr.text((right, y * S), c["from"], font=f("regular", 30), fill=GRAY, anchor="rs")
    y += 66
    dr.text((px, y * S), d["note"], font=f("regular", 34), fill=MINT, anchor="ls")

    # optional footer (the day-report link is posted separately, not on the card)
    if d.get("footer"):
        rule(H - 120)
        text(px, (H - 62) * S, d["footer"], "regular", 34, GRAY_LIGHT)

    img.resize((W, H), Image.Resampling.LANCZOS).save(out, format="PNG")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=PUBLISH_DIR / "update_v015.json")
    ap.add_argument("--out", type=Path, default=PUBLISH_DIR / "update_v015.png")
    a = ap.parse_args()
    render(json.loads(a.data.read_text()), a.out)
    print(f"Wrote {a.out}")


if __name__ == "__main__":
    main()
