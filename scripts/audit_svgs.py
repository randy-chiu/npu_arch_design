#!/usr/bin/env python3
"""Geometric SVG auditor: detects text occluded by later opaque rects, text-text overlap, and viewBox overflow."""

from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent.parent / "docs" / "assets"


def estimate_text_width(text: str, font_size: float) -> float:
    w = 0.0
    for ch in text:
        if ord(ch) > 127:
            w += font_size * 1.02
        elif ch.isupper():
            w += font_size * 0.65
        elif ch in " ilI.,:;!'|":
            w += font_size * 0.32
        else:
            w += font_size * 0.56
    return w


def parse_float(val: str | None, default: float = 0.0) -> float:
    if not val:
        return default
    m = re.match(r"[-+]?\d*\.?\d+", val.strip())
    return float(m.group(0)) if m else default


def boxes_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float], pad: float = 0.5) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return (ax1 + pad < bx2) and (ax2 - pad > bx1) and (ay1 + pad < by2) and (ay2 - pad > by1)


def audit_svg(path: Path) -> list[str]:
    issues: list[str] = []
    tree = ET.parse(path)
    root = tree.getroot()
    vb = root.attrib.get("viewBox", "0 0 1200 800").split()
    vb_w = float(vb[2]) if len(vb) == 4 else 1200.0
    vb_h = float(vb[3]) if len(vb) == 4 else 800.0

    # Walk in document paint order, skipping <defs>
    elements: list[tuple[str, tuple[float, float, float, float], str]] = []

    def walk(node: ET.Element) -> None:
        tag = node.tag.split("}")[-1]
        if tag == "defs":
            return
        if tag == "rect":
            fill = (node.attrib.get("fill") or "").strip().lower()
            fill_op = parse_float(node.attrib.get("fill-opacity"), 1.0)
            if fill != "none" and fill_op > 0.15:
                x = parse_float(node.attrib.get("x"))
                y = parse_float(node.attrib.get("y"))
                w = parse_float(node.attrib.get("width"))
                h = parse_float(node.attrib.get("height"))
                if w > 0 and h > 0:
                    elements.append(("rect", (x, y, x + w, y + h), f"rect({x:.0f},{y:.0f},{w:.0f}x{h:.0f})"))
        elif tag == "text":
            txt = "".join(node.itertext()).strip()
            if txt:
                x = parse_float(node.attrib.get("x"))
                y = parse_float(node.attrib.get("y"))
                fs = parse_float(node.attrib.get("font-size"), 12.0)
                anchor = (node.attrib.get("text-anchor") or "start").strip()
                w = estimate_text_width(txt, fs)
                if anchor == "middle":
                    x1, x2 = x - w / 2, x + w / 2
                elif anchor == "end":
                    x1, x2 = x - w, x
                else:
                    x1, x2 = x, x + w
                y1, y2 = y - fs * 0.85, y + fs * 0.20
                elements.append(("text", (x1, y1, x2, y2), txt))
        for child in node:
            walk(child)

    walk(root)

    # Check 1: text occluded by a LATER opaque rect
    for idx, (kind, tbox, tlabel) in enumerate(elements):
        if kind != "text":
            continue
        if re.match(r"^\s*(图\s*\d+[-.]\d+|Fig\.?\s*\d+[-.]\d+)", tlabel, flags=re.IGNORECASE):
            issues.append(f"[HARDCODED-FIG-NUM] '{tlabel[:36]}' embeds figure number inside SVG (keep figure numbers in Markdown captions only)")
        x1, y1, x2, y2 = tbox
        if x1 < -2 or y1 < -2 or x2 > vb_w + 4 or y2 > vb_h + 4:
            issues.append(f"[OVERFLOW] '{tlabel[:32]}' bbox=({x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f}) exceeds {vb_w:.0f}x{vb_h:.0f}")
        for j in range(idx + 1, len(elements)):
            okind, obox, olabel = elements[j]
            if okind == "rect" and boxes_overlap(tbox, obox, pad=1.0):
                issues.append(f"[OCCLUDED] '{tlabel[:32]}' covered by later {olabel}")
            elif okind == "text" and boxes_overlap(tbox, obox, pad=1.0):
                issues.append(f"[TEXT-OVERLAP] '{tlabel[:24]}' overlaps '{olabel[:24]}'")

    return issues


def dump_svg_texts(path: Path) -> list[str]:
    """Return all <text> strings in document order (for verbatim isolated-reviewer blind-read packets)."""
    tree = ET.parse(path)
    out: list[str] = []
    for node in tree.getroot().iter():
        if node.tag.split("}")[-1] == "text":
            t = "".join(node.itertext()).strip()
            if t:
                out.append(t)
    return out


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Geometric SVG auditor & raw <text> dumper.")
    parser.add_argument("paths", nargs="*", help="Optional specific SVG path(s); defaults to all docs/assets/*.svg.")
    parser.add_argument("--dump-text", action="store_true", help="Print verbatim <text> nodes in document order for reviewer packets.")
    args = parser.parse_args()

    svgs = [Path(p) for p in args.paths] if args.paths else sorted(ASSETS_DIR.glob("*.svg"))
    total_issues = 0
    for svg in svgs:
        issues = audit_svg(svg)
        if issues:
            print(f"FAIL {svg.name}: {len(issues)} issue(s)")
            for iss in issues:
                print(f"  - {iss}")
            total_issues += len(issues)
        else:
            print(f"PASS {svg.name}: 0 occlusions, 0 text overlaps, 0 overflows")
        if args.dump_text:
            print(f"=== RAW SVG TEXTS: {svg.name} ===")
            for idx, t in enumerate(dump_svg_texts(svg), 1):
                print(f"  [{idx:02d}] {t}")
    return 1 if total_issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
