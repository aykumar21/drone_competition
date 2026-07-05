#!/usr/bin/env python3
"""Trim a DJI .SRT sidecar to match a clipped video duration.

Keeps subtitle blocks whose start time is strictly before *duration_sec*,
then renumbers entries from 1.

Example::

    python3 scripts/trim_srt.py uploads/DJI_0034.SRT uploads/DJI_0034_30s.srt --duration 30
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path


def _parse_ts(ts: str) -> float:
    """Convert ``HH:MM:SS,mmm`` to seconds."""
    hh, mm, rest = ts.strip().split(":")
    ss, ms = rest.split(",")
    return int(hh) * 3600 + int(mm) * 60 + int(ss) + int(ms) / 1000.0


def trim_srt(text: str, duration_sec: float) -> str:
    blocks = re.split(r"\n\s*\n", text.replace("\r\n", "\n").strip())
    kept: list[str] = []
    for block in blocks:
        lines = block.strip().splitlines()
        if len(lines) < 2:
            continue
        time_line = lines[1] if re.match(r"^\d+$", lines[0].strip()) else lines[0]
        m = re.match(
            r"(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})",
            time_line.strip(),
        )
        if not m:
            continue
        if _parse_ts(m.group(1)) >= duration_sec:
            break
        kept.append(block.strip())
    out_blocks = []
    for i, block in enumerate(kept, start=1):
        lines = block.splitlines()
        if re.match(r"^\d+$", lines[0].strip()):
            lines[0] = str(i)
        else:
            lines.insert(0, str(i))
        out_blocks.append("\n".join(lines))
    return "\n\n".join(out_blocks) + ("\n" if out_blocks else "")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path, help="source .SRT (full flight)")
    ap.add_argument("output", type=Path, help="trimmed .SRT output path")
    ap.add_argument("--duration", type=float, default=30.0,
                    help="keep blocks with start time < this many seconds")
    args = ap.parse_args()
    if not args.input.is_file():
        raise SystemExit(f"input not found: {args.input}")
    text = args.input.read_text(encoding="utf-8", errors="ignore")
    trimmed = trim_srt(text, args.duration)
    if not trimmed.strip():
        raise SystemExit("no subtitle blocks kept — check duration / file format")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(trimmed, encoding="utf-8")
    n = len(re.findall(r"^\d+\s*$", trimmed, re.M))
    print(f"Wrote {args.output} ({n} blocks, < {args.duration}s)")


if __name__ == "__main__":
    main()
