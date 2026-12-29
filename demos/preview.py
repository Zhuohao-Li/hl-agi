"""Render one synchronized comparison for GitHub from the offline replay data."""

import json
from math import hypot

from .export import OUTPUT

STEP = 20
SEED = "5"


def panel(run, offset, color):
    frames = run["frames"][: STEP + 1]
    _, x, y, tx, ty, gx, gy = frames[-1]
    distance = 100 * hypot(tx - gx, ty - gy)
    trace = " ".join(f"{f[3] * 470:.2f},{-f[4] * 470:.2f}" for f in frames)
    return f"""<g transform="translate({offset} 0)" fill="{color}">
      <text x="24" y="39" font-size="23" font-weight="bold">{run["name"]}</text>
      <text x="24" y="66" font-size="14" fill="#536c65">指尖距目标</text>
      <text x="24" y="97" font-size="24" font-weight="bold">{distance:.2f} cm</text>
      <g transform="translate(305 116)" stroke="{color}">
        <circle r="99" fill="none" stroke="#bdcfc9" stroke-dasharray="3 5"/>
        <polyline points="{trace}" stroke-width="2" fill="none" opacity=".55"/>
        <path d="M{tx * 470:.2f} {-ty * 470:.2f} L{gx * 470:.2f} {-gy * 470:.2f}"
          stroke="#c23f49" stroke-dasharray="4 4"/>
        <path d="M0 0 L{x * 470:.2f} {-y * 470:.2f} L{tx * 470:.2f} {-ty * 470:.2f}"
          stroke-width="10" fill="none" stroke-linejoin="round"/>
        <circle r="9" fill="#1b302f" stroke="none"/>
        <circle cx="{x * 470:.2f}" cy="{-y * 470:.2f}" r="7" fill="white" stroke-width="4"/>
        <circle cx="{tx * 470:.2f}" cy="{-ty * 470:.2f}" r="5" stroke="white" stroke-width="2"/>
        <circle cx="{gx * 470:.2f}" cy="{-gy * 470:.2f}" r="10" fill="none" stroke="#c23f49" stroke-width="2"/>
      </g>
    </g>"""


def render():
    data = json.loads(OUTPUT.read_text().removeprefix("const TRACES = ").removesuffix(";\n"))
    before, after = data["reacher"]["seeds"][SEED]
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 240" width="900" height="240">
  <title>Reacher-v5 · 开发种子 {SEED} · 第 {STEP} 步</title>
  <rect width="900" height="240" fill="#f4f7f5" rx="16"/>
  <path d="M450 18V222" stroke="#cbd9d5"/>
  <g font-family="system-ui, sans-serif">
    {panel(before, 0, "#ad4d21")}
    {panel(after, 450, "#00766a")}
  </g>
</svg>
"""


if __name__ == "__main__":
    OUTPUT.with_name("preview.svg").write_text(render(), encoding="utf-8")
