"""The figures of the docs' compiler, architecture, language model, serving, checkpoint and performance pages.

Each is drawn by rules its page states, in a wide layout and one for a phone, and follows the theme of the
page that shows it (dew.figures). docs/assets/figures.py writes them with the rest (`CONCEPTS`), and draws
its own with `box` and `save_both`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from dew.figures import Figure

HERE = Path(__file__).resolve().parent


def box(svg: Figure, x, y, w, h, title, lines=(), accent=False):
    svg.rect(x, y, w, h, fill="accent_fill" if accent else "surface", stroke="accent" if accent else "rule")
    svg.text(x + 12, y + 23, title, size=14, mono=True, weight=600)
    for i, line in enumerate(lines):
        svg.text(x + 12, y + 45 + 19 * i, line, size=13, color="muted")


def save_both(svg: Figure, name: str, narrow: bool):
    """A figure's wide layout is <name>.svg, which notebooks embed; the site swaps in <name>-narrow.svg
    on a phone."""
    svg.save(HERE / f"{name}{'-narrow' if narrow else ''}.svg")


def elbow(svg: Figure, points: Sequence[tuple[float, float]], color="muted", width=1.25):
    """An arrow through `points`, its head at the last."""
    if len(points) > 2:
        svg.polyline(points[:-1], color=color, width=width)
    svg.arrow(*points[-2], *points[-1], color=color, width=width)


def travel(svg: Figure, points: Sequence[tuple[float, float]], start: float, end: float, color="accent"):
    """A dot that runs along `points` from `start` to `end` seconds and is gone in the held picture."""
    path = np.asarray(points, float)
    far = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
    dot = svg.circle(*path[0], 5, fill=color)
    at = [f"translate({x:.1f}px,{y:.1f}px)" for x, y in path - path[0]]
    keys = {start: {"transform": at[0], "opacity": 0}, start + 0.05: {"transform": at[0], "opacity": 1}}
    for where, share in zip(at[1:], far[1:] / far[-1], strict=True):
        keys[start + 0.05 + (end - start - 0.05) * float(share)] = {"transform": where, "opacity": 1}
    svg.animate(dot, keys | {end + 0.1: {"transform": at[-1], "opacity": 0}})


def engine_lowering_figure():
    """What one layer call becomes on each platform (docs/concepts/compiler-engine.md)."""
    label = ("From a layer to a kernel. Trainer.fit compiles a step of a plain Flax model with jax.jit. Each "
             "Dew layer call emits a rime composite: operands, attributes, traced hooks and a reference "
             "body. Stage 5, librime_xla.so inside XLA:GPU, or Stage 6, rime_cuda, builds a native kernel "
             "from the first three. On a CPU, a TPU, or where a vendor kernel is faster, XLA compiles the "
             "reference body.")
    code = ["class Block(nn.Module):", "  x = RMSNorm()(x)", "  h = Dense(d)(x)", "  y = GatedMLP(4 * d)(h)"]
    says = [("operands", "x, W"), ("attributes", "what to compute"), ("hooks", "gate, bias, norm"),
            ("reference body", "plain StableHLO")]
    ways = [("Stage 5", ["librime_xla.so in XLA:GPU", "the default on a GPU"], True),
            ("Stage 6", ["rime_cuda, one CUDA graph", "opt-in"], True),
            ("CPU, TPU", ["or a faster vendor kernel:", "XLA compiles the body"], False)]
    for narrow in (False, True):
        svg = Figure(*((360, 662) if narrow else (760, 306)), seconds=11, label=label)
        # Where the model, the composite and the three ways out sit, and how wide each is.
        (mx, my), (cx, cy), (wx, wy), wide = (((12, 30), (12, 246), (12, 482), 336) if narrow else
                                              ((16, 34), (288, 34), (554, 34), 222))
        across, tall, step = (wide, 52, 60) if narrow else (190, 81, 88)
        for x, y, lane in ((mx, my, "YOUR MODEL"), (cx, cy, "WHAT DEW EMITS"), (wx, wy, "WHAT COMPILES IT")):
            svg.text(x, y - 12, lane, size=11, weight=600, color="muted")
        svg.rect(mx, my, wide, 104)
        for k, line in enumerate(code):
            indent = 14 * line.startswith(" ")
            svg.text(mx + 12 + indent, my + 26 + 21 * k, line.strip(), size=12, mono=True)
        called = svg.rect(mx + 6, my + 53, wide - 12, 21, fill="none", stroke="accent", rx=4)
        svg.appear(called, 0.6)
        with svg.group() as traced:
            svg.arrow(mx + wide / 2, my + 104, mx + wide / 2, my + 122)
            svg.rect(mx, my + 124, wide, 40 if narrow else 60)
            svg.text(mx + 12, my + 149, "Trainer.fit", size=13, mono=True, weight=600)
            if narrow:
                svg.text(mx + 112, my + 149, "jax.jit traces the step", size=13, color="muted")
            else:
                svg.text(mx + 12, my + 169, "jax.jit traces the step", size=13, color="muted")
        svg.appear(traced, 1.0)
        rows = [cy + 40 + 38 * k for k in range(len(says))]
        with svg.group() as emitted:
            svg.rect(cx, cy, wide, 198, fill="accent_fill", stroke="accent")
            svg.text(cx + 12, cy + 25, "rime.gemm", size=14, mono=True, weight=600)
            svg.text(cx + wide - 12, cy + 25, "composite", size=12, color="muted", anchor="end")
            for y, (name, holds) in zip(rows, says, strict=True):
                plain = name == "reference body"
                svg.rect(cx + 8, y, wide - 16, 32, fill="raised", stroke="rule" if plain else "accent", rx=5)
                svg.text(cx + 18, y + 21, name, size=12, weight=600)
                svg.text(cx + wide - 18, y + 21, holds, size=12, color="muted", anchor="end")
        svg.appear(emitted, 1.8)
        if narrow:
            svg.arrow(mx + 60, my + 164, mx + 60, cy - 26)
            into, outs = [(mx + 60, my + 164), (mx + 60, cy)], []
        else:
            into = [(mx + wide, my + 64), (cx - 2, my + 64)]
            svg.arrow(*into[0], *into[1])
            native, body = (cx + wide, rows[1] + 16), (cx + wide, rows[3] + 16)
            outs = [[native, (wx - 24, native[1]), (wx - 24, wy + 40), (wx - 2, wy + 40)],
                    [native, (wx - 24, native[1]), (wx - 24, wy + step + 40), (wx - 2, wy + step + 40)],
                    [body, (wx - 12, body[1]), (wx - 12, wy + 2 * step + 40), (wx - 2, wy + 2 * step + 40)]]
        for k, (name, lines, native_way) in enumerate(ways):
            with svg.group() as way:
                y = wy + step * k
                svg.rect(wx, y, across, tall, fill="accent_fill" if native_way else "surface",
                         stroke="accent" if native_way else "rule")
                svg.text(wx + 12, y + (22 if narrow else 24), name, size=14, weight=600)
                if narrow:
                    svg.text(wx + 90, y + 22, lines[0], size=12, color="muted")
                    svg.text(wx + 90, y + 40, lines[1], size=12, color="muted")
                else:
                    for i, line in enumerate(lines):
                        svg.text(wx + 12, y + 45 + 19 * i, line, size=13, color="muted")
                if outs:
                    elbow(svg, outs[k], "accent" if native_way else "muted")
            svg.appear(way, 2.8 + 0.5 * k)
        if narrow:
            svg.arrow(cx + 60, cy + 198, cx + 60, wy - 26)
        for k, start in enumerate((5.0, 6.6, 8.2)):
            travel(svg, into, start, start + 0.5)
            if outs:
                travel(svg, outs[k], start + 0.6, start + 1.4, "accent" if k < 2 else "text")
        save_both(svg, "engine-lowering", narrow)


def engine_fusion_figure():
    """One block fused two ways: the first pair that fits, and the cheapest DAG of all
    (docs/concepts/compiler-engine.md)."""
    label = ("A residual add, an RMSNorm and a SwiGLU fused two ways. A greedy pass fuses the first pair it "
             "sees, runs past the block's register and shared-memory budget, and spills; the norm's output "
             "then goes out to HBM and back for the SwiGLU. With every form held in one e-graph, HiGHS picks "
             "the plan that fuses the norm into the SwiGLU: its output stays in shared memory and nothing "
             "spills. Rewrites go around the protected two_sum span, and check_choice and check_optimal, "
             "proved in Lean, verify the plan.")
    ops = ("residual", "RMSNorm", "SwiGLU")
    for narrow in (False, True):
        svg = Figure(*((360, 646) if narrow else (760, 322)), seconds=12, label=label)
        for k, greedy in enumerate((True, False)):
            left, top = (6, 324 * k) if narrow else (6 + 380 * k, 0)
            tone, fill, start = ("warm", "warm_fill", 0.4) if greedy else ("accent", "accent_fill", 4.6)
            svg.text(left + 6, top + 26, "Greedy, pair by pair" if greedy else "E-graph and certified MILP",
                     size=15, weight=600, color=tone)
            xs, widths = [left + x for x in (14, 134, 254)], (94, 94, 80)
            with svg.group() as kernels:
                split = 238 if greedy else 118
                for n, (x, w) in enumerate(((left + 4, split - 4), (left + split + 6, 338 - split))):
                    wrong = greedy and n == 0
                    svg.rect(x, top + 40, w, 90, fill=fill if wrong or not greedy else "surface",
                             stroke=tone if wrong or not greedy else "rule", rx=9, width=1.5)
                    svg.text(x + 10, top + 58, f"kernel {n + 1}", size=12, color="muted")
            svg.appear(kernels, start + 0.6)
            for x, w, name in zip(xs, widths, ops, strict=True):
                svg.rect(x, top + 68, w, 48, fill="raised", stroke="rule")
                svg.text(x + w / 2, top + (89 if name == "RMSNorm" and not greedy else 97), name, size=13,
                         anchor="middle", weight=600)
            svg.rect(left + 4, top + 176, 340, 40, fill="tint3", stroke="none")
            svg.text(left + 14, top + 201, "HBM", size=12, color="muted")
            out, back = xs[1] + 47, xs[2] + 40
            if greedy:
                with svg.group() as copied:
                    svg.arrow(out, top + 116, out, top + 176, color="warm", width=1.75)
                    svg.rect(out - 44, top + 181, 202, 30, fill="warm_fill", stroke="warm", rx=5)
                    svg.text(out + 57, top + 201, "norm's output, out and back", size=12, anchor="middle")
                    svg.arrow(back, top + 176, back, top + 118, color="warm", width=1.75)
                svg.appear(copied, start + 1.6)
                travel(svg, [(out, top + 120), (out, top + 196), (back, top + 196), (back, top + 122)],
                       start + 2.2, start + 3.6, "warm")
            else:
                with svg.group() as spans:
                    svg.rect(out - 39, top + 95, 78, 17, fill="none", stroke="accent", rx=4)
                    svg.text(out, top + 108, "two_sum", size=11, mono=True, anchor="middle")
                    svg.line(out, top + 112, out, top + 140, color="accent", dash="3 3")
                    svg.text(out, top + 155, "protected, never rewritten", size=12, color="accent",
                             anchor="middle")
                svg.appear(spans, start + 1.4)
                with svg.group() as held:
                    svg.arrow(xs[1] + 95, top + 92, xs[2] - 1, top + 92, color="accent", width=2.5)
                svg.appear(held, start + 1.0)
            # The budget a thread block has, and what the plan asks of it.
            used, budget = (292, 226) if greedy else (168, 226)
            svg.text(left + 4, top + 242, "registers and shared memory", size=12, color="muted")
            svg.text(left + 344, top + 242, "spills" if greedy else "fits", size=13, weight=600, color=tone,
                     anchor="end")
            svg.rect(left + 4, top + 251, 340, 10, fill="surface", stroke="rule", rx=5)
            bar = svg.rect(left + 4, top + 251, used, 10, fill=tone, stroke="none", rx=5)
            grown = {start + 1.2: {"transform": "scaleX(0)"}, start + 2.4: {"transform": "scaleX(1)"}}
            svg.animate(bar, grown, origin="0% 50%")
            svg.line(left + 4 + budget, top + 246, left + 4 + budget, top + 266, color="text", width=2)
            steps = (["the pair looks cheaper", "SwiGLU is left outside"] if greedy else
                     ["saturate", "HiGHS", "check_choice", "check_optimal"])
            chips = [166, 166] if greedy else [68, 58, 94, 100]
            x = left + 4
            for n, (step, w) in enumerate(zip(steps, chips, strict=True)):
                proved = step.startswith("check")
                with svg.group() as chip:
                    svg.rect(x, top + 278, w, 28, fill="accent_fill" if proved else "surface",
                             stroke="accent" if proved else tone if greedy and n else "rule", rx=5)
                    svg.text(x + w / 2, top + 296, step, size=11 if proved else 12, mono=proved,
                             anchor="middle")
                svg.appear(chip, start + 2.4 + 0.45 * n)
                x += w + (8 if greedy else 6.6)
        save_both(svg, "engine-fusion", narrow)


def bell(middle: float, spread: float, left: float, right: float, foot: float, tall: float):
    """A normal curve's outline between `left` and `right`, `tall` high over `foot`."""
    xs = np.linspace(max(left, middle - 3.4 * spread), min(right, middle + 3.4 * spread), 49)
    return [(float(x), float(foot - tall * np.exp(-0.5 * ((x - middle) / spread) ** 2))) for x in xs]


def engine_cost_figure():
    """One schedule's price, from the floor the chip sets to the GPU it will run on
    (docs/concepts/compiler-engine.md)."""
    label = ("How a schedule is priced, on one axis of time. ExactRate gives each part of the chip its least "
             "time, and the longest is a floor no estimate goes under. A residual learned over 23 "
             "dimensionless ratios moves the roofline by a bounded factor and gives a spread. Finalists "
             "whose spreads overlap are compiled to SASS and timed by nvgpu-lean's tsim, off-GPU, which "
             "separates them. Then a two-second probe of the live GPU stretches the work by its measured "
             "rates and adds its measured launch gap.")
    rows = [("1", "Exact floors", ["ExactRate: units over cycles,", "the longest part is the floor"]),
            ("2", "Bounded residual", ["23 ratios move the roofline,", "by a capped factor"]),
            ("3", "Finalists, timed", ["overlapping pairs go to SASS", "and nvgpu-lean's tsim"]),
            ("4", "This GPU, in 2 seconds", ["measured rates stretch work,", "measured gaps add to it"])]
    for narrow in (False, True):
        tall = 138 if narrow else 94
        width = 360 if narrow else 760
        svg = Figure(width, 4 * tall + 34, seconds=13, label=label)
        left, right = (14, 346) if narrow else (276, 744)

        def at(share, left=left, right=right):
            return left + share * (right - left)

        foot = [tall * k + tall - 8 for k in range(4)]
        floor = at(0.46)
        for k, (number, name, lines) in enumerate(rows):
            y = tall * k + 10
            if k:
                svg.line(12, tall * k, width - 12, tall * k, color="rule", width=1)
            svg.rect(14, y + 4, 22, 22, fill="accent_fill", stroke="accent", rx=5)
            svg.text(25, y + 20, number, size=13, weight=600, anchor="middle", color="accent")
            svg.text(46, y + 20, name, size=14, weight=600)
            if narrow:
                svg.text(14, y + 43, " ".join(lines), size=12, color="muted")
            else:
                for i, line in enumerate(lines):
                    svg.text(46, y + 41 + 18 * i, line, size=12.5, color="muted")
            if k in (1, 2):
                svg.line(left, foot[k], right, foot[k], color="muted", width=1)
        # 1. Each part's least time.
        for k, (part_name, share) in enumerate((("tensor", 0.34), ("L2", 0.27), ("DRAM", 0.46))):
            y = foot[0] - 66 + 21 * k
            longest = part_name == "DRAM"
            bar = svg.rect(left, y, at(share) - left, 16, fill="accent" if longest else "tint1",
                           stroke="none", rx=3)
            grown = {0.4 + 0.2 * k: {"transform": "scaleX(0)"}, 1.2 + 0.2 * k: {"transform": "scaleX(1)"}}
            svg.animate(bar, grown, origin="0% 50%")
            svg.text(left + 7, y + 12.5, part_name, size=11.5, color="surface" if longest else "text")
        with svg.group() as line:
            # On a phone a row's words lie over its plot, so the line stops for them.
            for top, end in [(y - 68, y) for y in foot] if narrow else [(foot[0] - 66, foot[3])]:
                svg.line(floor, top, floor, end, color="warm", width=1.75, dash="5 4")
            svg.text(floor + 7, foot[0] - 54, "the floor", size=12, color="warm", weight=600)
        svg.appear(line, 1.9)
        # 2. The roofline, moved by a capped factor.
        roof = at(0.62)
        with svg.group() as moved:
            svg.line(roof, foot[1] - 46, roof, foot[1], color="muted", width=1.5)
            svg.text(roof + 6, foot[1] - 50, "roofline", size=12, color="muted")
            svg.line(at(0.52), foot[1] - 8, at(0.74), foot[1] - 8, color="muted")
            for share in (0.52, 0.74):
                svg.line(at(share), foot[1] - 13, at(share), foot[1] - 3, color="muted")
            svg.text(at(0.75), foot[1] - 5, "±B", size=12, mono=True, color="muted")
        svg.appear(moved, 2.6)
        middle, spread = at(0.57), 0.035 * (right - left)
        svg.draw(svg.polyline(bell(middle, spread, left, right, foot[1], 50), width=2.25), 3.2, 4.4)
        # 3. Two finalists, before and after they are timed.
        for name, before, after in (("A", 0.57, 0.55), ("B", 0.60, 0.68)):
            prior = svg.polyline(bell(at(before), spread, left, right, foot[2], 34), color="muted",
                                 width=1.25, dash="3 3")
            svg.appear(prior, 5.0)
            timed = bell(at(after), 0.016 * (right - left), left, right, foot[2], 52)
            svg.draw(svg.polyline(timed, color="accent" if name == "A" else "text", width=2.25), 5.8, 6.8)
            svg.appear(svg.text(at(after) + 11, foot[2] - 44, name, size=13, weight=600,
                                color="accent" if name == "A" else "text"), 6.6)
        # 4. Work stretched and gaps added, for the two of them.
        for k, (name, work, launches) in enumerate((("A", 0.49, 1), ("B", 0.52, 4))):
            y = foot[3] - 52 + 25 * k
            svg.text(left, y + 14, name, size=13, weight=600, color="accent" if name == "A" else "text")
            start = left + 18
            stretched = (at(work) - left) * 1.14
            bar = svg.rect(start, y, stretched, 18, fill="accent" if name == "A" else "tint1",
                           stroke="none", rx=3)
            svg.animate(bar, {7.8: {"transform": f"scaleX({1 / 1.14:.3f})"}, 9.0: {"transform": "scaleX(1)"}},
                        origin="0% 50%")
            for n in range(launches):
                gap = svg.rect(start + stretched + 2 + 17 * n, y, 15, 18, fill="tint3", stroke="warm", rx=2)
                svg.appear(gap, 9.0 + 0.15 * n)
            if k == 0:
                svg.appear(svg.text(start + 8, y + 13, "work × rate", size=11.5, color="surface"), 9.2)
                svg.appear(svg.text(start + stretched + 24, y + 13, "launch gap", size=12, color="muted"),
                           9.2)
        svg.text(right, 4 * tall + 20, "time", size=12, color="muted", anchor="end")
        svg.arrow(left, 4 * tall + 16, right - 36, 4 * tall + 16)
        save_both(svg, "engine-cost", narrow)


REPLAYS = ((24, 168, 16), (3, 21, 8), (12, 84, 16))
"""Three steps of the engine-graph figure: active rows, tiles at 3584 tokens a row and 512 a tile, and decode
steps."""
CTAS = 132
"""CTAs a persistent kernel launches, one for each SM of an H100."""


def engine_graph_figure():
    """One CUDA graph replayed for three batches (docs/concepts/compiler-engine.md)."""
    label = ("One CUDA graph, built once, replayed for three batches. Before each replay the host writes the "
             "active rows, tiles and decode steps into DynamicWorkHeader in under a microsecond. Kernels "
             "always launch 132 CTAs: those with a tile compute, and the rest exit in about 20 nanoseconds. "
             "Kernel 2 sets up while kernel 1 ends, through a programmatic dependent launch. A SWITCH picks "
             "a branch, a WHILE repeats the decode step on the GPU until an IF ends it, and NCCL exchanges "
             "run in one order on every rank. Tensors share one workspace, and no two live at once overlap "
             "in it.")
    for narrow in (False, True):
        svg = Figure(*((360, 530) if narrow else (760, 412)), seconds=14, label=label)
        starts = [0.3, 4.6, 8.9]
        width = 336 if narrow else 266
        svg.rect(12, 12, width, 112, fill="accent_fill", stroke="accent")
        svg.text(24, 35, "DynamicWorkHeader", size=14, mono=True, weight=600)
        svg.text(width, 35, "<1 µs", size=12, color="accent", weight=600, anchor="end")
        for k, name in enumerate(("active_rows", "num_tiles_x", "decode_steps")):
            svg.text(24, 60 + 22 * k, name, size=13, mono=True, color="muted")
            svg.show_in_turn([svg.text(width, 60 + 22 * k, str(replay[k]), size=14, mono=True, weight=600,
                                       anchor="end") for replay in REPLAYS], starts)
        # The launched grid: a row of CTAs is one dashed line.
        columns, cell, gap = 22, 11 if narrow else 16, 4 if narrow else 4.5
        gx, gy = (12, 168) if narrow else (302, 36)
        pitch = cell + gap
        svg.text(gx, gy - 12, f"{CTAS} CTAs, launched every time", size=13, color="muted")
        for row in range(CTAS // columns):
            y = gy + cell / 2 + pitch * row
            svg.line(gx, y, gx + columns * pitch, y, color="rule", width=cell, dash=f"{cell} {gap}")
        states = []
        for _, tiles, _ in REPLAYS:
            busy = min(CTAS, tiles)
            with svg.group() as state:
                for row in range(-(-busy // columns)):
                    y = gy + cell / 2 + pitch * row
                    across = min(columns, busy - columns * row)
                    svg.line(gx, y, gx + across * pitch - gap, y, color="accent", width=cell,
                             dash=f"{cell} {gap}")
                idle = "" if narrow or busy == CTAS else f", {CTAS - busy} exit in ~20 ns"
                svg.text(gx + columns * pitch - gap, gy - 12, f"{busy} compute{idle}", size=13,
                         color="accent", weight=600, anchor="end")
            states.append(state)
        svg.show_in_turn(states, [start + 0.3 for start in starts])
        # The graph, on a clock.
        left, right = 12, 348 if narrow else 748
        top = 312 if narrow else 196
        rows = [top + 36 * k for k in range(3)]

        def at(share, left=left, right=right):
            return left + share * (right - left)

        svg.text(left, top - 30, "one CUDA graph, built once", size=13, color="muted")

        def kernel(begin, end, row, words, fill="accent_fill", stroke="accent", high=28,
                   svg=svg, rows=rows, at=at, size=11.5 if narrow else 13):
            svg.rect(at(begin), rows[row], at(end) - at(begin), high, fill=fill, stroke=stroke, rx=5)
            svg.text(at((begin + end) / 2), rows[row] + high / 2 + 4.5, words, size=size, anchor="middle")

        kernel(0.0, 0.20, 0, "kernel 1")
        kernel(0.115, 0.20, 1, "PDL", fill="surface")
        kernel(0.20, 0.36, 1, "kernel 2")
        for branch in range(3):
            kernel(0.43, 0.56, branch, f"case {branch}", *(("accent_fill", "accent") if branch == 1 else
                                                           ("surface", "rule")))
        svg.rect(at(0.595), top - 6, at(0.84) - at(0.595), 112, fill="none", stroke="text", rx=8)
        kernel(0.61, 0.75, 1, "decode")
        for share, word in ((0.395, "SWITCH"), (0.80, "IF")):
            x, y = at(share), rows[1] + 14
            svg.polyline([(x, y - 8), (x + 8, y), (x, y + 8), (x - 8, y), (x, y - 8)], color="text",
                         width=1.5)
            svg.text(x, top - 12 if word == "SWITCH" else y + 26, word, size=11, color="muted",
                     anchor="middle")
        loops = [svg.text(at(0.717), top - 12, f"WHILE ×{steps}", size=11 if narrow else 12, anchor="middle",
                          weight=600) for _, _, steps in REPLAYS]
        svg.show_in_turn(loops, starts)
        kernel(0.87, 1.0, 0, "NCCL", fill="tint2", stroke="rule", high=100)
        # The workspace: where each tensor lives, over the same clock.
        floor = top + 140
        svg.text(left, floor - 6, "one workspace", size=13, color="muted")
        svg.rect(left, floor + 2, right - left, 62, fill="surface")
        for begin, end, low, high, tint in ((0.0, 0.36, 0, 24, "tint0"), (0.115, 0.20, 24, 62, "tint1"),
                                            (0.20, 0.56, 24, 44, "tint3"), (0.36, 0.84, 0, 24, "tint1"),
                                            (0.43, 0.56, 44, 62, "tint2"), (0.56, 0.84, 24, 62, "tint0"),
                                            (0.84, 1.0, 0, 44, "tint3")):
            svg.rect(at(begin) + 1, floor + 3 + low, at(end) - at(begin) - 2, high - low - 1, fill=tint,
                     stroke="none", rx=3)
        # The clock crosses the graph once a replay.
        clock = svg.line(left, top - 4, left, floor + 64, color="accent", width=2)
        keys: dict[float, Mapping[str, str | float]] = {}
        for start in starts:
            keys |= {start + 0.6: {"transform": "translateX(0px)", "opacity": 0},
                     start + 0.7: {"transform": "translateX(0px)", "opacity": 1},
                     start + 3.9: {"transform": f"translateX({right - left}px)", "opacity": 1},
                     start + 4.0: {"transform": f"translateX({right - left}px)", "opacity": 0}}
        svg.animate(clock, keys)
        save_both(svg, "engine-graph", narrow)


Panel = Callable[[Figure, float, float, float], None]
"""A part of a figure, drawn at (x, y), so many pixels wide."""


def paneled(name: str, label: str, seconds: float, size: tuple[float, float],
            panels: Sequence[tuple[Panel, tuple[float, float, float], float]]) -> None:
    """A figure of `panels`: each at its place (x, y, width) in the wide layout, `size` large, and one under
    another for a phone, each as tall there as it says."""
    svg = Figure(*size, seconds=seconds, label=label)
    for draw, place, _ in panels:
        draw(svg, *place)
    save_both(svg, name, narrow=False)
    svg = Figure(360, sum(tall for _, _, tall in panels), seconds=seconds, label=label)
    y = 0.0
    for draw, _, tall in panels:
        draw(svg, 12, y, 336)
        y += tall
    save_both(svg, name, narrow=True)


def heading(svg: Figure, x, y, words, color="text"):
    svg.text(x, y + 18, words, size=14, weight=600, color=color)


def chips(svg: Figure, x, y, w, words: Sequence[str], across: int, *, start: float, pace=0.25, fill="surface",
          stroke="rule", mono=False, size=11.5, high=26) -> float:
    """`words` in boxes, `across` to a row of `w`, appearing in turn; returns where the next thing goes."""
    each = (w - 6 * (across - 1)) / across
    for k, word in enumerate(words):
        cx, cy = x + (each + 6) * (k % across), y + (high + 6) * (k // across)
        with svg.group() as chip:
            svg.rect(cx, cy, each, high, fill=fill, stroke=stroke, rx=5)
            svg.text(cx + each / 2, cy + high / 2 + 4, word, size=size, mono=mono, anchor="middle")
        svg.appear(chip, start + pace * k, 0.3)
    return y + (high + 6) * -(-len(words) // across)


def engine_lowering_pipeline_figure():
    """Layouts, one schedule and one gate, down to a kernel (docs/concepts/compiler-engine.md)."""
    label = ("How Rime lowers a kernel. rime-cute places every byte: a swizzled tile whose eight rows of one "
             "column land in eight bank groups, and Blackwell's 512-byte tile of block scales. One "
             "TiledProgram says which tile each block works and becomes NVIDIA PTX or Mosaic MLIR for a TPU. "
             "Every PTX kernel passes certify_kernel: nine optimizer passes, five overlap rules, then ptxas, "
             "whose ELF must show no spill.")
    column = 5

    def layouts(svg: Figure, x, y, w):
        heading(svg, x, y, "rime-cute places every byte")
        cell, top = 19, y + 34
        for row in range(8):
            svg.line(x, top + cell * (row + 0.5), x + 8 * cell, top + cell * (row + 0.5), color="rule",
                     width=17, dash="17 2")
            lit = svg.rect(x + cell * column, top + cell * row, 17, 17, fill="accent", stroke="none", rx=2)
            svg.appear(lit, 0.4 + 0.12 * row, 0.2)
            for atom in range(8):
                svg.text(x + cell * atom + 8.5, top + cell * row + 12.5, str(atom ^ row), size=11,
                         anchor="middle", color="surface" if atom == column else "text")
        svg.text(x, top + 8 * cell + 18, "atom ^ row: 8 bank groups", size=12, color="muted")
        left = x + w - 148
        for lane in range(32):
            svg.line(left, top + 2 + 4.7 * lane, left + 148, top + 2 + 4.7 * lane, color="tint1", width=3.6,
                     dash="35.5 2")
        quarter = svg.rect(left + 37.5, top, 35.5, 150, fill="none", stroke="accent", rx=2, width=1.5)
        svg.appear(quarter, 1.6)
        svg.text(left, top + 8 * cell + 18, "scales: 32 lanes × 16", size=12, color="muted")

    def program(svg: Figure, x, y, w):
        heading(svg, x, y, "one TiledProgram, two chips")
        svg.rect(x, y + 34, w, 62, fill="accent_fill", stroke="accent")
        svg.text(x + w / 2, y + 57, "TiledProgram", size=14, mono=True, weight=600, anchor="middle")
        svg.text(x + w / 2, y + 79, "grid remap, tile maps, hooks", size=12.5, color="muted", anchor="middle")
        half = (w - 12) / 2
        for k, (title, does, at) in enumerate((("NVIDIA PTX", "sm_80 to sm_120a", 2.2),
                                               ("Mosaic MLIR", "TPU v5e to tpu7x", 2.5))):
            left = x + (half + 12) * k
            with svg.group() as out:
                svg.arrow(left + half / 2, y + 96, left + half / 2, y + 128, color="accent")
                svg.rect(left, y + 130, half, 62, fill="raised", stroke="accent" if k == 0 else "rule")
                svg.text(left + half / 2, y + 154, title, size=13.5, weight=600, anchor="middle")
                svg.text(left + half / 2, y + 175, does, size=12, color="muted", anchor="middle")
            svg.appear(out, at)

    def funnel(svg: Figure, x, y, w):
        wide = w > 400
        high = 142 if wide else 236
        svg.rect(x, y, w, high, fill="none", stroke="accent", rx=9)
        svg.text(x + 12, y + 23, "certify_kernel", size=14, mono=True, weight=600)
        svg.text(x + w - 12, y + 23, "every PTX kernel", size=12, color="muted", anchor="end")
        passes = ["idle barriers", "shared prefixes", "loop invariants", "value numbering", "simplify",
                  "fold addresses", "dead code", "sink", "color registers"]
        rules = ["needed-waits", "loads-in-flight", "live-buffers", "release-before-store",
                 "coalesced-stores"]
        below = chips(svg, x + 12, y + 36, w - 24, passes, 5 if wide else 3, start=3.0, size=11)
        chips(svg, x + 12, below + 4, w - 24, rules, 5 if wide else 2, start=5.4, pace=0.35,
              fill="accent_fill", stroke="accent", mono=True, size=10.5)
        with svg.group() as built:
            svg.arrow(x + w / 2, y + high, x + w / 2, y + high + 20, color="accent")
            svg.rect(x, y + high + 22, w, 36, fill="raised", stroke="accent")
            svg.text(x + w / 2, y + high + 45, "ptxas: registers in the ELF, no spill, then a launch",
                     size=12.5, anchor="middle")
        svg.appear(built, 7.4)

    paneled("engine-lowering-pipeline", label, 11, (760, 442),
            [(layouts, (12, 0, 336), 226), (program, (400, 0, 348), 214), (funnel, (12, 232, 736), 308)])


def dlm_masks_figure():
    """Who each token may read, three ways (docs/concepts/diffusion_language_models.md)."""
    label = ("Three attention masks over a prompt of 8 places and a response of three blocks, rows reading "
             "columns. MDLM, LLaDA and Dream: every place reads every other, so nothing can be cached. LLaDA "
             "2.0: a place reads its own block and the blocks before it, a staircase, so finished blocks "
             "stay fixed while the next is refined. DiffusionGemma: prompt and finished canvases are causal "
             "and their keys are cached; the active canvas reads them and itself both ways, and its first "
             "pass's guess feeds the second.")
    block, places = 8, 32
    starts = [0.4, 3.6, 6.8]

    def mask(title, notes, reach, walks, canvas=False):
        def draw(svg: Figure, x, y, w):
            side = min(w, 232)
            cell = side / places
            heading(svg, x, y, title)
            top = y + 32
            svg.rect(x, top, side, side, fill="surface", stroke="rule", rx=3)

            def rows(first, last, active):
                for row in range(first, last):
                    end = reach(row, active)
                    svg.rect(x, top + cell * row + 0.5, cell * end, cell - 1, stroke="none", rx=0,
                             fill="accent" if first <= row < last and active is not None
                             and row >= block * (1 + active) else "tint1")
            if not walks:
                rows(0, places, None)
                done = svg.rect(x + cell * block, top + cell * block, side - cell * block,
                                side - cell * block,
                                fill="none", stroke="accent", width=1.75, rx=2)
                svg.appear(done, 0.6)
                svg.text(x + side - 8, top + side - 10, "the response, refined at once", size=12,
                         anchor="end")
            else:
                frames = []
                for active in range(3):
                    with svg.group() as frame:
                        rows(0, block * (2 + active), active)
                    frames.append(frame)
                svg.show_in_turn(frames, starts)
            for edge in range(1, 4):
                svg.line(x, top + cell * block * edge, x + side, top + cell * block * edge, color="rule",
                         width=1)
                svg.line(x + cell * block * edge, top, x + cell * block * edge, top + side, color="rule",
                         width=1)
            for k, note in enumerate(notes):
                svg.text(x, top + side + 20 + 17 * k, note, size=12, color="text" if k == 0 else "muted")
            if canvas:
                svg.text(x + side, y + 18, "p = 0.5 ↻", size=12, color="accent", anchor="end")
        return draw

    def staircase(row, _):
        return block * (row // block + 1)

    def canvases(row, active):
        return block * (active + 2) if row >= block * (active + 1) else row + 1

    everything = mask("MDLM, LLaDA, Dream",
                      ["everything reads everything", "no cache: each step reads it all"],
                      lambda row, active: places, walks=False)
    stairs = mask("LLaDA 2.0", ["its block, and those before it", "32 tokens a block, one at a time"],
                  staircase,
                  walks=True)
    gemma = mask("DiffusionGemma", ["causal, then a canvas both ways", "finished canvases join the KV cache"],
                 canvases, walks=True, canvas=True)
    paneled("dlm-masks", label, 11, (760, 314),
            [(everything, (12, 0, 232), 316), (stairs, (264, 0, 232), 316), (gemma, (516, 0, 232), 316)])


def dlm_unmasking_figure():
    """A block of 32 masked tokens revealed by confidence, step by step
    (docs/concepts/diffusion_language_models.md)."""
    label = ("A block of 32 masked tokens under the Confident sampler, over three steps. Each bar is the "
             "probability of a masked place's candidate. At the first step 11 places pass 0.95, more than "
             "the quota of one, and all are revealed together. At the second none passes, so the quota "
             "reveals the most probable one. With those as context the third step passes 9 more. Once every "
             "place is revealed the walk looks for an end token and stops or goes on to the next block.")
    random = np.random.default_rng(11)
    sharp = random.permutation(32)
    first = np.where(np.isin(np.arange(32), sharp[:11]), 0.955 + 0.04 * random.random(32),
                     0.2 + 0.7 * random.random(32))
    second = np.clip(first * 0.97 + 0.03, 0, 0.84)
    third = np.where(np.isin(np.arange(32), sharp[12:21]), 0.958 + 0.035 * random.random(32), second)
    second[sharp[11]] = 0.9
    steps: list[tuple[np.ndarray, np.ndarray]] = []
    hidden = np.ones(32, bool)
    for chance in (first, second, third):
        sure = hidden & (chance > 0.95)
        # The quota of one a step, for 32 places over 32 steps, and its leftmost tie.
        taken = sure if sure.sum() >= 1 else np.arange(32) == np.argmax(np.where(hidden, chance, -1))
        steps.append((np.where(hidden, chance, np.nan), taken))
        hidden = hidden & ~taken

    def step(k: int) -> Panel:
        chance, taken = steps[k]
        passed = int(np.nansum(chance > 0.95))
        says = f"{passed} pass 0.95: all revealed" if passed else "none passes: the quota takes the best"

        def draw(svg: Figure, x, y, w):
            svg.text(x, y + 16, f"step {k}", size=14, weight=600)
            svg.text(x + w, y + 16, says, size=12.5, color="accent" if passed else "text", anchor="end")
            pitch, foot, tall = w / 32, y + 96, 66
            bar = svg.line(x, foot - 0.95 * tall, x + w, foot - 0.95 * tall, color="warm", dash="5 4")
            svg.appear(bar, 0.3)
            for place in range(32):
                left = x + pitch * place + 1
                if np.isnan(chance[place]):
                    svg.rect(left, foot + 4, pitch - 2, 9, fill="accent", stroke="none", rx=1.5)
                    continue
                svg.rect(left, foot + 4, pitch - 2, 9, fill="surface", stroke="rule", rx=1.5)
                high = tall * float(chance[place])
                grown = svg.rect(left, foot - high, pitch - 2, high, fill="tint1", stroke="none", rx=1.5)
                svg.animate(grown,
                            {0.5 + 3 * k: {"transform": "scaleY(0)"},
                             1.2 + 3 * k: {"transform": "scaleY(1)"}},
                            origin="50% 100%")
                if taken[place]:
                    with svg.group() as shown:
                        svg.rect(left, foot - high, pitch - 2, high, fill="accent", stroke="none", rx=1.5)
                        svg.rect(left, foot + 4, pitch - 2, 9, fill="accent", stroke="none", rx=1.5)
                    svg.appear(shown, 1.9 + 3 * k)
        return draw

    def end(svg: Figure, x, y, w):
        left = 32 - sum(int(taken.sum()) for _, taken in steps)
        svg.rect(x, y + 4, w, 34)
        wide = w > 400
        svg.text(x + 12, y + 26, f"{left} places left: go on" if wide else f"{left} left: go on", size=12.5)
        svg.text(x + w - 12, y + 26, "none left: an EOS here ends the row" if wide else
                 "none left: an EOS ends it", size=12.5, color="muted", anchor="end")

    paneled("dlm-unmasking", label, 11, (760, 392),
            [(step(k), (12, 116 * k, 736), 118) for k in range(3)] + [(end, (12, 346, 736), 46)])


def hadamard(size: int) -> np.ndarray:
    """The orthonormal Walsh-Hadamard matrix."""
    matrix = np.ones((1, 1))
    while len(matrix) < size:
        matrix = np.block([[matrix, matrix], [matrix, -matrix]])
    return matrix / np.sqrt(size)


def inference_kv_prefix_figure():
    """A paged cache shared by two requests, its int8 keys, and the three places a page may live
    (docs/concepts/inference.md)."""
    label = ("Three parts of the serving cache. Two requests' page tables map logical slots to physical "
             "pages of one pool, and their shared system prompt is the same three pages. Before keys are "
             "quantized to int8 they are rotated by a Hadamard matrix, which spreads an outlier channel over "
             "all of them, so the shared scale keeps its resolution, and queries rotated alike give the same "
             "dot products. Pages and recurrent states move between the GPU's pool, pinned host memory and "
             "files on disk, and come back by content.")
    tables = ([2, 5, 1, 7, 10], [2, 5, 1, 4, 13])
    key = np.array([0.3, -0.5, 6.0, 0.4, -0.2, 0.6, -0.4, 0.2])
    turned = key @ hadamard(8)

    def pages(svg: Figure, x, y, w):
        heading(svg, x, y, "page tables over one pool")
        size, pool = w / 8, y + 150
        for r, (table, color) in enumerate(zip(tables, ("accent", "text"), strict=True)):
            top = y + 34 + 46 * r
            svg.text(x, top + 20, f"row {r}", size=12, color="muted")
            for k, page in enumerate(table):
                left = x + 48 + 46 * k
                shared = k < 3
                with svg.group() as entry:
                    svg.rect(left, top, 40, 30, fill="accent_fill" if shared else "surface",
                             stroke="accent" if shared else "rule", rx=4)
                    svg.text(left + 20, top + 20, str(page), size=13, mono=True, anchor="middle")
                svg.appear(entry, 0.4 + 0.25 * k + 1.5 * r)
                if r == 1 or not shared:
                    wire = svg.line(left + 20, top + 30, x + size * (page % 8 + 0.5), pool + 32 * (page // 8),
                                    color=color if shared else "muted", width=1.25,
                                    dash=None if shared else "3 3")
                    svg.appear(wire, 2.2 + 0.2 * k)
        for page in range(16):
            held = page in tables[0][:3]
            used = held or page in tables[0] or page in tables[1]
            svg.rect(x + size * (page % 8) + 2, pool + 32 * (page // 8), size - 4, 28, rx=4,
                     fill="accent_fill" if held else "tint1" if used else "surface",
                     stroke="accent" if held else "rule")
            svg.text(x + size * (page % 8) + size / 2, pool + 32 * (page // 8) + 19, str(page), size=12,
                     mono=True, anchor="middle", color="text" if used else "muted")
        svg.text(x, pool + 82, "shared prompt: 3 pages, stored once", size=12, color="muted")

    def rotation(svg: Figure, x, y, w):
        heading(svg, x, y, "int8 keys, rotated first")
        half = (w - 24) / 2
        for side, (values, title) in enumerate(((key, "key as it is"), (turned, "after H"))):
            left, middle = x + (half + 24) * side, y + 112
            scale = 52 / np.abs(key).max()
            limit = float(np.abs(values).max()) * scale
            pitch = half / 8
            svg.line(left, middle, left + half, middle, color="rule")
            for channel, value in enumerate(values):
                high = abs(float(value)) * scale
                top = middle - high if value > 0 else middle
                spike = side == 0 and channel == 2
                bar = svg.rect(left + pitch * channel + 2, top, pitch - 4, max(high, 1),
                               fill="warm" if spike else "accent" if side else "tint1", stroke="none", rx=1.5)
                svg.appear(bar, 3.6 + 1.6 * side + 0.06 * channel)
            for sign in (-1, 1):
                svg.line(left, middle + sign * limit, left + half, middle + sign * limit, color="muted",
                         dash="4 4")
            svg.text(left, y + 46, title, size=12.5)
            svg.text(left, y + 190, f"int8 step {float(np.abs(values).max()) / 127:.3f}", size=12, mono=True,
                     color="warm" if side == 0 else "accent")
        svg.text(x, y + 214, "(qH)(kH)ᵀ = qkᵀ, so queries turn too", size=12, color="muted")

    def tiers(svg: Figure, x, y, w):
        heading(svg, x, y, "where a prefix's pages live")
        wide = w > 400
        places = (("GPU pool", "prefix_cache: no prefill", "accent_fill", "accent"),
                  ("host memory", "host_pages: streamed back", "surface", "rule"),
                  ("disk", "prefix_store: survives restarts", "surface", "rule"))
        each, high = ((w - 72) / 3, 66) if wide else (w, 58)
        for k, (name, does, fill, stroke) in enumerate(places):
            left, top = (x + (each + 36) * k, y + 34) if wide else (x, y + 34 + 84 * k)
            svg.rect(left, top, each, high, fill=fill, stroke=stroke)
            svg.text(left + 12, top + 25, name, size=13.5, weight=600)
            svg.text(left + 12, top + 46, does, size=12, color="muted")
            if k < 2:
                a, b = ((left + each, top + 24), (left + each + 36, top + 24)) if wide else (
                    (left + 60, top + high), (left + 60, top + 84))
                c, d = ((left + each + 36, top + 44), (left + each, top + 44)) if wide else (
                    (left + 120, top + 84), (left + 120, top + high))
                svg.arrow(*a, b[0] - (2 if wide else 0), b[1] - (0 if wide else 2))
                svg.arrow(*c, d[0] + (2 if wide else 0), d[1] + (0 if wide else 2), color="accent")
                travel(svg, [a, b], 6.4 + 1.0 * k, 7.1 + 1.0 * k, "text")
                travel(svg, [c, d], 9.4 - 1.0 * k, 10.1 - 1.0 * k)
        foot = y + (126 if wide else 290)
        svg.text(x, foot,
                 "a hybrid's recurrent state travels too: at the last full page and at the split point"
                 if wide else "recurrent states travel too", size=12, color="muted")

    paneled("inference-kv-prefix", label, 12, (760, 384),
            [(pages, (12, 0, 336), 246), (rotation, (412, 0, 336), 232), (tiers, (12, 246, 736), 302)])


def inference_spec_loop_figure():
    """A drafted block checked in one pass, and a looped decode that drops the rows that are done
    (docs/concepts/inference.md)."""
    label = ("Left, speculative decoding. A block of four drafted tokens is verified in one target pass: two "
             "match, the third does not, so the two and the target's own token are emitted, and the fourth "
             "is never tested. Over many blocks the counters offered, tested and kept fall with depth, and "
             "kept over tested says where drafting stops paying. Right, a looped decoder. After the second "
             "pass rows 1 and 3 clear the early exit threshold, rows 0 and 2 are packed into a batch half as "
             "wide for the third pass, and every row's result goes back to its place.")
    verdicts = ("kept", "kept", "rejected", "untested")
    counts = ((1000, 1000, 840), (1000, 840, 590), (1000, 590, 340), (1000, 340, 160))

    def draft(svg: Figure, x, y, w):
        heading(svg, x, y, "one pass checks a drafted block")
        each = (w - 4 * 6) / 5
        for k in range(5):
            left = x + (each + 6) * k
            kind = "target" if k == 0 else verdicts[k - 1]
            fill, stroke = {"target": ("raised", "accent"), "kept": ("accent_fill", "accent"),
                            "rejected": ("warm_fill", "warm"), "untested": ("surface", "rule")}[kind]
            with svg.group() as token:
                svg.rect(left, y + 34, each, 46, fill=fill, stroke=stroke)
                svg.text(left + each / 2, y + 54, "next" if k == 0 else f"d{k}", size=13, mono=True,
                         weight=600, anchor="middle")
                svg.text(left + each / 2, y + 71, kind, size=11, color="muted", anchor="middle")
            svg.appear(token, 0.4 + 0.5 * k)
        svg.appear(svg.text(x, y + 102, "emits d1, d2 and the target's own third token", size=12.5,
                            color="accent"),
                   3.2)
        foot, tall = y + 232, 100
        for k, row in enumerate(counts):
            left = x + (each + 6) * (k + 1)
            for count, fill, stroke, at in zip(row, ("surface", "tint1", "accent"), ("rule", "none", "none"),
                                               (3.8, 4.3, 4.8), strict=True):
                high = tall * count / 1000
                bar = svg.rect(left, foot - high, each, high, fill=fill, stroke=stroke, rx=3)
                svg.animate(bar, {at: {"transform": "scaleY(0)"}, at + 0.7: {"transform": "scaleY(1)"}},
                            origin="50% 100%")
            svg.appear(svg.text(left + each / 2, foot + 17, f"{row[2] / row[1]:.0%}", size=12.5, weight=600,
                                color="accent", anchor="middle"), 5.6)
        for k, (word, fill) in enumerate((("offered", "surface"), ("tested", "tint1"), ("kept", "accent"))):
            svg.rect(x, foot - 72 + 20 * k, 10, 10, fill=fill, stroke="rule", rx=2)
            svg.text(x + 15, foot - 63 + 20 * k, word, size=12, color="muted")
        svg.text(x, foot + 17, "kept/tested", size=11, color="muted")

    def loop(svg: Figure, x, y, w):
        heading(svg, x, y, "finished rows leave the loop")
        each, high = (w - 46) / 3 - 10, 32
        for p in range(3):
            svg.text(x + 46 + (each + 10) * p + each / 2, y + 46, f"pass {p + 1}", size=12, color="muted",
                     anchor="middle")
        for row in range(4):
            top = y + 56 + (high + 8) * row
            stops = row in (1, 3)
            svg.text(x, top + 21, f"row {row}", size=12)
            for p in range(2):
                left = x + 46 + (each + 10) * p
                cell = svg.rect(left, top, each, high, fill="accent_fill", stroke="accent", rx=4)
                svg.appear(cell, 0.5 + 1.2 * p)
            if stops:
                svg.appear(svg.text(x + 46 + (each + 10) * 1 + each / 2, top + 21, "exits", size=12,
                                    weight=600, color="accent", anchor="middle"), 2.6)
        left = x + 46 + (each + 10) * 2
        for k, row in enumerate((0, 2)):
            top, out = y + 56 + (high + 8) * k, y + 56 + (high + 8) * row
            with svg.group() as packed:
                svg.rect(left, top, each, high, fill="accent", stroke="none", rx=4)
                svg.text(left + each / 2, top + 21, f"row {row}", size=12, color="surface", anchor="middle")
                if top != out:
                    svg.arrow(left - 10, out + high / 2, left - 1, top + high / 2, color="accent", width=1.5)
            svg.appear(packed, 4.0 + 0.3 * k)
        with svg.group() as saved:
            svg.rect(left, y + 56 + 2 * (high + 8), each, 2 * high + 8, fill="none", stroke="muted", rx=4)
            svg.text(left + each / 2, y + 56 + 3 * (high + 8), "no work", size=12, color="muted",
                     anchor="middle")
        svg.appear(saved, 5.0)
        with svg.group() as back:
            svg.rect(x, y + 228, w, 30, fill="raised", stroke="accent", rx=5)
            svg.text(x + w / 2, y + 248, "scattered back to rows 0, 1, 2, 3", size=12.5, anchor="middle")
        svg.appear(back, 6.2)

    paneled("inference-spec-loop", label, 11, (760, 266),
            [(draft, (12, 0, 336), 272), (loop, (412, 0, 336), 270)])


def sinkhorn(scores: np.ndarray, rounds: int) -> np.ndarray:
    """Columns, then rows and columns in turn, each scaled to sum to one (dew.nn.hyper_connections)."""
    matrix = scores / scores.sum(0, keepdims=True)
    for k in range(rounds - 1):
        matrix = matrix / matrix.sum(1 - k % 2, keepdims=True)
    return matrix


def lm_loop_mhc_figure():
    """A looped span, what its layers read across passes, and four mixed residual streams
    (docs/concepts/language_models.md)."""
    label = ("Three ways to reuse a decoder. A Loop runs a prelude, then the same layers K times and a coda: "
             "the first pass seeds the state, the others are one scanned stack, no gradient goes back past "
             "the last backprop_steps passes, and only the final pass writes the KV cache. ResidualReads "
             "lets a layer attend over what earlier blocks and passes added and gives it that departure at "
             "its input alone, so the carried residual takes only the layer's own output. mHC carries four "
             "streams: pre weights collapse them for the layer, post spreads its output, and a doubly "
             "stochastic matrix mixes them.")
    random = np.random.default_rng(4)
    mix = sinkhorn(np.exp(1.1 * random.normal(size=(4, 4)) + 1.5 * np.eye(4)), 20)

    def loop(svg: Figure, x, y, w):
        wide = w > 400
        heading(svg, x, y, "Loop: the same layers, K passes")
        names = ["prelude", "pass 0", "pass 1", "pass 2", "pass 3", "coda"]
        gap = 14 if wide else 7
        each, top = (w - gap * 5) / 6, y + 52
        left = [x + (each + gap) * k for k in range(6)]
        svg.rect(left[2] - 5, top - 8, 3 * each + 2 * gap + 10, 62, fill="none", stroke="accent", rx=8)
        svg.text(left[2], top - 13, "one scanned PassStack", size=11.5, color="accent")
        for k, name in enumerate(names):
            looped = 0 < k < 5
            box_ = svg.rect(left[k], top, each, 46, fill="accent_fill" if looped else "surface",
                            stroke="accent" if looped else "rule")
            svg.appear(box_, 0.3 + 0.35 * k)
            svg.text(left[k] + each / 2, top + 28, name, size=13 if wide else 10.5, anchor="middle")
            if k:
                svg.line(left[k] - gap, top + 23, left[k], top + 23, color="muted")
        cut = (left[3] + each + left[4]) / 2
        with svg.group() as gradient:
            svg.line(cut, top - 4, cut, top + 84, color="warm", width=2, dash="4 3")
            svg.arrow(left[5] + each, top + 72, cut + 4, top + 72, color="warm", width=1.75)
            svg.text(cut - 8, top + 76, "backprop_steps = 1" if wide else "backprop", size=12, color="warm",
                     anchor="end")
        svg.appear(gradient, 2.8)
        with svg.group() as stored:
            svg.arrow(left[4] + each / 2, top + 46, left[4] + each / 2, top + 100, color="accent")
            svg.rect(left[4] - (30 if wide else 24), top + 102, each + (60 if wide else 48), 28,
                     fill="raised", stroke="accent", rx=5)
            svg.text(left[4] + each / 2, top + 120, "KV cache" if not wide else "writes the KV cache",
                     size=11.5, anchor="middle")
            svg.text(x, top + 120, "the other passes only read it", size=12, color="muted")
        svg.appear(stored, 3.6)

    def departure(svg: Figure, x, y, w):
        heading(svg, x, y, "ResidualReads: read back, not carried")
        sources = (("input a", 0.10), ("pass p−1, block 1", 0.34), ("pass p−1, block 2", 0.16),
                   ("pass p, block 1", 0.40))
        for k, (name, share) in enumerate(sources):
            top = y + 36 + 27 * k
            svg.text(x, top + 14, name, size=12)
            bar = svg.rect(x + 112, top + 3, 150 * share / 0.4, 14, fill="accent", stroke="none", rx=3)
            svg.animate(bar,
                        {4.2 + 0.2 * k: {"transform": "scaleX(0)"},
                         5.0 + 0.2 * k: {"transform": "scaleX(1)"}},
                        origin="0% 50%")
        svg.text(x + 285, y + 82, "α", size=13, color="muted")
        svg.polyline([(x + 270, y + 40), (x + 280, y + 40), (x + 280, y + 138), (x + 270, y + 138)],
                     color="muted", width=1.25)
        rail = y + 190
        svg.text(x, rail - 18, "residual r", size=12, color="muted")
        svg.arrow(x, rail, x + w, rail, color="text", width=2)
        with svg.group() as read:
            elbow(svg, [(x + 280, y + 89), (x + 300, y + 89), (x + 300, y + 158), (x + 158, y + 158),
                        (x + 158, rail + 20)], "accent", 1.5)
            svg.text(x + 166, y + 153, "departure D", size=12, color="accent")
        svg.appear(read, 5.8)
        svg.rect(x + 104, rail + 22, 108, 32, fill="accent_fill", stroke="accent")
        svg.text(x + 158, rail + 43, "R(r + D)", size=13, mono=True, anchor="middle")
        with svg.group() as added:
            elbow(svg, [(x + 212, rail + 38), (x + 262, rail + 38), (x + 262, rail + 3)], "accent", 1.5)
            svg.text(x + 272, rail + 36, "+ R only", size=12, color="accent")
        svg.appear(added, 6.6)

    def streams(svg: Figure, x, y, w):
        heading(svg, x, y, "mHC: four streams, mixed evenly")
        tops = [y + 44 + 34 * h for h in range(4)]
        for h, top in enumerate(tops):
            svg.line(x, top + 10, x + 62, top + 10, color="text", width=2)
            svg.line(x + 62, top + 10, x + 92, y + 105, color="muted")
            svg.line(x + 146, y + 105, x + 172, top + 10, color="muted")
            svg.text(x, top + 2, f"X{h}", size=11, mono=True, color="muted")
        svg.rect(x + 92, y + 86, 54, 38, fill="accent_fill", stroke="accent")
        svg.text(x + 119, y + 110, "f(h)", size=13, mono=True, anchor="middle")
        svg.text(x + 77, y + 196, "pre", size=12, color="muted", anchor="middle")
        svg.text(x + 159, y + 196, "post", size=12, color="muted", anchor="middle")
        svg.text(x + 178, y + 110, "+", size=17, anchor="middle")
        cell = 34
        for i in range(4):
            for j in range(4):
                left, top = x + 194 + cell * j, tops[0] - 6 + cell * i
                shade = svg.rect(left, top, cell - 3, cell - 3, fill="accent", stroke="none", rx=3)
                strength = f"{0.08 + 0.72 * float(mix[i, j]):.2f}"
                svg.animate(shade, {7.2: {"opacity": "0.08"}, 8.4: {"opacity": strength}})
                svg.text(left + (cell - 3) / 2, top + 20, f"{mix[i, j]:.2f}"[1:], size=11, anchor="middle")
        svg.text(x + 194, y + 196, "C: every row, column = 1", size=12, color="muted")

    paneled("lm-loop-mhc", label, 11, (760, 460),
            [(loop, (12, 0, 736), 204), (departure, (12, 200, 336), 262), (streams, (412, 200, 336), 210)])


def lm_qsa_wy_figure():
    """Attention over the blocks that score, and a linear recurrence run in parallel chunks
    (docs/concepts/language_models.md)."""
    label = ("Left, QSA. Keys are pooled into fixed blocks, a light indexer scores every complete block for "
             "the query, and attention reads only the best three and the unfinished last block. Right, GDN "
             "and KDA in chunks. Every chunk prepares at once: its decay sums restart at each document, and "
             "its compact WY triangle is solved alone. Only the small state then passes from chunk to chunk "
             "in order, and all outputs follow in parallel.")
    scores = np.array([0.22, 0.05, 0.81, 0.0, 0.34, 0.66, 0.12, 0.0, 0.93, 0.28, 0.4])
    best = set(np.argsort(-scores)[:3].tolist())

    def sparse(svg: Figure, x, y, w):
        heading(svg, x, y, "QSA: attend where the index points")
        count, foot = len(scores) + 1, y + 148
        pitch = w / count
        svg.text(x, y + 48, "ReLU(q · k) / √d, a block", size=12, color="muted")
        for b in range(count):
            left, last = x + pitch * b, b == count - 1
            taken = last or b in best
            for k in range(2 if last else 4):
                svg.rect(left + 1 + (pitch - 3) * k / 4, foot + 8, (pitch - 3) / 4 - 1, 16, fill="tint1",
                         stroke="none", rx=1)
            if not last:
                high = 84 * float(scores[b]) + 1
                bar = svg.rect(left + 2, foot - high, pitch - 4, high, fill="accent" if taken else "tint1",
                               stroke="none", rx=2)
                svg.animate(bar, {0.8 + 0.08 * b: {"transform": "scaleY(0)"},
                                  1.5 + 0.08 * b: {"transform": "scaleY(1)"}}, origin="50% 100%")
            else:
                svg.text(left + pitch / 2, foot - 6, "tail", size=11, color="muted", anchor="middle")
            if taken:
                with svg.group() as route:
                    svg.rect(left + 0.5, foot + 5, pitch - 2, 22, fill="none", stroke="accent", rx=3,
                             width=1.75)
                    svg.line(left + pitch / 2, foot + 28, x + w / 2, foot + 62, color="accent")
                svg.appear(route, 2.8)
        svg.rect(x + 60, foot + 62, w - 120, 34, fill="accent_fill", stroke="accent")
        svg.text(x + w / 2, foot + 84, "attention reads 3 blocks + tail", size=12.5, anchor="middle")

    def chunks(svg: Figure, x, y, w):
        heading(svg, x, y, "GDN, KDA: chunks, one short carry")
        gap = 16
        each = (w - 3 * gap) / 4
        stages = ((y + 50, 72, "prepare, all at once", 3.6), (y + 158, 30, "", 4.8), (y + 222, 30, "", 7.4))
        svg.text(x, y + 42, "prepare: decay sums G, WY triangle", size=12, color="muted")
        svg.text(x, y + 150, "carry: the state, in order", size=12, color="muted")
        svg.text(x, y + 214, "outputs: matmuls, all at once", size=12, color="muted")
        for c in range(4):
            left = x + (each + gap) * c
            with svg.group() as prepared:
                svg.rect(left, stages[0][0], each, stages[0][1], fill="accent_fill", stroke="accent")
                side = 44
                corner = left + (each - side) / 2
                for row in range(8):
                    svg.rect(corner, stages[0][0] + 14 + side / 8 * row, side / 8 * (row + 1), side / 8 - 0.8,
                             fill="accent", stroke="none", rx=0)
            svg.appear(prepared, stages[0][3], 0.5)
            with svg.group() as carried:
                svg.rect(left, stages[1][0], each, stages[1][1], fill="tint3", stroke="warm")
                svg.text(left + each / 2, stages[1][0] + 20, f"h{c + 1}", size=12.5, mono=True,
                         anchor="middle")
                if c:
                    middle = stages[1][0] + 15
                    svg.arrow(left - gap + 1, middle, left - 1, middle, color="warm", width=1.5)
            svg.appear(carried, stages[1][3] + 0.55 * c)
            with svg.group() as out:
                svg.rect(left, stages[2][0], each, stages[2][1], fill="accent", stroke="none")
                svg.text(left + each / 2, stages[2][0] + 20, f"chunk {c}", size=12, color="surface",
                         anchor="middle")
            svg.appear(out, stages[2][3], 0.5)

    paneled("lm-qsa-wy", label, 11, (760, 262), [(sparse, (12, 0, 336), 258), (chunks, (412, 0, 336), 264)])


def lm_packed_forks_figure():
    """Five segments in one row, two of them children of the first (docs/concepts/language_models.md)."""
    label = ("One packed row of 24 places. Segment 1 is a prompt of 7 tokens stored once, segments 2 and 3 "
             "are two completions that continue it, segment 4 is an unrelated document and 0 is padding. "
             "Positions go on from 7 in both completions and restart at 0 in segment 4. Each token reads its "
             "own segment up to itself and the whole of its parent, so the completions never see each other. "
             "A recurrence starts both children from the prompt's last state, and a short convolution from "
             "its last tokens.")
    lengths, parents = ((1, 7), (2, 5), (3, 4), (4, 5), (0, 3)), {2: 1, 3: 1}
    segments = [segment for segment, length in lengths for _ in range(length)]
    start = {segment: segments.index(segment) for segment, _ in lengths}
    size = dict(lengths)
    tints = {1: "accent_fill", 2: "tint1", 3: "tint2", 4: "tint3", 0: "surface"}

    def place(at: int) -> int:
        segment = segments[at]
        return at - start[segment] + (size[parents[segment]] if segment in parents else 0)

    def sees(at: int, key: int) -> bool:
        row, column = segments[at], segments[key]
        return bool(row) and ((column == row and key <= at) or parents.get(row) == column)

    def row(svg: Figure, x, y, w):
        heading(svg, x, y, "one row, a tree inside it")
        pitch = w / len(segments)
        size_ = 12 if w > 400 else 9.5
        for name, top, value in (("segments", y + 92, lambda at: segments[at]),
                                 ("positions", y + 146, lambda at: place(at) if segments[at] else 0)):
            svg.text(x, top - 6, name, size=12, mono=True, color="muted")
            for at, segment in enumerate(segments):
                svg.rect(x + pitch * at + 0.75, top, pitch - 1.5, 26, fill=tints[segment], rx=2)
                svg.text(x + pitch * (at + 0.5), top + 17, str(value(at)), size=size_, anchor="middle",
                         color="text" if segment else "muted")
        middle = {segment: x + pitch * (start[segment] + size[segment] / 2) for segment, _ in lengths}
        svg.text(x + w, y + 86, "padding", size=11.5, color="muted", anchor="end")
        last = x + pitch * 7
        for child, lift, at in ((2, 50, 1.0), (3, 42, 1.6)):
            with svg.group() as link:
                elbow(svg,
                      [(last - pitch / 2, y + 90), (last - pitch / 2, y + lift), (middle[child], y + lift),
                            (middle[child], y + 90)], "accent", 1.5)
            svg.appear(link, at)
        foot = y + 196
        with svg.group() as state:
            svg.text(x, foot, "recurrence: both start from the prompt's last state h7", size=12)
            svg.text(x, foot + 20, "short convolution: both read the prompt's last W − 1 tokens", size=12)
            svg.text(x, foot + 40, "segment 4 starts from nothing", size=12, color="muted")
        svg.appear(state, 5.6)
        for child in (2, 3):
            travel(svg, [(last - pitch / 2, y + 78), (last - pitch / 2, y + (50 if child == 2 else 42)),
                         (middle[child], y + (50 if child == 2 else 42)), (middle[child], y + 84)],
                   6.2 + child * 0.9 - 1.8, 7.0 + child * 0.9 - 1.8)

    def mask(svg: Figure, x, y, w):
        heading(svg, x, y, "who reads whom")
        side = min(w, 236)
        cell, top = side / 24, y + 32
        svg.rect(x, top, side, side, fill="surface", rx=3)
        for at in range(24):
            runs, key = [], 0
            while key < 24:
                end = key
                while end < 24 and sees(at, end) and segments[end] == segments[key]:
                    end += 1
                if end > key:
                    runs.append((key, end))
                key = max(end, key + 1)
            for first, end in runs:
                own = segments[first] == segments[at]
                bar = svg.rect(x + cell * first, top + cell * at + 0.5, cell * (end - first), cell - 1, rx=0,
                               fill="accent" if own else "tint1", stroke="none")
                svg.appear(bar, 2.4 + 0.1 * at, 0.2)
        for segment, _ in lengths[1:]:
            edge = cell * start[segment]
            svg.line(x, top + edge, x + side, top + edge, color="rule", width=1)
            svg.line(x + edge, top, x + edge, top + side, color="rule", width=1)
        svg.text(x, top + side + 20, "its own segment", size=12, color="accent")
        svg.text(x + side, top + side + 20, "and its parent", size=12, color="muted", anchor="end")

    paneled("lm-packed-forks", label, 11, (760, 300), [(row, (12, 0, 470), 256), (mask, (512, 0, 236), 300)])


def arch_system_overview_figure():
    """Dew from a model in Python to a served answer (docs/design/architecture.md)."""
    label = ("Dew's stack, top to bottom. You write a Flax model, an objective, a dataset and a Trainer or "
             "RunConfig. Every program passes one compile seam, OuterProgram, where FitSearch finds the "
             "configuration that fits memory. Rime builds its kernels, by default inside XLA:GPU, Stage 5, "
             "or opt-in as one CUDA graph, Stage 6; on a CPU or a TPU XLA compiles the same math. The "
             "trained state goes to lossless checkpoints, and from there or live to a server that batches "
             "requests continuously.")
    layers = (
        ("YOU WRITE", False, (("model", "Flax or dew.nn"), ("Objective", "loss, metrics"),
                              ("Dataset", "Grain, packed"), ("Trainer", "or a RunConfig"))),
        ("DEW COMPILES", True,
         (("OuterProgram", "the one compile seam"), ("FitSearch", "a rung that fits memory"),
                                ("compile cache", "kept across restarts"))),
        ("RIME BUILDS", True,
         (("Stage 5", "librime_xla.so in XLA:GPU"), ("Stage 6", "rime_cuda, one graph"),
                               ("CPU, TPU", "XLA, the same math"))),
        ("IT RUNS", False, (("training step", "one executable"), ("PlaneCodec", "lossless checkpoints"),
                            ("Server", "continuous batches"))),
    )
    for narrow in (False, True):
        width, across = (360, 2) if narrow else (760, 4)
        rows = [-(-len(parts) // across) for _, _, parts in layers]
        high, gap = 56, 30
        tall = [26 * narrow + row * (high + 8) - 8 for row in rows]
        svg = Figure(width, sum(tall) + gap * 3 + 24, seconds=10, label=label)
        y = 12
        for k, (lane, own, parts) in enumerate(layers):
            left, top = (12, y + 26) if narrow else (128, y)
            svg.text(12, y + (16 if narrow else high / 2 + 4), lane, size=11, weight=600, color="muted")
            per = across if narrow else len(parts)
            each = (width - 12 - left - 8 * (per - 1)) / per
            with svg.group() as layer:
                for i, (name, does) in enumerate(parts):
                    alone = narrow and i == len(parts) - 1 and len(parts) % 2
                    bx, by = left + (each + 8) * (i % per), top + (high + 8) * (i // per)
                    plain = not own or name in ("CPU, TPU", "compile cache")
                    svg.rect(bx, by, 2 * each + 8 if alone else each, high,
                             fill="surface" if plain else "accent_fill", stroke="rule" if plain else "accent")
                    svg.text(bx + 11, by + 23, name, size=13.5, weight=600)
                    svg.text(bx + 11, by + 43, does, size=11.5 if narrow else 12, color="muted")
            svg.appear(layer, 0.4 + 1.1 * k, 0.6)
            if k < 3:
                middle = (left + width - 12) / 2
                svg.arrow(middle, y + tall[k] + 4, middle, y + tall[k] + gap - 4, color="muted")
                travel(svg, [(middle, y + tall[k] + 2), (middle, y + tall[k] + gap - 4)], 5.2 + 0.9 * k,
                       5.8 + 0.9 * k)
            y += tall[k] + gap
        save_both(svg, "arch-system-overview", narrow)


LADDER = (("1 split", 1.62), ("2 splits", 1.38), ("4 splits", 1.24), ("keep NORMED", 1.17),
          ("keep ATTENTION", 1.11), ("head_tile", 1.05), ("in_backward", 0.93), ("gathered", 0.9))
"""Rungs of a fit ladder, as the docs order them, and the share of a device's memory each would take in the
example the figures draw."""


def arch_compile_ladder_figure():
    """A new batch shape, from a trace to an executable that fits and does not spill
    (docs/design/architecture.md)."""
    label = ("What happens when a program meets a new batch shape. OuterProgram traces the transaction with "
             "jax.jit into StableHLO. FitSearch picks a rung, XLA compiles it and reports its memory; if it "
             "is short, the search jumps to the first rung forecast to cover the shortfall. The compiled "
             "binaries are read for spills, and a config that spills is refused and lowered again. What "
             "passes is cached, and a restart starts from the cache.")
    boxes = (("jax.jit", ["traces forward", "and backward"], False),
             ("FitSearch", ["takes a rung: splits,", "remat, in_backward"], True),
             ("XLA compile", ["reports the memory", "the step needs"], False),
             ("read the ELF", ["registers and stack", "of every kernel"], True),
             ("cached", ["by computation,", "device and jaxlib"], False))
    for narrow in (False, True):
        svg = Figure(*((360, 560) if narrow else (760, 268)), seconds=11, label=label)
        each, high = (236, 78) if narrow else (128, 84)
        at = [(62, 12 + 110 * k) if narrow else (12 + 152 * k, 92) for k in range(5)]
        for k, ((title, lines, own), (x, y)) in enumerate(zip(boxes, at, strict=True)):
            with svg.group() as stage:
                svg.rect(x, y, each, high, fill="accent_fill" if own else "surface",
                         stroke="accent" if own else "rule")
                svg.text(x + 10, y + 23, title, size=13.5, weight=600)
                for i, line in enumerate(lines):
                    svg.text(x + 10, y + 44 + 18 * i, line, size=12 if narrow else 11, color="muted")
                if k:
                    if narrow:
                        svg.arrow(x + each / 2, y - 32, x + each / 2, y - 2)
                    else:
                        svg.arrow(x - 24, y + high / 2, x - 2, y + high / 2)
            svg.appear(stage, 0.3 + 0.6 * k)
        (fx, fy), (cx, cy), (ex, ey), (sx, sy) = at[1:]
        (jx, jy) = at[0]
        if narrow:
            short = [(cx + each, cy + 39), (338, cy + 39), (338, fy + 39), (fx + each + 2, fy + 39)]
            spill = [(ex, ey + 39), (20, ey + 39), (20, jy + 39), (jx - 2, jy + 39)]
            again = [(sx + each, sy + 39), (350, sy + 39), (350, jy + 39), (jx + each + 2, jy + 39)]
            labels = [(332, (fy + cy) / 2 + 44, "short", "warm", "end"),
                      (28, (jy + ey) / 2 + 44, "spills", "warm", "start"),
                      (346, jy + 31, "restart", "accent", "end")]
        else:
            short = [(cx + each / 2, cy), (cx + each / 2, 50), (fx + each / 2, 50), (fx + each / 2, fy - 2)]
            spill = [(ex + each / 2, ey + high), (ex + each / 2, 222), (jx + each / 2, 222),
                     (jx + each / 2, jy + high + 2)]
            again = [(sx + each / 2, sy), (sx + each / 2, 18), (jx + each / 2, 18), (jx + each / 2, jy - 2)]
            labels = [((fx + cx + each) / 2, 42, "short of memory: jump", "warm", "middle"),
                      ((jx + ex + each) / 2, 242, "a kernel spills: refuse its config, lower again", "warm",
                       "middle"),
                      (jx + each / 2 + 8, 34, "a restart, no compile", "accent", "start")]
        begins = (3.6, 5.6, 7.8)
        for path, label_at, begin in zip((short, spill, again), labels, begins, strict=True):
            left, line, word, color, anchor = label_at
            with svg.group() as loop:
                elbow(svg, path, color, 1.5)
                svg.text(left, line, word, size=12, weight=600, color=color, anchor=anchor)
            svg.appear(loop, begin)
            travel(svg, path, begin + 0.6, begin + 1.9, color)
        save_both(svg, "arch-compile-ladder", narrow)


def arch_rime_stages_figure():
    """One layer's composite down the two roads to a GPU, and the one to everything else
    (docs/design/architecture.md)."""
    label = ("A dew.nn layer writes its operation as a stablehlo.composite and traces its bias, gate and "
             "norm as hooks. By default it goes to XLA:GPU, Stage 5: after SPMD partitioning librime_xla.so "
             "takes the composite, certify_kernel checks the kernel and XLA launches it as a "
             "CustomKernelThunk. Where a vendor kernel is faster, or on a CPU or a TPU, XLA compiles the "
             "composite's reference body. Opt-in, Stage 6, rime_cuda compiles the whole step into one CUDA "
             "graph: a DynamicWorkHeader sets its shape, a kernel may set up while the last one ends, and "
             "NCCL runs in one order on every rank.")
    five = [("librime_xla.so", "after SPMD", True), ("certify_kernel", "optimizes, audits", True),
            ("CustomKernelThunk", "XLA launches it", False)]
    six = [("DynamicWorkHeader", "<1 µs, any shape", True), ("PDL edges", "setups overlap", True),
           ("NCCL inside", "one order, all ranks", True)]
    for narrow in (False, True):
        svg = Figure(*((360, 742) if narrow else (760, 340)), seconds=11, label=label)

        def stage(x, y, w, name, note, steps, begin, narrow=narrow, svg=svg):
            """A stage's frame and its three steps, left to right or down a phone."""
            high = 206 if narrow else 112
            svg.rect(x, y, w, high, fill="none", stroke="accent", rx=9)
            svg.text(x + 12, y + 22, name, size=14, weight=600)
            svg.text(x + w - 12, y + 22, note, size=12, color="muted", anchor="end")
            each = w - 20 if narrow else (w - 20 - 32) / 3
            for k, (title, does, own) in enumerate(steps):
                bx, by = (x + 10, y + 34 + 56 * k) if narrow else (x + 10 + (each + 16) * k, y + 36)
                with svg.group() as shown:
                    svg.rect(bx, by, each, 46 if narrow else 64, fill="accent_fill" if own else "surface",
                             stroke="accent" if own else "rule")
                    svg.text(bx + 10, by + (28 if narrow else 27), title, size=12.5 if narrow else 11.5,
                             mono=True, weight=600)
                    svg.text(*((bx + each - 10, by + 28) if narrow else (bx + 10, by + 48)), does, size=12,
                             color="muted", anchor="end" if narrow else "start")
                    if k and steps is five:
                        if narrow:
                            svg.arrow(bx + 30, by - 10, bx + 30, by - 1)
                        else:
                            svg.arrow(bx - 15, by + 32, bx - 2, by + 32)
                svg.appear(shown, begin + 0.4 * k)

        if narrow:
            box(svg, 30, 12, 300, 62, "a dew.nn layer", ["Dense, attention, a norm, a scan"])
            svg.arrow(180, 74, 180, 92)
            box(svg, 30, 94, 300, 62, "stablehlo.composite", ["rime.*, with its traced hooks"], accent=True)
            svg.arrow(180, 156, 180, 176)
            stage(30, 178, 300, "Stage 5, in XLA:GPU", "the default", five, 1.0)
            box(svg, 30, 404, 300, 81, "the reference body",
                ["a CPU, a TPU, or a shape where", "a vendor kernel is faster"])
            path = [(330, 125), (348, 125), (348, 536), (332, 536)]
            elbow(svg, [(348, 440), (332, 440)], "muted", 1.5)
            stage(30, 520, 300, "Stage 6, rime_cuda", "opt-in", six, 4.6)
            elbow(svg, path, "accent", 1.5)
            travel(svg, path, 6.6, 8.2)
        else:
            box(svg, 12, 40, 200, 81, "a dew.nn layer", ["Dense, attention,", "a norm, a scan"])
            svg.arrow(112, 121, 112, 180)
            box(svg, 12, 182, 200, 81, "composite", ["rime.*, its hooks and", "its reference body"],
                accent=True)
            x, w = 282, 466
            stage(x, 8, w, "Stage 5, inside XLA:GPU", "the default", five, 1.0)
            with svg.group() as body:
                svg.rect(x, 142, w, 48)
                svg.text(x + 12, 171, "the reference body", size=13, weight=600)
                svg.text(x + w - 12, 171, "CPU, TPU, or a faster vendor kernel", size=12.5, color="muted",
                         anchor="end")
            svg.appear(body, 3.0)
            stage(x, 216, w, "Stage 6, rime_cuda", "opt-in", six, 4.6)
            for k, (high, color) in enumerate(((76, "accent"), (166, "muted"), (284, "accent"))):
                path = [(212, 222), (248, 222), (248, high), (x + (8 if k != 1 else -2), high)]
                elbow(svg, path, color, 1.5)
                travel(svg, path, 6.2 + 1.3 * k, 7.2 + 1.3 * k, "accent" if k != 1 else "text")
        save_both(svg, "arch-rime-stages", narrow)


def checkpoints_planecodec_figure():
    """What a checkpoint does to a float, to an EMA, to weights that never change, and to a step it may not
    split (docs/guides/checkpoints.md)."""
    label = ("Four parts of a checkpoint. A float32's exponent straddles two bytes; rotated left by one bit "
             "it fills one, which compresses well, while the mantissa planes are stored as they are when a "
             "64 KiB sample shrinks less than five percent. An EMA is stored as its distance from the live "
             "weight: for the neighbors 0x3f7fffff and 0x3f800000 XOR gives 0x00ffffff, and the ordered "
             "ZigZag difference gives 2. Weights that never change are saved once under their digest and "
             "every step points at them. A save commits after a whole accumulation, with the data cursor of "
             "that same point.")
    live, average = 0x3F7FFFFF, 0x3F800000
    value = 0x3E2F1B5D

    def planes(svg: Figure, x, y, w):
        heading(svg, x, y, "rotate one bit, split by byte")
        pitch = w / 32
        turned = (value << 1 | value >> 31) & 0xFFFFFFFF
        for which, (word, top, at) in enumerate(((value, y + 52, 0.4), (turned, y + 112, 1.8))):
            svg.text(x, top - 7, "float32" if which == 0 else "rotl1", size=12, mono=True, color="muted")
            with svg.group() as bits:
                for k in range(32):
                    place = 31 - k
                    was = place if which == 0 else (place - 1) % 32
                    kind = "tint2" if was == 31 else "accent" if was >= 23 else "tint1"
                    svg.rect(x + pitch * k + 0.5, top, pitch - 1, 22, fill=kind, stroke="none", rx=1)
                    if w > 300:
                        svg.text(x + pitch * (k + 0.5), top + 15.5, str(word >> place & 1), size=9, mono=True,
                                 anchor="middle", color="surface" if kind == "accent" else "text")
            svg.appear(bits, at)
            for byte in range(1, 4):
                svg.line(x + 8 * pitch * byte, top - 3, x + 8 * pitch * byte, top + 25, color="text",
                         width=1.25)
        for first, count, name, does in ((0, 1, "exp", "zstd 1"), (1, 1, "hi", "sampled"),
                                         (2, 2, "lo", "sampled, raw")):
            left, wide = x + 8 * pitch * first, 8 * pitch * count
            with svg.group() as plane:
                svg.rect(left + 2, y + 146, wide - 4, 40, fill="accent_fill" if name == "exp" else "surface",
                         stroke="accent" if name == "exp" else "rule", rx=4)
                svg.text(left + wide / 2, y + 163, name, size=12.5, mono=True, weight=600, anchor="middle")
                svg.text(left + wide / 2, y + 179, does, size=11, color="muted", anchor="middle")
            svg.appear(plane, 2.6 + 0.3 * first)

    def deltas(svg: Figure, x, y, w):
        heading(svg, x, y, "an EMA, as its distance")

        def word(top, name, number, color, at):
            with svg.group() as line:
                svg.text(x, top + 17, name, size=12.5)
                for k in range(4):
                    part = number >> 8 * (3 - k) & 0xFF
                    svg.rect(x + 118 + 46 * k, top, 42, 25, stroke=color if part else "rule", rx=3,
                             fill="surface" if not part else "warm_fill" if color == "warm" else
                             "accent_fill" if color == "accent" else "tint1")
                    svg.text(x + 139 + 46 * k, top + 17, f"{part:02x}", size=12.5, mono=True, anchor="middle",
                             color="text" if part else "muted")
            svg.appear(line, at)

        step = (average ^ 1 << 31) - (live ^ 1 << 31)
        word(y + 36, "live weight", live, "rule", 3.6)
        word(y + 67, "EMA, one up", average, "rule", 3.9)
        word(y + 108, "XOR", live ^ average, "warm", 4.8)
        word(y + 139, "ZigZag", step << 1 ^ step >> 63, "accent", 5.6)
        svg.appear(svg.text(x, y + 184, "three zero bytes: planes of zeros", size=12, color="accent"), 6.2)

    def frozen(svg: Figure, x, y, w):
        heading(svg, x, y, "what never changes, saved once")
        each = (w - 20) / 3
        store = y + 124
        svg.rect(x + 50, store, w - 100, 44, fill="accent_fill", stroke="accent")
        svg.text(x + w / 2, store + 19, "frozen/<digest>", size=12.5, mono=True, weight=600, anchor="middle")
        svg.text(x + w / 2, store + 36, "base, towers, constants", size=11.5, color="muted", anchor="middle")
        for k in range(3):
            left = x + (each + 10) * k
            with svg.group() as saved:
                svg.rect(left, y + 36, each, 48)
                svg.text(left + each / 2, y + 56, f"step {1000 * (k + 1)}", size=12.5, weight=600,
                         anchor="middle")
                svg.text(left + each / 2, y + 74, "what trains", size=11.5, color="muted", anchor="middle")
                svg.arrow(left + each / 2, y + 84, x + w / 2 + 70 * (k - 1), store - 2, color="accent")
            svg.appear(saved, 6.4 + 0.5 * k)

    def commit(svg: Figure, x, y, w):
        heading(svg, x, y, "a commit keeps step and data together")
        each, top = (w - 9 * 4) / 10, y + 62
        for k in range(10):
            left = x + (each + 4) * k
            done = k < 8
            with svg.group() as part:
                svg.rect(left, top, each, 28, fill="accent_fill" if done else "surface",
                         stroke="accent" if done else "rule", rx=3)
                svg.text(left + each / 2, top + 18, str(k % 4 + 1), size=11.5, anchor="middle",
                         color="text" if done else "muted")
            svg.appear(part, 7.4 + 0.15 * k, 0.2)
        svg.text(x, y + 54, "micro-batches, 4 to a step", size=12, color="muted")
        for cut in (4, 8):
            edge = x + (each + 4) * cut - 2
            with svg.group() as line:
                svg.line(edge, top - 3, edge, top + 52, color="accent", width=2)
                svg.text(edge - 6, top + 48, "commit", size=12, weight=600, color="accent", anchor="end")
            svg.appear(line, 8.4 + 0.5 * (cut // 8))
        svg.text(x, y + 142, "TrainState, record cursor, batch digest", size=12.5)
        svg.text(x, y + 161, "a resume reads the very next record", size=12, color="muted")

    paneled("checkpoints-planecodec", label, 11, (760, 392),
            [(planes, (12, 0, 336), 204), (deltas, (412, 0, 336), 204), (frozen, (12, 206, 336), 186),
             (commit, (412, 206, 336), 180)])


def perf_fitsearch_inbackward_figure():
    """The rungs a memory shortfall jumps over, and the gradient tree that never forms
    (docs/guides/performance.md)."""
    label = ("Left, FitSearch. Each bar is the memory a rung of the ladder would take, against what the "
             "device has. The first compile, one split, comes back short; the traced LiveProfile forecasts "
             "every other rung, so the search jumps over those that cannot cover the shortfall to "
             "in_backward, whose compile fits and whose binary shows no spill. Right, memory through one "
             "backward pass of eight layers. Standard autodiff holds every layer's gradient until the "
             "optimizer runs; in_backward updates each layer as its gradient arrives and frees it, so the "
             "peak falls by almost a copy of the parameters.")
    layers = 8

    def ladder(svg: Figure, x, y, w):
        heading(svg, x, y, "one miss, then the rung that fits")
        left, span = x + 112, w - 118
        limit = left + span / 1.7
        for k, (name, share) in enumerate(LADDER):
            top = y + 36 + 23 * k
            fits = share < 1
            compiled = k in (0, 6)
            svg.text(x, top + 13, name, size=12, color="text" if compiled else "muted")
            forecast = svg.rect(left, top, span * share / 1.7, 17, fill="surface", stroke="muted", rx=3)
            svg.appear(forecast, 2.0 if k else 0.3, 0.3)
            if compiled:
                bar = svg.rect(left, top, span * share / 1.7, 17, fill="accent" if fits else "warm",
                               stroke="none", rx=3)
                svg.animate(bar, {0.4 + 3.2 * bool(k): {"transform": "scaleX(0)"},
                                  1.2 + 3.2 * bool(k): {"transform": "scaleX(1)"}}, origin="0% 50%")
        svg.line(limit, y + 30, limit, y + 222, color="text", width=1.75)
        svg.text(limit + 5, y + 233, "HBM", size=12, color="muted")
        jump = [(x + w - 4, y + 45), (x + w + 3, y + 45), (x + w + 3, y + 183), (x + w - 46, y + 183)]
        with svg.group() as jumped:
            elbow(svg, jump, "accent", 1.5)
        svg.appear(jumped, 2.8)
        travel(svg, jump, 3.0, 3.6)
        svg.appear(svg.text(x, y + 250, "2 compiles, no spill in the ELF", size=12.5, color="accent"), 5.0)

    def memory(svg: Figure, x, y, w):
        heading(svg, x, y, "the gradient tree that never forms")
        left, foot, tall = x + 4, y + 212, 128
        span = w - 8
        base, whole = 0.56, 1.0
        steps = np.arange(layers + 1) / layers

        def at(share, high):
            return left + span * share, foot - tall * high / 1.05

        # Weights and moments stay; activations fall as the backward walks down.
        held = [(s * 0.8, base + 0.16 * (1 - s) + 0.33 * s) for s in steps]
        alone = []
        for k in range(layers):
            s = k / layers
            level = base + 0.16 * (1 - s)
            alone += [(s * 0.8, level), (s * 0.8 + 0.02, level + 0.33 / layers),
                      ((s + 0.8 / layers) * 0.8, level + 0.33 / layers), ((s + 0.9 / layers) * 0.8, level)]
        alone += [(0.8, base), (1.0, base)]
        standard = [at(*point) for point in [*held, (0.92, held[-1][1]), (0.94, base), (1.0, base)]]
        svg.rect(left, foot - tall * base / 1.05, span, tall * base / 1.05, fill="tint1", stroke="none", rx=2)
        svg.text(left + 10, foot - 14, "weights and optimizer moments", size=12)
        svg.draw(svg.polyline(standard, color="warm", width=2.25), 5.4, 7.6)
        svg.draw(svg.polyline([at(*point) for point in alone], color="accent", width=2), 7.8, 9.8)
        svg.line(left, foot, left + span, foot, color="rule")
        svg.text(left, foot + 18, "layer 7", size=12, color="muted")
        svg.text(left + span * 0.8, foot + 18, "layer 0", size=12, color="muted", anchor="end")
        svg.text(left + span, foot + 18, "update", size=12, color="muted", anchor="end")
        svg.appear(svg.text(left + span * 0.9, at(0, whole)[1] + 1, "every gradient held", size=12.5,
                            color="warm", anchor="end"), 7.4)
        svg.text(left, y + 46, "memory", size=12, color="muted")
        svg.appear(svg.text(x, y + 250, "in_backward: update a layer, free it; keep L norms", size=12.5,
                            color="accent"), 9.4)

    paneled("perf-fitsearch-inbackward", label, 12, (760, 262),
            [(ladder, (12, 0, 332), 266), (memory, (412, 0, 336), 262)])


def perf_ratio_weighted_figure():
    """Two micro-batches with unequal tokens, averaged and pooled (docs/guides/performance.md)."""
    label = ("Two packed micro-batches. The first holds 120 real tokens at a mean loss of 2.0, the second 40 "
             "at 4.0. Averaging the two means gives 3.0, and each token of the second weighs three times one "
             "of the first. Ratio carries the totals, 240 and 160, and the masses, 120 and 40, and divides "
             "once: 400 over 160 is 2.5, the loss and the gradient of the whole batch in one pass. Weighted "
             "does so for every term of an objective, each by its own mass.")
    masses, means = (120, 40), (2.0, 4.0)
    totals = [mass * mean for mass, mean in zip(masses, means, strict=True)]
    naive, pooled = sum(means) / 2, sum(totals) / sum(masses)

    def batches(svg: Figure, x, y, w):
        heading(svg, x, y, "two micro-batches of 160 places")
        across = 40 if w > 400 else 20
        pitch = w / across
        top = y + 32
        for k, (mass, mean) in enumerate(zip(masses, means, strict=True)):
            rows = 160 // across
            svg.text(x, top + 13, f"{mass} real tokens", size=12.5, weight=600,
                     color="accent" if k == 0 else "text")
            svg.text(x + w, top + 13, f"mean loss {mean:.1f}, total {totals[k]:.0f}", size=12.5,
                     color="muted", anchor="end")
            for row in range(rows):
                real = min(across, max(0, mass - across * row))
                high = top + 20 + 9 * row
                svg.line(x, high + 4, x + w, high + 4, color="rule", width=7, dash=f"{pitch - 1.5:g} 1.5")
                if real:
                    fill = svg.line(x, high + 4, x + pitch * real - 1.5, high + 4,
                                    color="accent" if k == 0 else "text",
                                    width=7, dash=f"{pitch - 1.5:g} 1.5")
                    svg.appear(fill, 0.4 + 1.0 * k + 0.08 * row, 0.2)
            top += 34 + 9 * rows

    def outcome(title, color, formula, value, weights, at) -> Panel:
        def draw(svg: Figure, x, y, w):
            fill = "warm_fill" if color == "warm" else "accent_fill"
            svg.rect(x, y + 6, w, 150, fill="none", stroke=color, rx=9)
            svg.text(x + 14, y + 30, title, size=14, weight=600, color=color)
            with svg.group() as result:
                svg.text(x + 14, y + 56, formula, size=12.5, mono=True, color="muted")
                svg.rect(x + w - 74, y + 16, 60, 30, fill=fill, stroke=color, rx=5)
                svg.text(x + w - 44, y + 37, f"{value:.1f}", size=16, weight=600, anchor="middle")
            svg.appear(result, at)
            svg.text(x + 14, y + 84, "what one token weighs", size=12, color="muted")
            for k, weight in enumerate(weights):
                top = y + 92 + 27 * k
                svg.text(x + 14, top + 15, f"batch {k + 1}", size=12)
                bar = svg.rect(x + 74, top + 3, (w - 160) * weight / (1 / 80), 15, fill=color, stroke="none",
                               rx=3)
                svg.animate(bar, {at + 0.8: {"transform": "scaleX(0)"}, at + 1.7: {"transform": "scaleX(1)"}},
                            origin="0% 50%")
                svg.text(x + w - 14, top + 15, f"1/{1 / weight:.0f}", size=12.5, mono=True, anchor="end")
        return draw

    wrong = outcome("mean of means", "warm", "(2.0 + 4.0) / 2", naive, [1 / (2 * mass) for mass in masses],
                    3.0)
    right = outcome("Ratio(total, mass)", "accent", "(240 + 160) / (120 + 40)", pooled, [1 / sum(masses)] * 2,
                    5.8)

    def terms(svg: Figure, x, y, w):
        wide = w > 400
        svg.text(x, y + 18, "Weighted: every term by its own mass, one division each", size=12.5)
        names = ["cross-entropy / tokens", "MTP / shifted tokens", "router loss / rows",
                 "z-loss / its own mass"]
        chips(svg, x, y + 28, w, names, 4 if wide else 2, start=8.0, fill="accent_fill", stroke="accent",
              size=11.5)

    paneled("perf-ratio-weighted", label, 11, (760, 394),
            [(batches, (12, 0, 736), 262), (wrong, (12, 168, 360), 164), (right, (388, 168, 360), 164),
             (terms, (12, 330, 736), 100)])


CONCEPTS = {"engine-lowering": engine_lowering_figure,
            "engine-lowering-pipeline": engine_lowering_pipeline_figure,
            "engine-fusion": engine_fusion_figure, "engine-cost": engine_cost_figure,
            "engine-graph": engine_graph_figure, "dlm-masks": dlm_masks_figure,
            "dlm-unmasking": dlm_unmasking_figure, "inference-kv-prefix": inference_kv_prefix_figure,
            "inference-spec-loop": inference_spec_loop_figure, "lm-loop-mhc": lm_loop_mhc_figure,
            "lm-qsa-wy": lm_qsa_wy_figure, "lm-packed-forks": lm_packed_forks_figure,
            "arch-system-overview": arch_system_overview_figure,
            "arch-compile-ladder": arch_compile_ladder_figure,
            "arch-rime-stages": arch_rime_stages_figure,
            "checkpoints-planecodec": checkpoints_planecodec_figure,
            "perf-fitsearch-inbackward": perf_fitsearch_inbackward_figure,
            "perf-ratio-weighted": perf_ratio_weighted_figure}
