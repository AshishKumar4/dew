"""Draw the docs' and the tutorials' figures.

The docs' figures come in a light and a dark variant. The tutorials' figures
are one file each, whose colors follow the theme of the page that shows them
(dew.figures), and most of them animate.

The sharding and diffusion figures are computed by Dew itself: the mesh
figure reads the placements `MeshSpec.build`, `Layout` and `batch_shardings`
give on eight simulated CPU devices, and the diffusion figure noises an
image with the rates of the `Cosine` and `Flow` presets. The data and
training-step figures draw the order of calls in `Trainer.fit`
(src/dew/training/trainer.py) and in its compiled step
(src/dew/training/transaction.py). The RLVR figures score replies to the
GSM8K question of tutorials/10-rl-with-verifiable-rewards.ipynb, and take
their advantages and clipped objective from dew.rl.

    XLA_FLAGS=--xla_force_host_platform_device_count=8 JAX_PLATFORMS=cpu \
        python docs/assets/figures.py [NAME_PREFIX ...]
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageFilter

from dew.diffusion.presets import EDM, Cosine, Flow
from dew.distributed.batches import batch_shardings
from dew.figures import THEMES, Figure
from dew.nn.backbones import CausalTransformer, Mixture
from dew.rl import clipped_surrogate_terms, group_advantage, k3_kl
from dew.training import Layout, MeshSpec

HERE = Path(__file__).resolve().parent


def box(svg: Figure, x, y, w, h, title, lines=(), accent=False):
    svg.rect(x, y, w, h, fill="accent_fill" if accent else "surface", stroke="accent" if accent else "rule")
    svg.text(x + 12, y + 23, title, size=14, mono=True, weight=600)
    for i, line in enumerate(lines):
        svg.text(x + 12, y + 45 + 19 * i, line, size=13, color="muted")


def mesh_figure():
    """A (data=2, fsdp=2, tensor=2) mesh, a batch and an MLP kernel placed on it."""
    mesh = MeshSpec(fsdp=2, tensor=2).build()
    ids = np.vectorize(lambda d: d.id)(mesh.devices)  # (data, expert, fsdp, tensor, sequence, stage)
    coords = {int(ids[d, 0, f, k, 0, 0]): (d, f, k) for d in range(2) for f in range(2) for k in range(2)}

    model = CausalTransformer(vocab_size=512, emb_features=256, num_layers=1,
                              num_heads=4, mlp_features=1024, max_seq_len=64)
    shapes = jax.eval_shape(lambda: model.init(jax.random.key(0), jnp.zeros((1, 64), jnp.int32)))
    kernel_shape = shapes["params"]["layers_0"]["mlp"]["up_proj"]["kernel"].shape
    kernel = Layout().shardings(mesh, shapes)["params"]["layers_0"]["mlp"]["up_proj"]["kernel"]
    batch = batch_shardings(mesh, {"text": np.zeros((16, 65), np.int32)})["text"]

    def holders(sharding, shape):
        """Map each distinct block (as index tuples) to the devices that hold it."""
        blocks: dict[tuple, list[int]] = {}
        for device, index in sharding.devices_indices_map(shape).items():
            key = tuple((s.start or 0, s.stop if s.stop is not None else n) for s, n in zip(index, shape))
            blocks.setdefault(key, []).append(device.id)
        return blocks

    batch_blocks = holders(batch, (16, 65))
    kernel_blocks = holders(kernel, kernel_shape)

    for variant, t in THEMES.items():
        svg = Figure(760, 540, palette=t)
        # The mesh: data picks the panel, fsdp the row, tensor the column.
        svg.text(24, 30, "MeshSpec(fsdp=2, tensor=2) on 8 devices", size=14, weight=600)
        svg.text(24, 50, "data takes the rest: 8 / (2 × 2) = 2", size=13, color="muted")
        for d in range(2):
            ox, oy = 24 + d * 172, 80
            svg.text(ox, oy - 8, f"data {d}", size=13, color="muted")
            for f in range(2):
                for k in range(2):
                    device = next(i for i, c in coords.items() if c == (d, f, k))
                    x, y = ox + k * 80, oy + f * 64
                    svg.rect(x, y, 74, 56, fill=f"tint{2 * f + k}", stroke="rule")
                    svg.text(x + 37, y + 25, f"device {device}", size=13, mono=True, anchor="middle", weight=600)
                    svg.text(x + 37, y + 44, f"f{f} t{k}", size=12, color="muted", anchor="middle")
        svg.text(24, 228, "f = fsdp index, t = tensor index", size=13, color="muted")

        # The batch: rows split over data and fsdp; tensor pairs hold the same rows.
        bx, by = 400, 80
        svg.text(bx, 30, "batch: text (16, 65) int32", size=14, weight=600)
        svg.text(bx, 50, "rows over (data, expert, fsdp)", size=13, color="muted")
        for (rows, _), devices in sorted(batch_blocks.items()):
            y = by + rows[0] * 8
            f = coords[devices[0]][1]
            svg.rect(bx, y, 336, 29, fill=f"tint{2 * f}", rx=3)
            svg.text(bx + 12, y + 20, f"rows {rows[0]}–{rows[1] - 1}", size=13, mono=True)
            svg.text(bx + 324, y + 20, "devices " + ", ".join(map(str, sorted(devices))), size=13,
                     color="muted", anchor="end")
        svg.text(bx, 228, "Both devices of a tensor pair hold the same rows.", size=13, color="muted")

        # The kernel: (embed, mlp) split fsdp × tensor; each block on one device per data index.
        kx, ky = 24, 300
        svg.text(kx, 280, f"MLP up_proj kernel {kernel_shape}, PartitionSpec{tuple(kernel.spec)}",
                 size=14, weight=600)
        for (rows, cols), devices in sorted(kernel_blocks.items()):
            f, k = coords[devices[0]][1], coords[devices[0]][2]
            x, y = kx + (cols[0] // 512) * 216, ky + (rows[0] // 128) * 76
            svg.rect(x, y, 208, 70, fill=f"tint{2 * f + k}", rx=3)
            svg.text(x + 12, y + 26, f"[{rows[0]}:{rows[1]}, {cols[0]}:{cols[1]}]", size=13, mono=True)
            svg.text(x + 12, y + 50, "devices " + ", ".join(map(str, sorted(devices))), size=13,
                     color="muted")
        svg.text(476, 326, "Rows (embed) split over fsdp,", size=13, color="muted")
        svg.text(476, 346, "columns (mlp) over tensor.", size=13, color="muted")
        svg.text(476, 376, "Each block is held by one", size=13, color="muted")
        svg.text(476, 396, "device of each data index.", size=13, color="muted")
        svg.text(24, 500, "Placements read from MeshSpec.build, Layout().shardings and batch_shardings",
                 size=13, color="muted")
        svg.text(24, 520, "(dew.training) on 8 simulated CPU devices.", size=13, color="muted")
        svg.save(HERE / f"mesh-{variant}.svg")


def training_step_figure():
    """The order of work in Trainer.fit and in one compiled step."""
    for variant, t in THEMES.items():
        svg = Figure(760, 610, palette=t)
        svg.text(24, 30, "Trainer.fit(dataset, steps=...)", size=15, mono=True, weight=600)
        box(svg, 24, 50, 224, 86, "Trainer.place()", ["init or restore TrainState,", "placed on the mesh"])
        box(svg, 24, 162, 224, 86, "dataset.train(partition)", ["this process's rows of", "every global batch"])
        box(svg, 24, 274, 224, 86, "DevicePrefetchIterator", ["shard_batch: host arrays", "to one global jax.Array"])
        svg.arrow(136, 136, 136, 160)
        svg.arrow(136, 248, 136, 272)

        # The compiled step.
        svg.rect(272, 50, 464, 360, fill="raised", stroke="accent", rx=10)
        svg.text(288, 74, "compiled step (jax.jit), once per step", size=14, weight=600, color="accent")
        box(svg, 288, 90, 432, 66, "objective.loss(variables, batch, step)",
            ["→ Ratio(total, mass), Aux(metrics)"], accent=True)
        box(svg, 288, 172, 432, 66, "gradient", ["of the mean over the accumulation window"])
        box(svg, 288, 254, 432, 66, "optimizer.update, dew.optim.stepped",
            ["when the window closes"])
        box(svg, 288, 336, 432, 62, "ema_update", ["of the leaves objective.ema selects"])
        for y in (156, 238, 320):
            svg.arrow(504, y, 504, y + 15)
        svg.arrow(248, 93, 286, 110)
        svg.arrow(248, 317, 286, 130)

        # After the step, on the host.
        svg.arrow(504, 410, 504, 452)
        svg.text(24, 446, "then, on the host, between steps", size=14, weight=600)
        rows = [("log_every", "loss, metrics, speed"), ("eval_every", "evaluate on val"),
                ("checkpoint_every", "state, data position")]
        for i, (name, what) in enumerate(rows):
            box(svg, 24 + i * 242, 462, 228, 66, name, [what])
        svg.text(24, 568, "TrainState holds params, opt_state, ema, key and three counters:", size=13,
                 color="muted")
        svg.text(24, 588, "step counts attempts, microstep accepted microbatches, updates optimizer updates.",
                 size=13, color="muted")
        svg.save(HERE / f"training-loop-{variant}.svg")


def data_figure():
    """A Dataset's iterators, the process's share and the global batch."""
    for variant, t in THEMES.items():
        svg = Figure(760, 390, palette=t)
        box(svg, 24, 24, 280, 104, "Dataset", ["train(partition) → iterator", "val(partition) → one pass",
                                               "records, batch"])
        box(svg, 456, 24, 280, 104, "DataPartition", ["index, count: which share of", "every global batch",
                                                      "this process reads"])
        box(svg, 24, 196, 280, 104, "host batch", ['{"text": (B / count, S)}', "NumPy arrays,",
                                                   "one dict per step"])
        box(svg, 456, 196, 280, 104, "global batch", ["jax.Array (B, S)", "rows split over",
                                                      "data × expert × fsdp"], accent=True)
        svg.arrow(304, 76, 454, 76)
        svg.arrow(456, 128, 306, 196)
        svg.arrow(304, 248, 454, 248)
        svg.text(380, 66, "DataPartition.of(mesh)", size=12, mono=True, color="muted", anchor="middle")
        svg.text(400, 170, "next(train(partition))", size=12, mono=True, color="muted")
        svg.text(380, 238, "shard_batch", size=12, mono=True, color="muted", anchor="middle")
        svg.text(24, 336, "One process: DataPartition() reads every row; the host batch is the global batch.",
                 size=13, color="muted")
        svg.text(24, 358, "Several processes: each reads B / count rows of every step, and", size=13,
                 color="muted")
        svg.text(24, 378, "jax.make_array_from_process_local_data joins them.", size=13, color="muted")
        svg.save(HERE / f"data-pipeline-{variant}.svg")


def diffusion_figure():
    """x_t = alpha_t x_0 + sigma_t epsilon at six times, with the rates of two presets."""
    tile = Image.open(HERE / "gallery/heun.png").convert("RGB").crop((267, 502, 463, 698))
    x0 = np.asarray(tile.resize((64, 64), Image.BILINEAR), np.float32) / 127.5 - 1
    eps = np.asarray(jax.random.normal(jax.random.key(0), x0.shape))
    cosine, flow = Cosine()().schedule, Flow()().schedule
    fractions = np.linspace(0, 1, 6)

    def noised(schedule, fraction):
        alpha, sigma = (float(v) for v in schedule.rates(jnp.asarray(fraction * schedule.T)))
        x = alpha * x0 + sigma * eps
        return alpha, sigma, np.clip((x + 1) * 127.5, 0, 255).astype(np.uint8)

    for variant, t in THEMES.items():
        svg = Figure(760, 700, palette=t)
        for row, (name, schedule) in enumerate([("Cosine()", cosine), ("Flow()", flow)]):
            y = 30 + row * 200
            svg.text(24, y, f"{name}, T = {schedule.T:g}", size=14, mono=True, weight=600)
            for i, fraction in enumerate(fractions):
                alpha, sigma, image = noised(schedule, fraction)
                x = 24 + i * 120
                svg.image(x, y + 12, 112, image)
                svg.text(x + 56, y + 146, f"t = {fraction * schedule.T:g}", size=13, mono=True, anchor="middle")
                svg.text(x + 56, y + 165, f"α {alpha:.2f}  σ {sigma:.2f}", size=12, color="muted",
                         anchor="middle")

        # alpha_t and sigma_t against t / T for both presets.
        px, py, pw, ph = 24, 444, 280, 220
        svg.text(px, py - 14, "α and σ against t / T", size=14, weight=600)
        svg.rect(px, py, pw, ph, fill="raised", rx=4)
        grid = np.linspace(0, 1, 101)
        for schedule, dash in [(cosine, None), (flow, "5 4")]:
            rates = np.array([[float(v) for v in schedule.rates(jnp.asarray(g * schedule.T))] for g in grid])
            for column, color in [(0, "accent"), (1, "muted")]:
                svg.polyline([(px + g * pw, py + ph - r * ph) for g, r in zip(grid, rates[:, column])],
                             color=color, dash=dash)
        svg.text(px, py + ph + 20, "0", size=12, color="muted")
        svg.text(px + pw, py + ph + 20, "1", size=12, color="muted", anchor="end")
        legend = ["α: accent, σ: grey", "solid: Cosine(), dashed: Flow()", "",
                  "Each image is α x₀ + σ ε with the same ε,", "at the rates schedule.rates(t) returns.",
                  "", "x₀ is a 64 × 64 image sampled from a model", "trained with Dew, scaled to [-1, 1]."]
        for i, line in enumerate(legend):
            svg.text(340, py + 20 + 22 * i, line, size=13, color="muted")
        svg.save(HERE / f"diffusion-forward-{variant}.svg")


def moe_routing_figure():
    """The router's choices in a tiny mixture decoder, read from its sown `router` collection."""
    model = CausalTransformer(vocab_size=32, emb_features=16, num_layers=2, num_heads=2,
                              mlp_features=32, max_seq_len=64, mixture=Mixture(experts=4, top_k=2),
                              dtype=jnp.float32)
    tokens = jax.random.randint(jax.random.key(1), (1, 64), 0, 32)
    variables = model.init(jax.random.key(0), tokens)
    _, sown = model.apply(variables, tokens, mutable=["router"])
    layers = []
    for name in ("layers_0", "layers_1"):
        gate = sown["router"][name]["mlp"]["gate"]
        indices, scores = np.asarray(gate["indices"][0][0]), np.asarray(gate["scores"][0][0])
        chosen = np.take_along_axis(scores, indices, axis=-1)
        layers.append((indices, chosen / chosen.sum(-1, keepdims=True)))
    shown = 22
    for variant, t in THEMES.items():
        svg = Figure(760, 490, palette=t)
        svg.text(20, 30, 'mixture={"experts": 4, "top_k": 2}, layer 0', size=14, mono=True, weight=600)
        svg.text(20, 52, f"The router's choices for the first {shown} of 64 tokens.", size=13,
                 color="muted")
        indices, weights = layers[0]
        cell, x0, y0 = 28, 100, 70
        for expert in range(4):
            svg.text(x0 - 10, y0 + expert * (cell + 4) + 19, f"expert {expert}", size=12, mono=True,
                     anchor="end", color="muted")
            for token in range(shown):
                x, y = x0 + token * cell, y0 + expert * (cell + 4)
                hit = np.nonzero(indices[token] == expert)[0]
                if hit.size:
                    svg.rect(x, y, cell - 2, cell, fill=f"tint{expert}", rx=3)
                    svg.text(x + (cell - 2) / 2, y + 19, f"{weights[token, hit[0]]:.2f}"[1:], size=12,
                             mono=True, anchor="middle")
                else:
                    svg.rect(x, y, cell - 2, cell, fill="surface", rx=3)
        for token in range(0, shown, 4):
            svg.text(x0 + token * cell + (cell - 2) / 2, y0 + 4 * (cell + 4) + 16, str(token), size=12,
                     mono=True, anchor="middle", color="muted")
        svg.text(x0, y0 + 4 * (cell + 4) + 36, "token position", size=12, color="muted")

        # Tokens per expert over all 64 tokens, per layer.
        by, bh = 300, 80
        svg.text(20, by - 26, "Tokens routed to each expert: 64 tokens × top 2 = 128 slots", size=14,
                 weight=600)
        for layer, (indices, _) in enumerate(layers):
            counts = np.bincount(indices.ravel(), minlength=4)
            lx = 100 + layer * 330
            for expert, count in enumerate(counts):
                h = bh * count / 64
                x = lx + expert * 60
                svg.rect(x, by + bh - h, 44, h, fill=f"tint{expert}", rx=3)
                svg.text(x + 22, by + bh - h - 6, str(int(count)), size=13, mono=True, anchor="middle")
                svg.text(x + 22, by + bh + 18, f"e{expert}", size=12, mono=True, anchor="middle",
                         color="muted")
            svg.text(lx, by + bh + 42, f"layer {layer}", size=13, mono=True)
        svg.text(20, 455, "Cell numbers: the token's normalized routing weight for that expert.",
                 size=13, color="muted")
        svg.text(20, 476, "Read from the 'router' collection of a fresh init: random weights and tokens, "
                 "so the load is uneven.", size=13, color="muted")
        svg.save(HERE / f"moe-routing-{variant}.svg")


def post_training_figure():
    """The data each post-training objective reads, from dew.data, dew.objectives.rl and pack."""
    for variant, t in THEMES.items():
        svg = Figure(760, 372, palette=t)
        lanes = [
            ("SFT", "Chat", ["conversations, rendered by", "the chat template"],
             "text, text_roles", ["[B, L + 1]"], "LMObjective", ["loss_role=Role.ASSISTANT"]),
            ("DPO", "Preferences", ["chosen, rejected and", "their completion masks"],
             "input_ids", ["completion_mask, halves", "windows [B, 2S + finals]"], "DPOObjective",
             ["policy against the frozen", "reference in TrainState.ema"]),
            ("GRPO", "Prompts", ["left-padded prompt,", "prompt_length, reward fields"],
             "PolicyCollector → pack", ["G completions per prompt,", "reward → advantages"],
             "GRPOObjective", ["clipped ratio + beta · KL", "to the reference in .ema"]),
        ]
        for row, (name, source, source_lines, fields, field_lines, objective, objective_lines) in enumerate(lanes):
            y = 20 + row * 104
            svg.text(20, y + 45, name, size=14, mono=True, weight=600)
            box(svg, 70, y, 200, 84, source, source_lines)
            box(svg, 290, y, 210, 84, fields, field_lines)
            box(svg, 520, y, 220, 84, objective, objective_lines, accent=True)
            svg.arrow(270, y + 42, 288, y + 42)
            svg.arrow(500, y + 42, 518, y + 42)
        # GRPO samples with the policy it trains.
        svg.polyline([(630, 312), (630, 336), (395, 336)], color="muted", width=1.25)
        svg.arrow(395, 336, 395, 314)
        svg.text(512, 360, "the current policy samples the next batch", size=13, color="muted",
                 anchor="middle")
        svg.save(HERE / f"post-training-{variant}.svg")


# The task of tutorials/10: a GSM8K question (the first of its training split), four of a model's
# replies, and the answer each puts in \boxed{}, which the checker compares with the reference, 72.
QUESTION = ("Natalia sold 48", "clips in April and", "half as many in", "May. How many did", "she sell in all?")
REPLIES = (("48/2 = 24, 48+24 =", "72"), ("48×2 = 96, 48+96 =", "144"), ("April 48, May 24:", "72"),
           ("half of 48 is", "24"))
TRUTH = "72"


def save_both(svg: Figure, name: str, narrow: bool):
    """A figure's wide layout is <name>.svg, which notebooks embed; the site swaps in <name>-narrow.svg
    on a phone."""
    svg.save(HERE / f"{name}{'-narrow' if narrow else ''}.svg")


def reply_row(svg: Figure, x, y, width, text, answer, fill, size=13):
    """One reply: its working, then the answer it boxes, in a chip at the row's end."""
    svg.rect(x, y, width, 30, fill="surface", stroke="rule", rx=6)
    svg.text(x + 10, y + 20, text, size=size, mono=True, color="muted")
    chip = 12 + 9 * len(answer)
    svg.rect(x + width - chip - 4, y + 4, chip, 22, fill=fill, stroke="none" if fill != "surface" else "rule",
             rx=4)
    svg.text(x + width - 4 - chip / 2, y + 20, answer, size=size + 1, mono=True, weight=600, anchor="middle")


def rlvr_loop_figure():
    """The loop: the policy writes several replies, the checker scores them, and the update makes the
    replies that beat their group more likely."""
    rewards = np.array([float(answer == TRUTH) for _, answer in REPLIES], np.float32)
    advantages = np.asarray(group_advantage(jnp.asarray(rewards), len(REPLIES)))
    after = np.exp(0.6 * advantages) / np.exp(0.6 * advantages).sum()
    label = ("The policy writes four replies to a maths question, a checker compares each boxed answer with "
             "the reference, and the update makes the replies that scored above the group's mean more likely.")
    for narrow in (False, True):
        # Where each part sits in the wide (left to right) and narrow (top to bottom) layouts.
        width, height = (360, 420) if narrow else (720, 316)
        card_x, card_y = (12, 30) if narrow else (14, 92)
        box_x, box_y = (196, 14) if narrow else (172, 86)
        rows_x, rows_y, row_step, row_w = (30, 196, 44, 198) if narrow else (360, 44, 58, 196)
        checker_x, checker_w, reward_x = (236, 56, 344) if narrow else (572, 58, 700)
        svg = Figure(width, height, seconds=11, label=label)
        svg.rect(0.5, 0.5, width - 1, height - 1, fill="surface", rx=10)
        svg.text(card_x, card_y - 10, "question", size=13, color="muted")
        svg.rect(card_x, card_y, 140 if not narrow else 160, 106, fill="raised", stroke="rule", rx=6)
        for k, line in enumerate(QUESTION):
            svg.text(card_x + 9, card_y + 21 + 19 * k, line, size=12.5)
        if narrow:
            svg.arrow(card_x + 162, card_y + 53, box_x - 4, card_y + 53)
        else:
            svg.arrow(card_x + 142, card_y + 53, box_x - 4, card_y + 53)
        svg.rect(box_x, box_y, 124, 140 if not narrow else 124, fill="raised", stroke="accent", rx=8)
        svg.text(box_x + 62, box_y + 24, "policy", size=15, weight=600, anchor="middle")
        svg.text(box_x + 62, box_y + 44, "P(reply)", size=12, color="muted", anchor="middle")
        bars_y = box_y + (54 if narrow else 60)
        for k, letter in enumerate("abcd"):
            x = box_x + 18 + k * 24
            svg.rect(x, bars_y, 16, 46, fill="rule", stroke="none", rx=2)
            column = svg.rect(x, bars_y, 16, 46, fill="accent", stroke="none", rx=2)
            svg.animate(column, {6.4: {"transform": "scaleY(0.25)"},
                                 7.6: {"transform": f"scaleY({after[k]:.3f})"}}, origin="50% 100%")
            svg.text(x + 8, bars_y + 64, letter, size=12, mono=True, color="muted", anchor="middle")
        svg.text(rows_x, rows_y - 14, "replies", size=13, color="muted")
        svg.text(reward_x, rows_y - 14, "reward", size=13, color="muted", anchor="end")
        rows_end = rows_y + 3 * row_step + 30
        with svg.group() as checker:
            svg.rect(checker_x, rows_y, checker_w, rows_end - rows_y, fill="raised", stroke="text", rx=8)
            svg.text(checker_x + checker_w / 2, (rows_y + rows_end) / 2 - 4, "= 72 ?", size=12, mono=True,
                     anchor="middle")
            svg.text(checker_x + checker_w / 2, (rows_y + rows_end) / 2 + 14, "checker", size=11, color="muted",
                     anchor="middle")
        svg.appear(checker, 2.9)
        if narrow:
            # One trunk from the policy down the left edge, a branch to each reply.
            svg.polyline([(box_x + 62, box_y + 124), (box_x + 62, rows_y - 36), (12, rows_y - 36),
                          (12, rows_y + 3 * row_step + 15)], color="muted", width=1.25)
        for i, ((text, answer), reward) in enumerate(zip(REPLIES, rewards)):
            y = rows_y + i * row_step
            with svg.group() as row:
                if narrow:
                    svg.arrow(12, y + 15, rows_x - 4, y + 15)
                else:
                    svg.arrow(box_x + 126, box_y + 70, rows_x - 24, y + 15)
                    svg.text(rows_x - 8, y + 20, "abcd"[i], size=13, mono=True, color="muted", anchor="end")
                reply_row(svg, rows_x, y, row_w, text, answer, "surface", size=12)
            svg.appear(row, 0.8 + 0.45 * i)
            with svg.group() as scored:
                reply_row(svg, rows_x, y, row_w, text, answer, "accent_fill" if reward else "warm_fill", size=12)
                svg.arrow(checker_x + checker_w, y + 15, checker_x + checker_w + 8, y + 15)
                svg.text(reward_x, y + 21, f"{reward:.0f}", size=15, mono=True, weight=600, anchor="end",
                         color="accent" if reward > rewards.mean() else "warm")
            svg.appear(scored, 3.4 + 0.35 * i)
        if narrow:
            back = [(reward_x - 6, rows_end + 6), (reward_x - 6, rows_end + 20), (352, rows_end + 20),
                    (352, box_y + 62), (box_x + 128, box_y + 62)]
            tip_x, tip_y = box_x + 125, box_y + 62
            head = f"M{tip_x},{tip_y} L{tip_x + 7},{tip_y - 3.5} L{tip_x + 7},{tip_y + 3.5} z"
            note_x, note_y = 180, rows_end + 46
        else:
            back = [(692, 274), (692, 298), (240, 298), (240, 232)]
            head = "M240,229 L236.5,236 L243.5,236 z"
            note_x, note_y = 466, 290
        svg.draw(svg.polyline(back, color="accent", width=1.5), 5.2, 6.2)
        svg.appear(svg.add("path", {"d": head}, {"fill": svg.palette["accent"]}), 6.1, 0.2)
        note = "update: replies that beat the group's mean get more likely"
        if narrow:
            note = "update: replies above the mean get more likely"
        svg.appear(svg.text(note_x, note_y, note, size=13, color="accent", anchor="middle"), 5.8)
        save_both(svg, "rlvr-loop", narrow)


def rlvr_advantage_figure():
    """GRPO's advantage: each reward against its group's mean, in units of the group's deviation. A
    maths checker's rewards are 0 or 1, so the advantages take two values."""
    rewards = np.array([1, 0, 0, 1, 1, 0, 0, 0], np.float32)
    advantages = np.asarray(group_advantage(jnp.asarray(rewards), len(rewards)))
    mean, deviation = float(rewards.mean()), float(rewards.std(ddof=1))
    label = ("Eight replies to one question scored 1 or 0, their mean, and the advantages: each reward minus "
             "the mean, divided by the group's standard deviation.")
    for narrow in (False, True):
        width, height = (360, 560) if narrow else (720, 300)
        # Each panel's top-left corner: rewards, then advantages beside them or below.
        rx_, ry_ = 20, 0
        ax_, ay_ = (20, 270) if narrow else (380, 0)
        svg = Figure(width, height, seconds=11, label=label)
        svg.rect(0.5, 0.5, width - 1, height - 1, fill="surface", rx=10)
        floor, tall, slot = ry_ + 236, 150, 38
        svg.text(rx_ + 8, ry_ + 32, "reward R of 8 replies to one question", size=13, color="muted")
        svg.line(rx_ + 8, floor, rx_ + 320, floor, color="rule")
        level = floor - tall * mean
        for i, reward in enumerate(rewards):
            x = rx_ + 16 + i * slot
            up = reward > mean
            # The bar grows in a neutral color, then takes the color of its side of the mean.
            for fill, at in (("tint1", 0.0), ("accent" if up else "warm", 3.6 + 0.1 * i)):
                with svg.group() as colored:
                    column = svg.rect(x, floor - tall, 26, tall, fill=fill, stroke="none", rx=3)
                    svg.animate(column, {0.3 + 0.15 * i: {"transform": "scaleY(0)"},
                                         0.9 + 0.15 * i: {"transform": f"scaleY({reward:.3f})"}},
                                origin="50% 100%")
                if at:
                    svg.appear(colored, at)
            svg.text(x + 13, floor + 18, f"{reward:.0f}", size=12, mono=True, color="muted", anchor="middle")
            gap = svg.line(x + 13, floor - tall * reward, x + 13, level, color="accent" if up else "warm",
                           width=2, dash="2 3")
            svg.appear(gap, 3.6 + 0.1 * i)
        with svg.group() as average:
            svg.line(rx_ + 8, level, rx_ + 324, level, color="text", width=1.5, dash="5 4")
            svg.text(rx_ + 324, level - 8, f"mean {mean:.3f}", size=13, mono=True, anchor="end")
        svg.animate(average, {2.4: {"opacity": 0, "transform": "translateX(-24px)"},
                              3.0: {"opacity": 1, "transform": "translateX(0px)"}})
        zero, unit = ay_ + 146, 44
        svg.text(ax_ + 12, ay_ + 32, f"advantage A = (R − {mean:.3f}) / {deviation:.2f}", size=13,
                 color="muted")
        svg.line(ax_ + 8, zero, ax_ + 320, zero, color="rule")
        for i, advantage in enumerate(advantages):
            x = ax_ + 16 + i * slot
            up = advantage > 0
            column = svg.rect(x, zero - unit * advantage if up else zero, 26, unit * abs(advantage),
                              fill="accent" if up else "warm", stroke="none", rx=3)
            svg.animate(column, {4.8 + 0.1 * i: {"transform": "scaleY(0)"},
                                 5.6 + 0.1 * i: {"transform": "scaleY(1)"}},
                        origin="50% 100%" if up else "50% 0%")
            y = zero - unit * advantage - 8 if up else zero + unit * abs(advantage) + 18
            svg.appear(svg.text(x + 13, y, f"{advantage:+.2f}", size=11, mono=True, anchor="middle",
                                color="accent" if up else "warm"), 6.2)
        svg.appear(svg.text(ax_ + 164, ay_ + 280, "right replies are pushed up, wrong ones down",
                            size=13, color="muted", anchor="middle"), 6.6)
        save_both(svg, "rlvr-advantage", narrow)


def rlvr_clip_figure():
    """PPO's clipped objective against the ratio, from dew.rl's terms, with its flat stretches shaded."""
    ratios = np.linspace(0.02, 3.5, 351)
    log_ratio = jnp.log(jnp.asarray(ratios, jnp.float32))
    label = ("The clipped objective against the ratio for a positive and a negative advantage. Where it is "
             "flat, the clipped term gives the token no gradient.")
    for narrow in (False, True):
        width, height = (360, 590) if narrow else (720, 304)
        svg = Figure(width, height, seconds=9, label=label)
        svg.rect(0.5, 0.5, width - 1, height - 1, fill="surface", rx=10)
        for panel, advantage in enumerate((1.0, -1.0)):
            left, top = (40, 58 + panel * 270) if narrow else (52 + panel * 352, 58)
            wide, high = 300, 170

            def objective(log_ratio, advantage=advantage):
                terms, _ = clipped_surrogate_terms(log_ratio[None, :], jnp.asarray([advantage]),
                                                   jnp.ones((1, log_ratio.size)))
                return -terms[0]

            values = np.asarray(objective(log_ratio))
            slope = jax.grad(lambda r, objective=objective: objective(r[None])[0])
            slopes = np.asarray(jax.vmap(slope)(log_ratio))
            low, high_value = (0.0, 1.5) if advantage > 0 else (-3.5, 0.0)

            def at(r, v, left=left, top=top, low=low, high_value=high_value):
                return left + wide * r / 3.5, top + high - high * (v - low) / (high_value - low)

            flat = slopes == 0
            edges = np.flatnonzero(np.diff(np.concatenate([[0], flat.astype(int), [0]])))
            for start, stop in zip(edges[::2], edges[1::2]):
                x0, _ = at(ratios[start], low)
                x1, _ = at(ratios[stop - 1], low)
                with svg.group() as shade:
                    svg.rect(x0, top, x1 - x0, high, fill="tint1", stroke="none", rx=0).style["opacity"] = "0.6"
                    name = "dual clip" if ratios[start] > 2 else "clipped"
                    svg.text(min((x0 + x1) / 2, left + wide - 26), top - 7, name, size=12, color="muted",
                             anchor="middle")
                svg.appear(shade, 3.6)
            svg.line(left, top + high, left + wide, top + high, color="rule")
            svg.line(left, top, left, top + high, color="rule")
            for tick in (0, 1, 2, 3):
                x, _ = at(tick, low)
                svg.text(x, top + high + 18, str(tick), size=12, mono=True, color="muted", anchor="middle")
            x1, _ = at(1.0, low)
            svg.line(x1, top, x1, top + high, color="muted", dash="3 4")
            title = ("A > 0: raise π(y), up to ρ = 1 + ε" if advantage > 0
                     else "A < 0: lower π(y), down to ρ = 1 − ε")
            svg.text(left, top - 28, title, size=13, weight=600)
            svg.text(left + wide, top + high + 38, "ratio ρ = π / π_old", size=12, color="muted",
                     anchor="end")
            name = svg.text(left - 12, top + high / 2, "objective", size=12, color="muted", anchor="middle")
            name.attributes["transform"] = f"rotate(-90 {left - 12} {top + high / 2})"
            line = svg.polyline([at(r, v) for r, v in zip(ratios, values)], color="accent", width=2.5)
            svg.draw(line, 0.4, 3.2)
        svg.appear(svg.text(width / 2, height - 12, "shaded: flat, so the clipped term gives no gradient",
                            size=12, color="muted", anchor="middle"), 4.0)
        save_both(svg, "rlvr-clip", narrow)


def rlvr_sequence_figure():
    """One reply as the loss reads it: its tokens, the mask that keeps the ones the policy wrote, and the
    reply's advantage on each of them."""
    prompt, written = ["in", "all", "?"], ["48", "+", "24", "=", "72"]
    rewards = np.array([float(answer == TRUTH) for _, answer in REPLIES], np.float32)
    advantage = float(np.asarray(group_advantage(jnp.asarray(rewards), len(REPLIES)))[0])
    width, height, left, gap = 430, 236, 92, 5
    svg = Figure(width, height, seconds=9, label=f"The tokens of one reply: the end of the question, "
                 f"{' '.join(prompt)}, with mask 0, and the tokens the policy wrote, {' '.join(written)}, with "
                 f"mask 1, each carrying the reply's advantage {advantage:+.2f}.")
    svg.rect(0.5, 0.5, width - 1, height - 1, fill="surface", rx=10)
    rows = [("tokens", 30), ("mask m", 82), ("A × m", 134)]
    for name, y in rows:
        svg.text(left - 12, y + 20, name, size=14, color="muted", anchor="end")
    x = left
    for j, token in enumerate(prompt + written):
        mine = j >= len(prompt)
        wide = max(38 if mine else 26, 10 + 9 * len(token))
        svg.rect(x, rows[0][1], wide, 30, fill="tint1" if mine else "surface", stroke="none" if mine else "rule",
                 rx=4)
        svg.text(x + wide / 2, rows[0][1] + 20, token, size=14, mono=True, anchor="middle",
                 color="text" if mine else "muted")
        mask = svg.text(x + wide / 2, rows[1][1] + 21, "1" if mine else "0", size=15, mono=True,
                        anchor="middle", color="text" if mine else "muted")
        svg.appear(mask, 1.2 + 0.08 * j)
        with svg.group() as credit:
            if mine:
                svg.rect(x, rows[2][1], wide, 30, fill="accent_fill", stroke="none", rx=4)
            svg.text(x + wide / 2, rows[2][1] + 20, f"{advantage:+.2f}" if mine else "0", size=11, mono=True,
                     anchor="middle", color="accent" if mine else "muted")
        svg.appear(credit, 3.2 + 0.1 * j)
        x += wide + gap
    svg.appear(svg.text(width / 2, 204, f"reward 1 gives A = {advantage:+.2f} on each written token, "
                        "0 on the question", size=13, color="muted", anchor="middle"), 4.6)
    svg.save(HERE / "rlvr-sequence.svg")


def rlvr_kl_figure():
    """The k3 estimate against π / π_ref, from dew.rl.k3_kl: zero at 1, and a slope that pulls back to 1."""
    ratios = np.geomspace(0.25, 4, 161)
    values = np.asarray(k3_kl(jnp.log(jnp.asarray(ratios, jnp.float32)), jnp.zeros(ratios.size)))
    width, height = 440, 280
    left, top, wide, high = 56, 44, 360, 180
    svg = Figure(width, height, seconds=9, label="The k3 estimate of the KL divergence against the ratio of "
                 "the policy to the reference: zero where they agree and rising on both sides, so its "
                 "gradient pulls the policy back toward the reference.")
    svg.rect(0.5, 0.5, width - 1, height - 1, fill="surface", rx=10)

    def at(r, v):
        return left + wide * np.log(r / 0.25) / np.log(16), top + high - high * v / values.max()

    svg.line(left, top + high, left + wide, top + high, color="rule")
    svg.line(left, top, left, top + high, color="rule")
    for tick in (0.25, 0.5, 1, 2, 4):
        x, _ = at(tick, 0)
        svg.text(x, top + high + 20, f"{tick:g}", size=13, mono=True, color="muted", anchor="middle")
    svg.text(left + wide, top + high + 42, "π / π_ref, the policy over the reference", size=13, color="muted",
             anchor="end")
    svg.text(left, 28, "k3 per token", size=14, weight=600)
    x1, _ = at(1, 0)
    svg.line(x1, top, x1, top + high, color="muted", dash="3 4")
    svg.draw(svg.polyline([at(r, v) for r, v in zip(ratios, values)], color="accent", width=2.5), 0.4, 2.8)
    # A token that drifted to twice the reference's probability slides back toward it.
    slide = np.geomspace(2.6, 1.0, 9)
    heights = np.asarray(k3_kl(jnp.log(jnp.asarray(slide, jnp.float32)), jnp.zeros(slide.size)))
    path = [at(r, v) for r, v in zip(slide, heights)]
    ball = svg.circle(*path[0], 6, fill="text")
    moves = {3.2 + 0.45 * i: {"transform": f"translate({x - path[0][0]:.1f}px,{y - path[0][1]:.1f}px)",
                              "opacity": 1} for i, (x, y) in enumerate(path)}
    svg.animate(ball, moves | {2.8: {"transform": "translate(0px,0px)", "opacity": 0}})
    svg.appear(svg.text(x1 + 8, top + 16, "zero where π = π_ref", size=13, color="muted"), 3.0)
    svg.save(HERE / "rlvr-kl.svg")


def agent_episode_figure():
    """A tool-using episode as one sequence: the question, the model's first action (code), the tool's
    output, the model's answer, then the verifier's one reward, which flows back to the actions alone."""
    width, height = 440, 290
    svg = Figure(width, height, seconds=12, label="An agent episode. The model writes code, a tool runs it and "
                 "answers, the model writes its answer, and the verifier scores the whole episode once; the "
                 "reward reaches only the tokens the model wrote, not the question or the tool's output.")
    svg.rect(0.5, 0.5, width - 1, height - 1, fill="surface", rx=10)
    segments = [("question", ["Natalia sold", "48 clips…"], "none", False),
                ("action", ["python call:", "print(48+24)"], "accent_fill", True),
                ("tool", ["response:", "72"], "tint1", False),
                ("action", ["So the answer", "is \\boxed{72}."], "accent_fill", True)]
    widths, y, h = [98, 112, 76, 112], 46, 64
    svg.text(18, 30, "one episode, read left to right", size=13, color="muted")
    x, lefts = 18, []
    for k, ((who, lines, fill, trained), w) in enumerate(zip(segments, widths, strict=True)):
        with svg.group() as part:
            svg.rect(x, y, w, h, fill=fill, stroke="rule" if fill == "none" else "none", rx=6)
            svg.text(x + 8, y + 20, who, size=12, weight=600, color="text" if trained else "muted")
            for number, line in enumerate(lines):
                svg.text(x + 8, y + 38 + 14 * number, line, size=12, mono=True,
                         color="text" if trained else "muted")
        svg.appear(part, 0.4 + 0.8 * k)
        lefts.append((x, w, trained))
        x += w + 6
    last_x, last_w, _ = lefts[-1]
    with svg.group() as verdict:
        svg.arrow(last_x + last_w / 2, y + h + 2, last_x + last_w / 2, 140)
        svg.rect(last_x - 20, 142, last_w + 20, 40, fill="raised", stroke="text", rx=6)
        svg.text(last_x - 10 + last_w / 2, 167, "verifier: R = 1", size=12, mono=True, weight=600,
                 anchor="middle")
    svg.appear(verdict, 3.8)
    back_y = 206
    flow = svg.polyline([(last_x - 20, 162), (28, 162), (28, back_y)], color="accent", width=1.5)
    svg.draw(flow, 4.6, 5.6)
    svg.appear(svg.text(36, 154, "one reward for the whole episode", size=12, color="accent"), 4.8)
    for k, (left, w, trained) in enumerate(lefts):
        with svg.group() as credit:
            if trained:
                svg.rect(left, back_y + 10, w, 28, fill="accent", stroke="none", rx=4)
                svg.text(left + w / 2, back_y + 29, "trained on A", size=12, color="surface", anchor="middle",
                         weight=600)
            else:
                svg.rect(left, back_y + 10, w, 28, fill="none", stroke="rule", rx=4)
                svg.text(left + w / 2, back_y + 29, "read only", size=12, color="muted", anchor="middle")
        svg.appear(credit, 5.8 + 0.3 * k)
    svg.appear(svg.text(width - 18, height - 16, "only the model's own tokens carry loss", size=12,
                        color="muted", anchor="end"), 7.2)
    svg.save(HERE / "agent-episode.svg")

def agent_lanes_figure():
    """The rollout scheduler between the server and the trainer: it publishes the weights, starts a group of
    episodes for each task, waits for whole groups, packs them, and hands the batch to the trainer."""
    width, height = 440, 300
    svg = Figure(width, height, seconds=12, label="Three lanes. The scheduler publishes the trainer's weights to "
                 "the server, starts a group of episodes for each task, waits for the whole groups, packs them "
                 "into a batch and hands it to the trainer, whose update makes the next version of the weights.")
    svg.rect(0.5, 0.5, width - 1, height - 1, fill="surface", rx=10)
    lanes = [("server", 40), ("scheduler", 140), ("trainer", 240)]
    for name, y in lanes:
        svg.line(110, y + 20, width - 20, y + 20, color="rule", width=1)
        svg.text(20, y + 25, name, size=14, weight=600)
    times = [0.4, 1.6, 3.0, 4.6, 6.0, 7.4]
    # 1. publish the weights, version 0
    with svg.group() as publish:
        svg.arrow(130, 258, 130, 64, color="accent", width=1.5)
        svg.text(138, 200, "weights v0", size=12, color="accent")
    svg.appear(publish, times[0])
    # 2. a group of episodes per task on the server
    with svg.group() as episodes:
        for k in range(4):
            svg.rect(160 + 18 * k, 48 + (k % 2) * 4, 14, 24, fill="accent_fill", stroke="none", rx=3)
        svg.text(160, 40, "a group of episodes per task", size=12, color="muted")
    svg.appear(episodes, times[1])
    # 3. whole groups come back to the scheduler
    with svg.group() as collected:
        svg.arrow(240, 76, 240, 146, width=1.25)
        for k in range(4):
            svg.rect(200 + 18 * k, 148, 14, 24, fill="accent_fill", stroke="none", rx=3)
        svg.text(276, 165, "whole groups", size=12, color="muted")
    svg.appear(collected, times[2])
    # 4. packed into a batch for the trainer
    with svg.group() as packed:
        svg.arrow(262, 176, 300, 246, width=1.25)
        svg.rect(300, 246, 90, 28, fill="raised", stroke="accent", rx=5)
        svg.text(345, 265, "packed batch", size=12, anchor="middle")
    svg.appear(packed, times[3])
    # 5. the update makes the next version
    with svg.group() as update:
        svg.text(345, 290, "update → v1", size=12, color="accent", weight=600, anchor="middle")
    svg.appear(update, times[4])
    with svg.group() as again:
        svg.polyline([(395, 260), (424, 260), (424, 30), (300, 30)], color="accent", width=1.5, dash="4 4")
        svg.text(418, 150, "next batch", size=12, color="accent", anchor="end")
    svg.appear(again, times[5])
    svg.save(HERE / "agent-lanes.svg")


def lm_next_token_figure():
    """Next-token prediction on one sentence: at each position the model reads the tokens so far, scores
    every possible next token, and training pushes up the one that actually came next."""
    sentence = ["Plants", "need", "light", "to", "grow"]
    # Four candidates at each position, the true next token first, with a model's probabilities before and
    # after training: made up for the drawing, shaped like a small model's.
    candidates = [(["need", "are", "and", "can"], [0.18, 0.34, 0.27, 0.21], [0.58, 0.18, 0.12, 0.12]),
                  (["light", "water", "to", "the"], [0.22, 0.31, 0.27, 0.20], [0.52, 0.30, 0.10, 0.08]),
                  (["to", "and", "for", "."], [0.24, 0.30, 0.19, 0.27], [0.61, 0.17, 0.12, 0.10]),
                  (["grow", "live", "make", "be"], [0.20, 0.25, 0.22, 0.33], [0.66, 0.14, 0.08, 0.12])]
    width, height = 440, 330
    box_w, gap, left, row_y = 70, 8, 24, 52
    svg = Figure(width, height, seconds=12, label="Next-token prediction on 'Plants need light to grow'. At "
                 "each position the model reads the tokens so far and scores the candidates for the next one; "
                 "training pushes up the token that actually came next.")
    svg.rect(0.5, 0.5, width - 1, height - 1, fill="surface", rx=10)
    svg.text(24, 30, "the model reads the tokens so far", size=13, color="muted")
    for j, token in enumerate(sentence):
        x = left + j * (box_w + gap)
        svg.rect(x, row_y, box_w, 30, fill="raised", stroke="rule", rx=5)
        svg.text(x + box_w / 2, row_y + 20, token, size=14, mono=True, anchor="middle", color="muted")
    times = [0.4 + 2.2 * i for i in range(len(candidates))]
    windows, targets, panels = [], [], []
    floor, tall, bar_w = 290, 130, 56
    for i, (names, before, after) in enumerate(candidates):
        with svg.group() as window:
            svg.rect(left - 3, row_y - 3, (i + 1) * (box_w + gap) - gap + 6, 36, fill="none", stroke="accent",
                     rx=7, width=2)
        windows.append(window)
        with svg.group() as target:
            x = left + (i + 1) * (box_w + gap)
            svg.rect(x, row_y, box_w, 30, fill="accent_fill", stroke="none", rx=5)
            svg.text(x + box_w / 2, row_y + 20, sentence[i + 1], size=14, mono=True, anchor="middle",
                     weight=600)
            svg.text(x + box_w / 2, row_y + 52, "next?", size=12, color="accent", anchor="middle")
        targets.append(target)
        with svg.group() as panel:
            svg.text(24, 132, "P(next token)", size=13, color="muted")
            svg.line(24, floor, width - 24, floor, color="rule")
            for k, (name, low, high) in enumerate(zip(names, before, after)):
                x = 40 + k * 96
                bar = svg.rect(x, floor - tall, bar_w, tall, fill="accent" if k == 0 else "tint1", stroke="none",
                               rx=3)
                start = times[i] + 0.5
                svg.animate(bar, {start: {"transform": f"scaleY({low:.2f})"},
                                  start + 1.0: {"transform": f"scaleY({high:.2f})"}}, origin="50% 100%")
                svg.text(x + bar_w / 2, floor + 22, name, size=14, mono=True, anchor="middle",
                         color="text" if k == 0 else "muted")
        panels.append(panel)
    svg.show_in_turn(windows, times)
    svg.show_in_turn(targets, times)
    svg.show_in_turn(panels, times)
    svg.appear(svg.text(width - 24, 132, "training pushes the true one up", size=13, color="accent",
                        anchor="end"), 1.4)
    svg.save(HERE / "lm-next-token.svg")


def pretrained_round_trip_figure():
    """The round trip of a pretrained decoder: load a Hugging Face checkpoint into Dew, check it against
    transformers, train it, export it, and read the export back with transformers."""
    width, height = 440, 300
    svg = Figure(width, height, seconds=12, label="The round trip. A Hugging Face checkpoint loads into Dew, "
                 "Dew's next-token probabilities match transformers', Dew trains it on Python code, and the "
                 "export loads back into transformers with the same prediction.")
    svg.rect(0.5, 0.5, width - 1, height - 1, fill="surface", rx=10)

    def station(x, y, title, lines, stroke):
        svg.rect(x, y, 150, 74, fill="raised", stroke=stroke, rx=8)
        svg.text(x + 12, y + 24, title, size=14, weight=600)
        for k, line in enumerate(lines):
            svg.text(x + 12, y + 44 + 17 * k, line, size=12, mono=True, color="muted")

    station(20, 30, "Hugging Face", ["config.json", "model.safetensors"], "rule")
    with svg.group() as loaded:
        svg.arrow(172, 67, 266, 67)
        svg.text(219, 58, "load", size=13, color="muted", anchor="middle")
        station(270, 30, "Dew", ["CausalTransformer", "params tree"], "accent")
    svg.appear(loaded, 0.6)
    with svg.group() as compared:
        svg.text(345, 126, "same P(next token)", size=12, color="accent", anchor="middle")
        svg.text(345, 142, "as transformers", size=12, color="accent", anchor="middle")
    svg.appear(compared, 2.0)
    with svg.group() as trained:
        svg.arrow(345, 150, 345, 192)
        svg.text(335, 176, "train on Python", size=13, color="muted", anchor="end")
        station(270, 196, "Dew, trained", ["lower perplexity", "on held-out code"], "accent")
    svg.appear(trained, 3.4)
    with svg.group() as exported:
        svg.arrow(268, 233, 174, 233)
        svg.text(221, 224, "export", size=13, color="muted", anchor="middle")
        station(20, 196, "Hugging Face", ["config.json", "model.safetensors"], "rule")
    svg.appear(exported, 4.8)
    with svg.group() as read:
        svg.arrow(95, 192, 95, 108)
        svg.text(105, 140, "transformers", size=13, color="muted")
        svg.text(105, 156, "reads it back:", size=13, color="muted")
        svg.text(105, 172, "same next token", size=13, color="accent", weight=600)
    svg.appear(read, 6.2)
    svg.save(HERE / "pretrained-round-trip.svg")


def sft_mask_figure():
    """One conversation through a chat template: the messages, the tokens the template writes with each
    one's role, and the loss mask, 1 on the assistant's reply and its closing marker."""
    width, height = 440, 336
    svg = Figure(width, height, seconds=11, label="A conversation through the chat template. The user's "
                 "question and the assistant's reply become one row of tokens with their roles, and the loss "
                 "mask is 1 only on the reply and its end-of-turn marker.")
    svg.rect(0.5, 0.5, width - 1, height - 1, fill="surface", rx=10)
    svg.text(20, 30, "messages", size=13, color="muted")
    svg.rect(20, 40, 196, 30, fill="tint1", stroke="none", rx=6)
    svg.text(30, 60, "user: Why is the sky blue?", size=12)
    svg.rect(226, 40, 196, 30, fill="accent_fill", stroke="none", rx=6)
    svg.text(236, 60, "assistant: Light scatters.", size=12)
    rows = [("<|im_start|>", "none"), ("user", "none"), ("Why", "tint1"), ("is", "tint1"), ("the", "tint1"),
            ("sky", "tint1"), ("blue", "tint1"), ("?", "tint1"), ("<|im_end|>", "none"),
            ("<|im_start|>", "none"), ("assistant", "none"), ("Light", "accent_fill"),
            ("scatters", "accent_fill"), (".", "accent_fill"), ("<|im_end|>", "accent_fill")]
    x, y, line = 20, 112, 0
    svg.text(20, 100, "tokens the template writes, and the loss mask m under each", size=13, color="muted")
    placed = []
    for k, (token, fill) in enumerate(rows):
        w = 12 + 7.2 * len(token)
        if x + w > width - 20:
            x, line = 20, line + 1
        top = y + line * 66
        with svg.group() as box:
            svg.rect(x, top, w, 26, fill=fill, stroke="rule" if fill == "none" else "none", rx=4)
            svg.text(x + w / 2, top + 18, token, size=12, mono=True, anchor="middle",
                     color="muted" if fill == "none" else "text")
        svg.appear(box, 0.6 + 0.12 * k)
        placed.append((x, top, w, fill == "accent_fill"))
        x += w + 4
    for k, (bx, top, w, scored) in enumerate(placed):
        mark = svg.text(bx + w / 2, top + 44, "1" if scored else "0", size=13, mono=True, anchor="middle",
                        weight=600 if scored else 400, color="accent" if scored else "muted")
        svg.appear(mark, 3.8 + 0.1 * k)
    svg.appear(svg.text(width - 20, height - 14, "only the reply is trained", size=13, color="accent",
                        anchor="end"), 5.6)
    svg.save(HERE / "sft-mask.svg")


# The flower of tutorials/02: a 64 x 64 sample from a model Dew trained on Oxford Flowers, in [-1, 1].
def flower() -> np.ndarray:
    tile = Image.open(HERE / "gallery/heun.png").convert("RGB").crop((267, 502, 463, 698))
    return np.asarray(tile.resize((64, 64), Image.BILINEAR), np.float32) / 127.5 - 1


def pixels(x: np.ndarray) -> np.ndarray:
    return np.clip((x + 1) * 127.5, 0, 255).astype(np.uint8)


def edm_step_figure():
    """One training step in two lanes: noise a clean image to a random sigma, then have the model
    guess the clean image back and score the guess against it."""
    x0 = flower()
    sigma = 0.5
    eps = np.asarray(jax.random.normal(jax.random.key(0), x0.shape))
    # A model's guess at this noise level is a smoothed version of the image; a blur stands in for it.
    guess = np.asarray(Image.fromarray(pixels(x0)).filter(ImageFilter.GaussianBlur(2.2)), np.float32) / 127.5 - 1
    label = ("One training step. A clean flower x0 gets noise at a random level sigma to make x_t; the model "
             "sees x_t and sigma and guesses x0; the loss is how far the guess is from x0, and the update "
             "makes the next guess closer.")
    size = 80
    for narrow in (False, True):
        # The wide layout has the loss beside the guess; the narrow one has it under the second lane.
        width, height = (360, 520) if narrow else (720, 350)
        x_clean, x_noise, x_noisy = (24, 140, 256) if narrow else (34, 176, 318)
        lane2 = 300 if narrow else 196
        x_model, x_guess = (246, 40) if narrow else (308, 460)
        top1, top2 = 56, lane2 + 22
        svg = Figure(width, height, seconds=11, label=label)
        svg.rect(0.5, 0.5, width - 1, height - 1, fill="surface", rx=10)
        svg.text(16 if narrow else 20, 34, "1  noise a clean image", size=14, weight=600)
        svg.text(16 if narrow else 20, lane2, "2  guess it back", size=14, weight=600)
        with svg.group() as clean:
            svg.image(x_clean, top1, size, pixels(x0), photo=True)
            svg.text(x_clean + size / 2, top1 + size + 20, "x₀", size=14, mono=True, anchor="middle")
        svg.appear(clean, 0.3)
        with svg.group() as noise:
            svg.text((x_clean + size + x_noise) / 2, top1 + size / 2 + 6, "+", size=20, anchor="middle")
            svg.image(x_noise, top1, size, pixels(eps / 3), photo=True)
            svg.text(x_noise + size / 2, top1 + size + 20, f"σ ε, σ = {sigma:g}", size=13, mono=True,
                     anchor="middle")
        svg.appear(noise, 1.1)
        with svg.group() as noisy:
            svg.text((x_noise + size + x_noisy) / 2, top1 + size / 2 + 6, "=", size=20, anchor="middle")
            svg.image(x_noisy, top1, size, pixels(x0 + sigma * eps), photo=True)
            svg.text(x_noisy + size / 2, top1 + size + 20, "xₜ", size=14, mono=True, anchor="middle")
        svg.appear(noisy, 1.9)
        # The noisy image drops into the second lane, to the model straight below it.
        middle = x_model + 50
        feed = svg.polyline([(x_noisy + size / 2, top1 + size + 30), (x_noisy + size / 2, lane2 - 24),
                             (middle, lane2 - 24), (middle, top2 - 4)], color="muted", width=1.25)
        svg.draw(feed, 2.6, 3.2)
        with svg.group() as model:
            svg.rect(x_model, top2, 100, size, fill="raised", stroke="accent", rx=8)
            svg.text(middle, top2 + 34, "DiT", size=15, weight=600, anchor="middle")
            svg.text(middle, top2 + 54, "(xₜ, σ)", size=13, mono=True, color="muted", anchor="middle")
        svg.appear(model, 3.0)
        with svg.group() as guessed:
            if narrow:
                svg.arrow(x_model - 4, top2 + size / 2, x_guess + size + 8, top2 + size / 2)
            else:
                svg.arrow(x_model + 104, top2 + size / 2, x_guess - 8, top2 + size / 2)
            svg.image(x_guess, top2, size, pixels(guess), photo=True)
            svg.text(x_guess + size / 2, top2 + size + 20, "guess x̂₀", size=14, mono=True, anchor="middle")
        svg.appear(guessed, 3.8)
        # The loss compares the guess with x0 from the first lane, and its gradient updates the model.
        with svg.group() as loss:
            if narrow:
                loss_x, loss_bottom = width / 2, top2 + size + 64
                svg.text(loss_x, loss_bottom - 14, "loss = w(σ) · ‖x̂₀ − x₀‖²", size=14, mono=True,
                         anchor="middle", color="accent")
            else:
                loss_x, loss_bottom = 630, top2 + 66
                svg.text(566, top2 + 30, "loss =", size=14, mono=True, color="accent")
                svg.text(566, top2 + 52, "w(σ) · ‖x̂₀ − x₀‖²", size=14, mono=True, color="accent")
        svg.appear(loss, 4.8)
        floor = height - 30
        update = svg.polyline([(loss_x, loss_bottom), (loss_x, floor), (middle, floor), (middle, top2 + size + 4)],
                              color="accent", width=1.5)
        svg.draw(update, 5.6, 6.4)
        svg.appear(svg.text((loss_x + middle) / 2, floor + 18, "update the weights", size=13, color="accent",
                            anchor="middle"), 6.3)
        save_both(svg, "edm-step", narrow)


def edm_noise_figure():
    """One flower at eight of EDM's noise levels, from the least noise to the most, at the rates the
    preset's sampler uses."""
    x0 = flower()
    eps = np.asarray(jax.random.normal(jax.random.key(0), x0.shape))
    process = EDM(regime="pixel")()
    _, sigmas = (np.asarray(v) for v in process.sampler_schedule.rates(process.times(8)))
    sigmas = sigmas[::-1]
    width, height, size = 440, 272, 168
    svg = Figure(width, height, seconds=10, label="One flower with more and more noise: x_t = x0 + sigma "
                 "epsilon at eight of EDM's noise levels, from sigma 0.002, where it is clean, to sigma 80, "
                 "where only noise is left.")
    svg.rect(0.5, 0.5, width - 1, height - 1, fill="surface", rx=10)
    svg.text(24, 34, "xₜ = x₀ + σ ε", size=15, mono=True, weight=600)
    times = [0.4 + 0.8 * i for i in range(len(sigmas))]
    frames, captions = [], []
    for sigma in sigmas:
        with svg.group() as frame:
            svg.image(24, 52, size, pixels(x0 + sigma * eps), photo=True)
        frames.append(frame)
        captions.append(svg.text(24 + size / 2, 52 + size + 24, f"σ = {sigma:.3g}", size=14, mono=True,
                                 anchor="middle"))
    svg.show_in_turn(frames, times)
    svg.show_in_turn(captions, times)
    axis_x, axis_w, axis_y = 224, 192, 196
    svg.image(axis_x, 52, 64, pixels(x0), photo=True)
    svg.text(axis_x + 76, 90, "x₀, the clean image", size=13, color="muted")
    # Where each level sits on a log scale, the current one filled.
    low, high = np.log10(sigmas[0]), np.log10(sigmas[-1])

    def at(sigma: float) -> float:
        return axis_x + axis_w * (np.log10(sigma) - low) / (high - low)

    svg.line(axis_x, axis_y, axis_x + axis_w, axis_y, color="rule")
    svg.text(axis_x, axis_y + 26, f"{sigmas[0]:.3g}", size=12, mono=True, color="muted", anchor="middle")
    svg.text(axis_x + axis_w, axis_y + 26, f"{sigmas[-1]:.3g}", size=12, mono=True, color="muted",
             anchor="middle")
    svg.text(axis_x + axis_w / 2, axis_y - 40, "σ, log scale", size=13, color="muted", anchor="middle")
    for sigma in sigmas:
        svg.circle(at(sigma), axis_y, 4, fill="tint1")
    svg.show_in_turn([svg.circle(at(sigma), axis_y, 7, fill="accent") for sigma in sigmas], times)
    svg.save(HERE / "edm-noise.svg")


def samplers_paths_figure():
    """Euler and Heun on the probability-flow ODE of a five-point data set, against a fine-step reference path.

    The data are five points on a circle, like petals, so the denoiser D(x; sigma), the mean of the data
    under the posterior, has a closed form. Both solvers take three steps down EDM's Karras grid (rho = 7)
    from sigma = 4, along dx / dsigma = (x - D(x; sigma)) / sigma; the reference path takes 2,000 Heun steps.
    """
    petals = np.stack([np.cos(np.linspace(0, 2 * np.pi, 6)[:5] + 0.3),
                       np.sin(np.linspace(0, 2 * np.pi, 6)[:5] + 0.3)], axis=1)

    def denoised(x, sigma):
        logits = -np.sum((x - petals) ** 2, axis=1) / (2 * sigma ** 2)
        weights = np.exp(logits - logits.max())
        return weights @ petals / weights.sum()

    def slope(x, sigma):
        return (x - denoised(x, sigma)) / sigma

    def grid(steps, high=4.0, low=0.01, rho=7.0):
        ramp = np.linspace(0, 1, steps + 1)
        return (high ** (1 / rho) + ramp * (low ** (1 / rho) - high ** (1 / rho))) ** rho

    def euler(x, sigmas):
        path = [x]
        for now, then in zip(sigmas[:-1], sigmas[1:]):
            x = x + (then - now) * slope(x, now)
            path.append(x)
        return np.array(path)

    def heun(x, sigmas):
        path = [x]
        for now, then in zip(sigmas[:-1], sigmas[1:]):
            first = slope(x, now)
            guess = x + (then - now) * first
            x = x + (then - now) * (first + slope(guess, then)) / 2
            path.append(x)
        return np.array(path)

    start = np.array([1.35, 1.86])
    reference, coarse = heun(start, grid(2000)), grid(3)
    paths = {"Euler, 3 calls": euler(start, coarse), "Heun, 6 calls": heun(start, coarse)}
    width, height = 440, 320
    view_x, view_y, scale = 150, 205, 88

    def at(point):
        return view_x + scale * point[0], view_y - scale * point[1]

    svg = Figure(width, height, seconds=11, label="Five data points on a circle and the paths three solvers take "
                 "to them from the same starting noise: a fine-step reference path, Euler in three steps, which stops short "
                 "between the points, and Heun in three steps, which lands on one.")
    svg.rect(0.5, 0.5, width - 1, height - 1, fill="surface", rx=10)
    # The direction the ODE pushes, at a middling noise level, as faint arrows.
    for gx in np.linspace(-1.3, 1.7, 8):
        for gy in np.linspace(-1.1, 2.0, 8):
            point = np.array([gx, gy])
            push = -slope(point, 0.6)
            push = 0.16 * push / (np.linalg.norm(push) + 1e-9)
            (x1, y1), (x2, y2) = at(point), at(point + push)
            svg.arrow(x1, y1, x2, y2, color="rule", width=1)
    for petal in petals:
        svg.circle(*at(petal), 6, fill="accent")
    svg.text(*at(petals[3] + [-0.1, -0.32]), "data", size=13, color="accent")
    svg.circle(*at(start), 5, fill="text")
    svg.text(at(start)[0] + 10, at(start)[1] + 5, "x_T", size=13, mono=True)
    svg.draw(svg.polyline([at(p) for p in reference], color="muted", width=1.5, dash=None), 0.4, 2.2)
    styles = (("text", "5 4", 2.6), ("accent", None, 5.6))
    for (name, path), (color, dash, begin) in zip(paths.items(), styles):
        line = svg.polyline([at(p) for p in path], color=color, width=2, dash=dash)
        svg.appear(line, begin, 0.3)
        for index, point in enumerate(path[1:]):
            svg.appear(svg.circle(*at(point), 4, fill=color), begin + 0.4 * index, 0.2)
    legend_x = 286
    rows = [("reference path", "muted", None), *((name, color, dash) for name, (color, dash, _) in
                                             zip(paths, styles))]
    for row, (name, color, dash) in enumerate(rows):
        y = 250 + 24 * row
        svg.line(legend_x, y - 5, legend_x + 20, y - 5, color=color, width=2, dash=dash)
        svg.text(legend_x + 28, y, name, size=13, color=color)
    svg.save(HERE / "samplers-paths.svg")


def jepa_step_figure():
    """One I-JEPA step: the context encoder sees part of a flower, the predictor guesses the embeddings of
    the hidden blocks, and the target encoder, an average of the context encoder's weights, supplies the
    embeddings to compare with."""
    x0 = flower()
    grid, size = 8, 112
    patch = size / grid
    rng = np.random.default_rng(3)
    target = [(r, c) for r in range(1, 4) for c in range(4, 7)]
    context = [(r, c) for r in range(grid) for c in range(grid)
               if (r, c) not in target and rng.random() < 0.45]
    width, height = 440, 330
    svg = Figure(width, height, seconds=12, label="One I-JEPA step on a flower. The context encoder sees the "
                 "unmasked patches, the predictor guesses the embeddings of the hidden block, and the target "
                 "encoder, an average of the context encoder's weights, reads the whole image and gives the "
                 "embeddings to match.")
    svg.rect(0.5, 0.5, width - 1, height - 1, fill="surface", rx=10)
    ix, iy = 20, 40
    svg.text(ix, 28, "the image", size=13, color="muted")
    svg.image(ix, iy, size, pixels(x0), photo=True)
    with svg.group() as hidden:
        for r in range(grid):
            for c in range(grid):
                if (r, c) not in context and (r, c) not in target:
                    svg.rect(ix + c * patch, iy + r * patch, patch, patch, fill="surface", stroke="none", rx=0)
    svg.appear(hidden, 0.6)
    with svg.group() as block:
        top_r, left_c = target[0]
        svg.rect(ix + left_c * patch, iy + top_r * patch, 3 * patch, 3 * patch, fill="surface", stroke="accent",
                 rx=2, width=2.5)
        svg.text(ix + (left_c + 1.5) * patch, iy + (top_r + 1.5) * patch + 5, "?", size=16, weight=600,
                 color="accent", anchor="middle")
    svg.appear(block, 1.2)
    svg.appear(svg.text(ix, iy + size + 20, "context, and a hidden block", size=12, color="muted"), 1.2)

    def chips(x, y, fill):
        for k in range(4):
            svg.rect(x + k * 16, y, 13, 13, fill=fill, stroke="none", rx=2)

    def box(x, y, w, title, note, stroke):
        svg.rect(x, y, w, 46, fill="raised", stroke=stroke, rx=7)
        svg.text(x + w / 2, y + 20, title, size=13, weight=600, anchor="middle")
        svg.text(x + w / 2, y + 37, note, size=11, color="muted", anchor="middle")

    with svg.group() as encoded:
        svg.arrow(ix + size + 6, iy + size * 0.7, 168, 228)
        box(168, 210, 120, "context encoder", "sees the context", "accent")
    svg.appear(encoded, 2.0)
    with svg.group() as predicted:
        svg.arrow(290, 233, 312, 233)
        box(314, 210, 106, "predictor", "+ block's positions", "accent")
        svg.arrow(367, 258, 367, 274)
        chips(335, 280, "accent_fill")
        svg.text(367, 314, "guess", size=12, color="accent", anchor="middle")
    svg.appear(predicted, 3.0)
    with svg.group() as targeted:
        # The target encoder reads the whole image, unmasked.
        svg.image(214, 30, 56, pixels(x0), photo=True)
        svg.text(242, 100, "whole image", size=11, color="muted", anchor="middle")
        svg.arrow(272, 58, 310, 62)
        box(314, 46, 106, "target encoder", "sees everything", "rule")
        svg.arrow(367, 94, 367, 110)
        chips(335, 116, "tint1")
        svg.text(367, 150, "target", size=12, color="muted", anchor="middle")
    svg.appear(targeted, 4.2)
    with svg.group() as loss:
        svg.polyline([(401, 122), (428, 122), (428, 286), (401, 286)], color="accent", width=1.5, dash="4 4")
        svg.text(424, 190, "loss", size=12, color="accent", anchor="end")
    svg.appear(loss, 5.4)
    with svg.group() as average:
        svg.polyline([(228, 210), (228, 176), (296, 176), (296, 84), (312, 84)], color="muted", width=1.25,
                     dash="2 4")
        svg.text(236, 168, "average of weights", size=11, color="muted")
    svg.appear(average, 6.4)
    svg.save(HERE / "jepa-step.svg")


def cfg_step_figure():
    """Classifier-free guidance as arrows: the model's prediction with the caption and without it, the
    difference between them, and the guided prediction that follows the difference further."""
    width, height = 440, 300
    origin, uncond, cond, scale = np.array([60.0, 230.0]), np.array([150.0, -40.0]), np.array([170.0, -95.0]), 2.2
    guided = uncond + scale * (cond - uncond)
    svg = Figure(width, height, seconds=11, label="Classifier-free guidance. From the noisy image, the model's "
                 "prediction without a caption and with the caption 'a red rose'; their difference points where "
                 "the caption pulls, and the guided prediction follows it further, here at scale 2.2.")
    svg.rect(0.5, 0.5, width - 1, height - 1, fill="surface", rx=10)
    svg.circle(*origin, 6, fill="text")
    svg.text(origin[0] - 8, origin[1] + 24, "xₜ", size=14, mono=True)
    with svg.group() as plain:
        svg.arrow(*origin, *(origin + uncond), color="muted", width=2)
        svg.text(*(origin + uncond + [8, 18]), "no caption", size=13, color="muted")
    svg.appear(plain, 0.4)
    with svg.group() as captioned:
        svg.arrow(*origin, *(origin + cond), color="text", width=2)
        svg.text(*(origin + cond + [20, 6]), "“a red rose”", size=13)
    svg.appear(captioned, 1.4)
    pull = svg.line(*(origin + uncond), *(origin + cond), color="accent", width=1.5, dash="4 4")
    svg.appear(pull, 2.6)
    svg.appear(svg.text(*(origin + (uncond + cond) / 2 + [10, 10]), "the caption's pull", size=13,
                        color="accent"), 2.8)
    with svg.group() as followed:
        svg.line(*(origin + cond), *(origin + guided), color="accent", width=1.5, dash="4 4")
        svg.arrow(*origin, *(origin + guided), color="accent", width=2.5)
        svg.text(*(origin + guided + [-40, -14]), f"guided, s = {scale:g}", size=13, color="accent", weight=600)
    svg.appear(followed, 4.2)
    svg.appear(svg.text(24, 32, "ε_guided = ε_uncond + s (ε_cond − ε_uncond)", size=13, mono=True), 5.2)
    svg.save(HERE / "cfg-step.svg")


def cfg_sweep_figure():
    """The guided prediction as the scale s sweeps from 0 to 6: at 0 the plain prediction, at 1 the captioned
    one, past 1 further along the caption's pull."""
    width, height = 440, 270
    origin, uncond, cond = np.array([40.0, 236.0]), np.array([100.0, -10.0]), np.array([125.0, -40.0])
    scales = [0, 1, 2, 3, 4, 6]
    svg = Figure(width, height, seconds=11, label="The guided prediction as the guidance scale grows from 0 to 6: "
                 "at 0 it is the prediction without a caption, at 1 the captioned one, and past 1 it reaches "
                 "further along the caption's pull.")
    svg.rect(0.5, 0.5, width - 1, height - 1, fill="surface", rx=10)
    svg.circle(*origin, 6, fill="text")
    far = uncond + scales[-1] * (cond - uncond)
    svg.line(*(origin + uncond), *(origin + far), color="rule", width=1.25, dash="4 4")
    svg.arrow(*origin, *(origin + uncond), color="muted", width=1.5)
    svg.arrow(*origin, *(origin + cond), color="text", width=1.5)
    svg.text(*(origin + uncond + [6, 20]), "s = 0", size=12, mono=True, color="muted")
    svg.text(*(origin + cond + [-52, -8]), "s = 1", size=12, mono=True)
    times = [0.5 + 1.1 * i for i in range(len(scales))]
    arrows, readouts = [], []
    for s_ in scales:
        tip = origin + uncond + s_ * (cond - uncond)
        arrows.append(svg.arrow(*origin, *tip, color="accent", width=2.5))
        readouts.append(svg.text(width - 24, 36, f"s = {s_:g}", size=16, mono=True, weight=600, color="accent",
                                 anchor="end"))
    svg.show_in_turn(arrows, times)
    svg.show_in_turn(readouts, times)
    svg.text(24, 36, "guidance scale", size=13, color="muted")
    svg.save(HERE / "cfg-sweep.svg")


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
         (("Stage 5", "librime_xla.so in XLA:GPU"), ("Stage 6", "rime_cuda, one CUDA graph"),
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
    boxes = (("jax.jit", ["traces the Transaction,", "forward and backward"], False),
             ("FitSearch", ["takes a rung: splits,", "remat, in_backward"], True),
             ("XLA compile", ["reports the memory", "the step needs"], False),
             ("read the ELF", ["registers and stack", "of every kernel"], True),
             ("cached", ["by computation, device", "and jaxlib build"], False))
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


def recorded_frames(notebook: str, cell: int) -> list[np.ndarray]:
    """The camera frames a notebook's recorded output holds, as uint8 arrays.

    A `dew.figures.images` output embeds its pictures in the output's HTML as
    base64, so a concept figure can redraw a recorded frame instead of a
    placeholder box, with no new run.
    """
    import base64
    import io
    import json
    import re

    path = HERE.parents[1] / "tutorials" / notebook
    book = json.loads(path.read_text())
    html = "".join("".join(output.get("data", {}).get("text/html", []))
                   for output in book["cells"][cell].get("outputs", []))
    frames = []
    for encoded in re.findall(r"data:image/\w+;base64,([A-Za-z0-9+/=]+)", html):
        frames.append(np.asarray(Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGB")))
    if not frames:
        raise ValueError(f"no recorded frames in {notebook} cell {cell}")
    return frames


def camera_tile(svg: Figure, x, y, size, frame):
    """One recorded camera frame, `size` wide, with a rule around it."""
    svg.image(x, y, size, frame, photo=True)
    svg.rect(x, y, size, size, fill="none", stroke="rule", rx=3)


def world_loop_figure():
    """One rollout loop, two kinds of step: a simulator's physics and a world model's prior both answer
    step(state, action) with the next thing the policy reads and a reward, so the same scan runs either.
    Only in the simulator is that thing the cartpole's five numbers; a `LatentEnv` step answers with the
    latent's feature, [h, z] joined (512 + 32 x 4 = 640 wide at this notebook's sizes)."""
    width, height = 440, 316
    svg = Figure(width, height, seconds=11, label="One loop. What the policy reads goes in, the policy's "
                 "action goes to a step, and the step answers with the next thing to read and a reward. The "
                 "step can be a simulator's physics, whose state is the cartpole and whose observation is "
                 "five numbers, or a world model's prior, whose state is a latent and whose answer is the "
                 "latent feature, h and z joined. The same scan runs both.")
    svg.rect(0.5, 0.5, width - 1, height - 1, fill="surface", rx=10)
    with svg.group() as seen:
        box(svg, 20, 44, 118, 62, "observation", ["what it reads"])
    svg.appear(seen, 0.3)
    with svg.group() as chosen:
        svg.arrow(140, 75, 164, 75)
        box(svg, 166, 44, 108, 62, "policy", ["reads, chooses"], accent=True)
    svg.appear(chosen, 1.1)
    with svg.group() as acted:
        svg.arrow(276, 75, 300, 75)
        box(svg, 302, 44, 118, 62, "action", ["1 number here"])
    svg.appear(acted, 1.9)
    with svg.group() as stepped:
        svg.arrow(361, 108, 361, 136)
        svg.rect(166, 140, 254, 76, fill="raised", stroke="accent", rx=8)
        svg.text(178, 163, "step(state, action)", size=14, mono=True, weight=600)
        svg.rect(178, 172, 110, 34, fill="tint1", stroke="none", rx=5)
        svg.text(233, 193, "physics", size=13, anchor="middle")
        svg.rect(298, 172, 110, 34, fill="accent_fill", stroke="none", rx=5)
        svg.text(353, 193, "prior", size=13, anchor="middle")
        svg.text(178, 234, "state: the cartpole, or a latent (h, z)", size=12, color="muted")
    svg.appear(stepped, 2.9)
    back = svg.polyline([(166, 178), (79, 178), (79, 110)], color="accent", width=1.5)
    svg.draw(back, 4.0, 5.2)
    svg.appear(svg.text(20, 196, "next reading", size=12, color="accent"), 4.6)
    svg.appear(svg.text(20, 214, "and reward", size=12, color="accent"), 4.9)
    svg.appear(svg.text(width / 2, 262, "the policy reads 5 numbers from the simulator, or the", size=12,
                        color="muted", anchor="middle"), 5.6)
    svg.appear(svg.text(width / 2, 280, "640-wide [h, z] feature in imagination", size=12, color="muted",
                        anchor="middle"), 5.8)
    svg.appear(svg.text(width / 2, 302, "one scan, env_rollout, whichever step", size=13, color="muted",
                        anchor="middle"), 6.2)
    svg.save(HERE / "world-loop.svg")


def world_rssm_figure():
    """One RSSM step: the deterministic state h carries the past, the categoricals z carry what h cannot
    know, drawn from the posterior with the observation and from the prior without it."""
    label = ("One step of DreamerV3's latent. The deterministic state h, 512 numbers from a block GRU, "
             "carries the past. The stochastic part z is 32 categorical draws: from the posterior when the "
             "step's observation is there to read, and from the prior, h alone, when the model imagines. "
             "Training pulls the prior toward the posterior. The two together feed heads that rebuild the "
             "observation and predict reward and continuation.")
    for narrow in (False, True):
        width, height = (360, 392) if narrow else (440, 246)
        svg = Figure(width, height, seconds=11, label=label)
        svg.rect(0.5, 0.5, width - 1, height - 1, fill="surface", rx=10)

        def draws(x, y, fill, dashed):
            for k in range(7):
                svg.rect(x + k * 17, y, 13, 20, fill=fill,
                         stroke="muted" if dashed else "none", rx=3)
            svg.text(x + 7 * 17 + 4, y + 15, "…", size=14, color="muted")

        if narrow:
            with svg.group() as memory:
                box(svg, 18, 24, 150, 62, "h (512)", ["GRU memory"])
                box(svg, 192, 24, 150, 62, "observation", ["this step's"])
            svg.appear(memory, 0.3)
            with svg.group() as posterior:
                svg.arrow(93, 88, 70, 112)
                svg.arrow(267, 88, 96, 112)
                svg.text(18, 126, "posterior: h + observation", size=12, color="muted")
                draws(18, 134, "accent", False)
            svg.appear(posterior, 1.4)
            with svg.group() as prior:
                svg.text(18, 180, "prior: h alone", size=12, color="muted")
                draws(18, 188, "tint1", True)
            svg.appear(prior, 2.8)
            pull = svg.line(166, 186, 166, 158, color="accent", width=1.5, dash="3 3")
            svg.appear(pull, 4.0)
            svg.appear(svg.text(18, 230, "pulled close in training", size=12, color="accent"), 4.2)
            svg.appear(svg.text(18, 250, "z: 32 draws, 4 classes each here", size=12, color="muted"), 3.4)
            with svg.group() as heads:
                svg.text(18, 282, "[h, z] feeds", size=12, color="muted")
                for k, name in enumerate(("rebuild", "reward", "continue")):
                    x = 18 + k * 110
                    svg.rect(x, 292, 100, 30, fill="raised", stroke="rule", rx=5)
                    svg.text(x + 50, 311, name, size=12, anchor="middle")
            svg.appear(heads, 5.0)
            svg.appear(svg.text(width / 2, 352, "watching uses the top row;", size=13, color="muted",
                                anchor="middle"), 6.0)
            svg.appear(svg.text(width / 2, 372, "imagining, the bottom one", size=13, color="muted",
                                anchor="middle"), 6.2)
        else:
            with svg.group() as memory:
                box(svg, 18, 28, 140, 80, "h (512)", ["GRU memory", "of the past"])
                box(svg, 18, 150, 140, 56, "observation", ["this step's"])
            svg.appear(memory, 0.3)
            with svg.group() as posterior:
                svg.arrow(160, 61, 186, 61)
                svg.arrow(160, 172, 186, 68)
                svg.text(190, 44, "posterior: h + observation", size=12, color="muted")
                draws(190, 52, "accent", False)
            svg.appear(posterior, 1.4)
            with svg.group() as prior:
                svg.arrow(160, 82, 186, 114)
                svg.text(214, 98, "prior: h alone", size=12, color="muted")
                draws(190, 106, "tint1", True)
            svg.appear(prior, 2.8)
            pull = svg.line(202, 104, 202, 76, color="accent", width=1.5, dash="3 3")
            svg.appear(pull, 4.0)
            svg.appear(svg.text(190, 148, "pulled close in training", size=12, color="accent"), 4.2)
            svg.appear(svg.text(190, 168, "z: 32 draws, 4 classes each here", size=12, color="muted"), 3.4)
            with svg.group() as heads:
                svg.arrow(332, 62, 350, 62)
                svg.text(352, 44, "[h, z] feeds", size=12, color="muted")
                for k, name in enumerate(("rebuild", "reward", "continue")):
                    svg.rect(352, 52 + k * 38, 72, 28, fill="raised", stroke="rule", rx=5)
                    svg.text(388, 70 + k * 38, name, size=12, anchor="middle")
            svg.appear(heads, 5.0)
            svg.appear(svg.text(width / 2, 232, "watching uses the top row; imagining, the bottom one",
                                size=13, color="muted", anchor="middle"), 6.0)
        save_both(svg, "world-rssm", narrow)


def world_imagine_figure():
    """Imagination branching off a replayed run: 32 steps watched in the simulator fix the latent, then
    the prior runs on alone for 32 steps under the policy."""
    width, height = 440, 280
    svg = Figure(width, height, seconds=11, label="Imagination. A replayed run is watched for 32 steps, each "
                 "observation fixing the latent through the posterior. From there the observations stop and "
                 "the prior runs on alone for 32 steps, the policy acting on imagined latents and the reward "
                 "head scoring them. Three imagined continuations fan out, since each prior step draws its z.")
    svg.rect(0.5, 0.5, width - 1, height - 1, fill="surface", rx=10)
    y, x0, x1, x2 = 150, 28, 220, 412
    svg.text(x0, 52, "watched in the simulator", size=13, color="muted")
    svg.text(x2, 52, "imagined in the model", size=13, color="accent", anchor="end")
    real = svg.polyline([(x0 + k * (x1 - x0) / 7, y) for k in range(8)], color="text", width=2)
    svg.draw(real, 0.4, 2.2)
    for k in range(8):
        svg.appear(svg.circle(x0 + k * (x1 - x0) / 7, y, 5, fill="text"), 0.5 + 0.22 * k, 0.2)
    svg.appear(svg.text((x0 + x1) / 2, y + 30, "32 steps, posterior", size=12, color="muted",
                        anchor="middle"), 2.4)
    svg.line(x1, 66, x1, 236, color="rule", dash="4 4")
    svg.appear(svg.text(x1 - 8, y - 36, "observations stop", size=12, color="muted", anchor="end"), 2.8)
    for j, drift in enumerate((-52, 0, 52)):
        path = [(x1 + k * (x2 - x1) / 7, y + drift * (k / 7) ** 1.4) for k in range(8)]
        line = svg.polyline(path, color="accent", width=2 if drift == 0 else 1.25)
        svg.draw(line, 3.4 + 0.3 * j, 5.4 + 0.3 * j)
        for k, (px, py) in enumerate(path[1:], start=1):
            svg.appear(svg.circle(px, py, 4, fill="accent"), 3.8 + 0.3 * j + 0.22 * k, 0.2)
    svg.appear(svg.text((x1 + x2) / 2, 252, "32 steps, prior and policy alone", size=12, color="accent",
                        anchor="middle"), 6.2)
    svg.appear(svg.text(x0, 90, "reward read from the run", size=12, color="muted"), 2.6)
    svg.appear(svg.text(x2, 90, "reward from its head", size=12, color="accent", anchor="end"), 5.6)
    svg.save(HERE / "world-imagine.svg")


def world_shortcut_figure():
    """Shortcut forcing: a step of size d must land where two of its own half steps land. The large
    step's endpoint starts short of the half steps' landing and is pulled to it, which is what the
    training objective asks for; only the smallest step size is regressed to the clean latents."""
    width, height = 440, 300
    svg = Figure(width, height, seconds=11, label="Shortcut forcing. Each frame's latents sit somewhere "
                 "between noise and clean, at signal level tau. Two half steps of size d over 2 cross from "
                 "tau to tau plus d, the second starting where the first lands. One step of size d covers "
                 "the same stretch, and training pulls its endpoint to where the two half steps land. The "
                 "notebook generates each frame in four such large steps.")
    svg.rect(0.5, 0.5, width - 1, height - 1, fill="surface", rx=10)
    left, right = 36, 404
    start, mid, end = 110, 220, 330
    svg.line(left, 58, right, 58, color="rule")
    svg.text(left, 42, "noise, τ = 0", size=12, mono=True, color="muted")
    svg.text(right, 42, "clean, τ = 1", size=12, mono=True, color="muted", anchor="end")
    for x in (start, mid, end):
        svg.circle(x, 58, 5, fill="text")
        svg.line(x, 66, x, 206, color="rule", width=1, dash="3 4")
    svg.text(start, 82, "τ", size=13, mono=True, anchor="middle", color="muted")
    svg.text(mid, 82, "τ + d/2", size=12, mono=True, anchor="middle", color="muted")
    svg.text(end, 82, "τ + d", size=12, mono=True, anchor="middle", color="muted")
    svg.appear(svg.text((start + end) / 2, 106, "its own two half steps, d/2 each", size=12,
                        color="muted", anchor="middle"), 0.8)
    for j, (a, b) in enumerate(((start, mid), (mid, end))):
        half = svg.polyline([(a, 124), (b, 124)], color="text", width=2.5)
        svg.draw(half, 1.0 + 0.9 * j, 1.9 + 0.9 * j)
    for k, x in enumerate((start, mid, end)):
        svg.appear(svg.circle(x, 124, 5, fill="text"), 1.0 + 0.9 * k, 0.2)
    svg.appear(svg.text((start + end) / 2, 158, "one step, size d", size=12, color="accent",
                        anchor="middle"), 3.0)
    short = end - start - 48
    big = svg.polyline([(start, 176), (end, 176)], color="accent", width=2.5)
    svg.animate(big, {3.2: {"transform": f"scaleX({short / (end - start):.3f})"},
                      4.6: {"transform": f"scaleX({short / (end - start):.3f})"},
                      6.0: {"transform": "scaleX(1)"}}, origin="0% 50%")
    svg.appear(svg.circle(start, 176, 5, fill="accent"), 3.2, 0.2)
    tip = svg.circle(start + short, 176, 6, fill="accent")
    svg.animate(tip, {3.2: {"transform": "translateX(0px)", "opacity": 0},
                      3.5: {"transform": "translateX(0px)", "opacity": 1},
                      4.6: {"transform": "translateX(0px)", "opacity": 1},
                      6.0: {"transform": "translateX(48px)", "opacity": 1}})
    svg.appear(svg.text((start + end) / 2, 202, "training pulls its endpoint to theirs", size=13,
                        color="accent", anchor="middle", weight=600), 6.2)
    with svg.group() as cover:
        svg.line(left, 238, right, 238, color="rule")
        for k in range(5):
            x = left + k * (right - left) / 4
            svg.line(x, 230, x, 246, color="accent", width=2)
        svg.text(width / 2, 268, "so generation crosses in 4 large steps a frame", size=13, color="muted",
                 anchor="middle")
    svg.appear(cover, 7.0)
    svg.save(HERE / "world-shortcut.svg")


def world_racing_figure():
    """Gate racing split in two: the physics is a JAX Env stepped thousands at a time, the camera a host
    Simulator; a teacher reads the privileged views, the racing policy the image alone. The camera tile
    is a frame recorded in tutorial 12's racing cell, not a placeholder."""
    frame = recorded_frames("12-world-models.ipynb", 15)[0]
    label = ("First-person gate racing, split in two. On one side, the quadrotor physics is a JAX "
             "environment, so 4096 drones fly inside one jitted rollout and a teacher learns from the "
             "privileged state, the next gates' corners and the obstacles. On the other, a ray tracer "
             "outside JAX draws each drone's camera, stepped from the host a batch at a time; the racing "
             "policy sees that image alone, the next gate lit. The camera picture shown is a frame "
             "recorded in the tutorial.")
    for narrow in (False, True):
        width, height = (360, 540) if narrow else (440, 314)
        svg = Figure(width, height, seconds=11, label=label)
        svg.rect(0.5, 0.5, width - 1, height - 1, fill="surface", rx=10)
        if narrow:
            with svg.group() as physics:
                svg.text(18, 34, "in JAX: an Env", size=14, weight=600)
                box(svg, 18, 44, 324, 62, "FlightEnv", ["rotors, drag, lag, battery sag"])
                for r in range(2):
                    for c in range(8):
                        svg.circle(30 + c * 16, 126 + r * 16, 4, fill="tint1")
                svg.text(166, 132, "4096 at once", size=12, color="muted")
                box(svg, 18, 160, 324, 62, "teacher reads", ["state, gate corners, obstacles"], accent=True)
            svg.appear(physics, 0.4)
            with svg.group() as shared:
                svg.arrow(150, 226, 150, 252, color="accent", width=1.5)
                svg.arrow(190, 252, 190, 226, color="accent", width=1.5)
                svg.text(206, 244, "same race", size=12, color="accent")
            svg.appear(shared, 2.0)
            with svg.group() as camera:
                svg.text(18, 282, "outside JAX: a Simulator", size=14, weight=600)
                box(svg, 18, 292, 324, 62, "GateRace", ["drawn by a ray tracer"])
                camera_tile(svg, 18, 366, 72, frame)
                svg.text(102, 396, "camera image,", size=12, color="muted")
                svg.text(102, 414, "next gate lit", size=12, color="muted")
                box(svg, 18, 450, 324, 62, "policy reads", ["the image alone"], accent=True)
            svg.appear(camera, 3.0)
        else:
            with svg.group() as physics:
                svg.text(20, 36, "in JAX: an Env", size=14, weight=600)
                box(svg, 20, 48, 186, 72, "FlightEnv", ["rotors, drag, lag,", "battery sag"])
                for r in range(3):
                    for c in range(6):
                        svg.circle(36 + c * 16, 142 + r * 16, 4, fill="tint1")
                svg.text(126, 150, "4096 at once", size=12, color="muted")
                box(svg, 20, 202, 186, 78, "teacher reads", ["state, gate corners,", "obstacles"],
                    accent=True)
            svg.appear(physics, 0.4)
            with svg.group() as camera:
                svg.text(234, 36, "outside JAX: a Simulator", size=14, weight=600)
                box(svg, 234, 48, 186, 72, "GateRace", ["drawn by a ray tracer"])
                camera_tile(svg, 234, 132, 64, frame)
                svg.text(306, 160, "camera image,", size=12, color="muted")
                svg.text(306, 178, "next gate lit", size=12, color="muted")
                box(svg, 234, 202, 186, 78, "policy reads", ["the image alone"], accent=True)
            svg.appear(camera, 2.2)
            with svg.group() as shared:
                svg.arrow(208, 84, 232, 84, color="accent", width=1.5)
                svg.arrow(232, 100, 208, 100, color="accent", width=1.5)
            svg.appear(shared, 3.8)
            svg.appear(svg.text(width / 2, 302, "actions cross; only the drawing stays outside", size=12,
                                color="muted", anchor="middle"), 4.8)
        save_both(svg, "world-racing", narrow)


def sky_loop_figure():
    """The pilot's loop, 90 times a second: the camera, the sensed body rates and rotor speeds and the
    supplied flight plan into the world model's latent, the policy's thrust and body rates out; the
    privileged state is predicted in training and never read in flight. The camera tile is a frame
    recorded in tutorial 14's start cell."""
    frame = recorded_frames("14-camera-only-drone-racing.ipynb", 5)[0]
    label = ("The racing pilot's loop, 90 times a second. The camera image, the body rates and rotor "
             "speeds the drone senses, and the supplied flight plan of the next three gates go into the "
             "world model's latent; the policy reads that latent and answers with a thrust and three "
             "body rates, which fly the quadrotor and move the camera. The privileged state reaches the "
             "latent only as something to predict in training. It never reaches the policy. The camera "
             "picture shown is a frame recorded in the tutorial.")
    for narrow in (False, True):
        width, height = (360, 546) if narrow else (440, 336)
        svg = Figure(width, height, seconds=12, label=label)
        svg.rect(0.5, 0.5, width - 1, height - 1, fill="surface", rx=10)
        if narrow:
            with svg.group() as senses:
                camera_tile(svg, 132, 18, 96, frame)
                svg.text(180, 132, "camera, 64 px", size=12, anchor="middle", color="muted")
                for k, name in enumerate(("rates", "motors", "plan")):
                    x = 18 + k * 112
                    svg.rect(x, 142, 102, 24, fill="raised", stroke="rule", rx=4)
                    svg.text(x + 51, 158, name, size=12, mono=True, anchor="middle")
                svg.text(180, 184, "sensed: rates, motors · supplied: plan", size=12, color="muted",
                         anchor="middle")
            svg.appear(senses, 0.3)
            with svg.group() as latent:
                svg.arrow(180, 192, 180, 212)
                box(svg, 104, 214, 152, 66, "latent (h, z)", ["what the model keeps"], accent=True)
            svg.appear(latent, 1.6)
            with svg.group() as flown:
                svg.arrow(180, 282, 180, 302)
                box(svg, 104, 304, 152, 66, "policy", ["thrust, 3 body rates"])
                svg.arrow(180, 372, 180, 392)
                box(svg, 104, 394, 152, 58, "quadrotor", ["flies, view moves"])
            svg.appear(flown, 2.8)
            back = svg.polyline([(104, 423), (12, 423), (12, 66), (128, 66)], color="accent", width=1.5)
            svg.draw(back, 4.2, 5.6)
            svg.appear(svg.text(width / 2, 474, "the loop closes 90 times a second", size=12,
                                color="accent", anchor="middle"), 5.2)
            with svg.group() as hidden:
                svg.line(258, 247, 322, 247, color="muted", width=1.25, dash="4 4")
                svg.line(322, 247, 322, 508, color="muted", width=1.25, dash="4 4")
                svg.line(322, 508, 284, 508, color="muted", width=1.25, dash="4 4")
                svg.rect(80, 484, 200, 48, fill="none", stroke="muted", rx=6)
                svg.text(180, 505, "privileged state", size=13, anchor="middle", color="muted")
                svg.text(180, 523, "predicted in training only", size=12, anchor="middle", color="muted")
            svg.appear(hidden, 6.4)
        else:
            with svg.group() as senses:
                camera_tile(svg, 20, 36, 84, frame)
                svg.text(62, 138, "camera, 64 px", size=12, anchor="middle", color="muted")
                for k, name in enumerate(("rates", "motors", "plan")):
                    y = 148 + k * 26
                    svg.rect(20, y, 84, 22, fill="raised", stroke="rule", rx=4)
                    svg.text(62, y + 16, name, size=12, mono=True, anchor="middle")
            svg.appear(senses, 0.3)
            with svg.group() as latent:
                svg.arrow(106, 78, 146, 78)
                svg.arrow(106, 186, 146, 108)
                box(svg, 150, 52, 124, 76, "latent (h, z)", ["what the model", "keeps of the flight"],
                    accent=True)
            svg.appear(latent, 1.6)
            with svg.group() as flown:
                svg.arrow(276, 90, 304, 90)
                box(svg, 308, 52, 112, 76, "policy", ["thrust and", "3 body rates"])
                svg.arrow(364, 130, 364, 160)
                box(svg, 308, 164, 112, 62, "quadrotor", ["flies, the view", "moves"])
            svg.appear(flown, 2.8)
            back = svg.polyline([(364, 228), (364, 246), (62, 246), (62, 224)], color="accent", width=1.5)
            svg.draw(back, 4.2, 5.6)
            svg.appear(svg.text(150, 238, "90 times a second", size=12, color="accent",
                                anchor="middle"), 5.2)
            with svg.group() as hidden:
                svg.line(212, 130, 212, 266, color="muted", width=1.25, dash="4 4")
                svg.rect(122, 270, 220, 50, fill="none", stroke="muted", rx=6)
                svg.text(232, 292, "privileged state", size=13, anchor="middle", color="muted")
                svg.text(232, 310, "predicted in training only", size=12, anchor="middle", color="muted")
            svg.appear(hidden, 6.4)
        save_both(svg, "sky-loop", narrow)


def sky_informed_figure():
    """The informed latent: it learns to predict the privileged state, the rates and the rotor speeds,
    and rebuilds no image at all. The camera tile is a frame recorded in tutorial 14's start cell."""
    frame = recorded_frames("14-camera-only-drone-racing.ipynb", 5)[1]
    label = ("What the world model's latent learns to say. From the camera image, the sensed rates and "
             "rotor speeds and the supplied plan it must predict the privileged state, the position, "
             "velocity and orientation the policy never reads, and also the body rates and rotor speeds. "
             "It rebuilds no image: that decoder's weight is zero. To predict where the drone is, the "
             "latent has to hold where the drone is, which is what the policy then flies from.")
    heads = (("state", "where it is", True), ("rates", "how it turns", True),
             ("motors", "rotor speeds", True), ("image", "not rebuilt", False))
    for narrow in (False, True):
        width, height = (360, 478) if narrow else (440, 290)
        svg = Figure(width, height, seconds=11, label=label)
        svg.rect(0.5, 0.5, width - 1, height - 1, fill="surface", rx=10)
        if narrow:
            with svg.group() as inputs:
                camera_tile(svg, 18, 22, 64, frame)
                svg.text(50, 104, "image", size=12, mono=True, anchor="middle", color="muted")
                svg.text(96, 48, "rates, motors (sensed),", size=12, color="muted")
                svg.text(96, 66, "plan (supplied)", size=12, color="muted")
            svg.appear(inputs, 0.3)
            with svg.group() as middle:
                svg.arrow(80, 86, 120, 116)
                box(svg, 96, 118, 168, 66, "latent (h, z)", ["2048 and 32 x 16"], accent=True)
            svg.appear(middle, 1.2)
            svg.appear(svg.arrow(180, 186, 180, 206, color="accent", width=1.5), 2.0)
            for k, (name, note, on) in enumerate(heads):
                y = 210 + k * 50
                with svg.group() as head:
                    svg.rect(70, y, 220, 40, fill="accent_fill" if on else "surface",
                             stroke="accent" if on else "rule", rx=6)
                    svg.text(84, y + 19, name, size=13, mono=True, weight=600 if on else 400,
                             color="text" if on else "muted")
                    svg.text(84, y + 34, note, size=12, color="muted")
                    if not on:
                        svg.text(276, y + 27, "×", size=18, color="muted", anchor="middle")
                svg.appear(head, 2.2 + 0.7 * k)
            svg.appear(svg.text(width / 2, 438, "to predict the state,", size=13, color="accent",
                                anchor="middle"), 5.6)
            svg.appear(svg.text(width / 2, 458, "the latent must hold it", size=13, color="accent",
                                anchor="middle"), 5.8)
        else:
            with svg.group() as inputs:
                camera_tile(svg, 20, 44, 72, frame)
                svg.text(56, 134, "image", size=12, mono=True, anchor="middle", color="muted")
                svg.text(20, 162, "rates, motors", size=12, color="muted")
                svg.text(20, 180, "(sensed), plan", size=12, color="muted")
                svg.text(20, 198, "(supplied)", size=12, color="muted")
            svg.appear(inputs, 0.3)
            with svg.group() as middle:
                svg.arrow(96, 90, 148, 110)
                box(svg, 152, 84, 118, 72, "latent (h, z)", ["2048 and 32 x 16"], accent=True)
            svg.appear(middle, 1.2)
            for k, (name, note, on) in enumerate(heads):
                y = 36 + k * 58
                with svg.group() as head:
                    svg.arrow(272, 120, 294, y + 20, color="accent" if on else "muted",
                              width=1.5 if on else 1.0)
                    svg.rect(298, y, 122, 40, fill="accent_fill" if on else "surface",
                             stroke="accent" if on else "rule", rx=6)
                    svg.text(310, y + 19, name, size=13, mono=True, weight=600 if on else 400,
                             color="text" if on else "muted")
                    svg.text(310, y + 34, note, size=12, color="muted")
                    if not on:
                        svg.text(406, y + 27, "×", size=18, color="muted", anchor="middle")
                svg.appear(head, 2.2 + 0.7 * k)
            svg.appear(svg.text(width / 2, 270, "to predict the state, the latent must hold it", size=13,
                                color="accent", anchor="middle"), 5.6)
        save_both(svg, "sky-informed", narrow)


def sky_matched_figure():
    """The matched evaluation as a procedure: one key deals the same starts to the untrained and the
    trained policy, and each drone's first episode is scored. No run results live in this figure; the
    recorded scores stay in the notebook's output and its prose."""
    width, height = 440, 300
    svg = Figure(width, height, seconds=11, label="The matched evaluation. One key deals the same starts "
                 "to both policies: the same 16 drones, gates and first metres. The untrained policy, as "
                 "first drawn, and the trained policy each fly those starts, and each drone is scored on "
                 "its first episode alone.")
    svg.rect(0.5, 0.5, width - 1, height - 1, fill="surface", rx=10)
    with svg.group() as dealt:
        box(svg, 40, 30, 150, 60, "one key", ["deals the starts"])
        svg.arrow(192, 60, 244, 60)
        box(svg, 248, 30, 152, 60, "same starts", ["for all 16 drones"], accent=True)
    svg.appear(dealt, 0.4)
    with svg.group() as flown:
        svg.arrow(290, 92, 140, 132)
        svg.arrow(330, 92, 300, 132)
        box(svg, 40, 136, 170, 60, "untrained", ["policy, as first drawn"])
        box(svg, 230, 136, 170, 60, "trained", ["policy, after the run"], accent=True)
    svg.appear(flown, 2.0)
    with svg.group() as scored:
        svg.arrow(125, 198, 170, 230, color="accent", width=1.5)
        svg.arrow(315, 198, 270, 230, color="accent", width=1.5)
        svg.rect(85, 234, 270, 42, fill="raised", stroke="accent", rx=7)
        svg.text(220, 260, "each drone's first episode is scored", size=13, anchor="middle")
    svg.appear(scored, 3.8)
    svg.save(HERE / "sky-matched.svg")


def sky_twin_figure():
    """The pilot's view: the 64-pixel race chooses each action and the 256-pixel race, started from the
    same seed, flies the same action for the film. The tiles are frames recorded in tutorial 14's start
    cell, shown small in the deciding lane and large in the filmed one. The two races agree only while
    an episode runs uninterrupted, since just the deciding side restarts a finished drone."""
    frames = recorded_frames("14-camera-only-drone-racing.ipynb", 5)[:4]
    width, height = 440, 308
    svg = Figure(width, height, seconds=11, label="How the film is made. The top race draws at 64 pixels, "
                 "the size the policy flies from, and chooses each action. The bottom race draws at 256 "
                 "pixels and takes the same action at every step, both races started from the same seed. "
                 "While an episode runs uninterrupted the film shows that episode; a drone whose episode "
                 "ends is restarted on the deciding side only, which would break the match.")
    svg.rect(0.5, 0.5, width - 1, height - 1, fill="surface", rx=10)
    with svg.group() as deciding:
        svg.text(20, 34, "64 px: decides", size=13, weight=600)
        svg.text(420, 34, "what the policy sees", size=12, color="muted", anchor="end")
        for k, frame in enumerate(frames):
            camera_tile(svg, 20 + k * 62, 44, 52, frame)
    svg.appear(deciding, 0.4)
    with svg.group() as shared:
        for k in range(4):
            x = 46 + k * 62
            svg.arrow(x, 100, x + 10, 146, color="accent", width=1.25)
        svg.text(296, 118, "the same action", size=13, color="accent")
        svg.text(296, 136, "at every step", size=13, color="accent")
    svg.appear(shared, 2.2)
    with svg.group() as filmed:
        svg.text(20, 172, "256 px: filmed", size=13, weight=600)
        svg.text(420, 172, "what we watch", size=12, color="muted", anchor="end")
        for k, frame in enumerate(frames):
            camera_tile(svg, 20 + k * 82, 182, 72, frame)
    svg.appear(filmed, 3.2)
    svg.appear(svg.text(width / 2, 276, "one seed: the same starts in both races", size=13, color="muted",
                        anchor="middle"), 4.6)
    svg.appear(svg.text(width / 2, 296, "identical while each episode runs uninterrupted", size=12,
                        color="muted", anchor="middle"), 5.0)
    svg.save(HERE / "sky-twin.svg")


FIGURES = {"mesh": mesh_figure, "training-loop": training_step_figure, "data-pipeline": data_figure,
           "diffusion-forward": diffusion_figure, "moe-routing": moe_routing_figure,
           "post-training": post_training_figure, "rlvr-loop": rlvr_loop_figure,
           "rlvr-advantage": rlvr_advantage_figure, "rlvr-sequence": rlvr_sequence_figure,
           "rlvr-clip": rlvr_clip_figure, "rlvr-kl": rlvr_kl_figure, "edm-step": edm_step_figure,
           "edm-noise": edm_noise_figure, "samplers-paths": samplers_paths_figure,
           "cfg-step": cfg_step_figure, "cfg-sweep": cfg_sweep_figure, "sft-mask": sft_mask_figure,
           "pretrained-round-trip": pretrained_round_trip_figure, "jepa-step": jepa_step_figure,
           "lm-next-token": lm_next_token_figure, "agent-episode": agent_episode_figure,
           "agent-lanes": agent_lanes_figure, "engine-lowering": engine_lowering_figure,
           "engine-lowering-pipeline": engine_lowering_pipeline_figure,
           "engine-fusion": engine_fusion_figure, "engine-cost": engine_cost_figure,
           "engine-graph": engine_graph_figure, "dlm-masks": dlm_masks_figure,
           "dlm-unmasking": dlm_unmasking_figure, "inference-kv-prefix": inference_kv_prefix_figure,
           "inference-spec-loop": inference_spec_loop_figure, "lm-loop-mhc": lm_loop_mhc_figure,
           "lm-qsa-wy": lm_qsa_wy_figure, "lm-packed-forks": lm_packed_forks_figure,
           "arch-system-overview": arch_system_overview_figure,
           "arch-compile-ladder": arch_compile_ladder_figure, "arch-rime-stages": arch_rime_stages_figure,
           "checkpoints-planecodec": checkpoints_planecodec_figure,
           "perf-fitsearch-inbackward": perf_fitsearch_inbackward_figure,
           "perf-ratio-weighted": perf_ratio_weighted_figure,
           "world-loop": world_loop_figure, "world-rssm": world_rssm_figure,
           "world-imagine": world_imagine_figure, "world-shortcut": world_shortcut_figure,
           "world-racing": world_racing_figure, "sky-loop": sky_loop_figure,
           "sky-informed": sky_informed_figure, "sky-matched": sky_matched_figure,
           "sky-twin": sky_twin_figure}


if __name__ == "__main__":
    prefixes = tuple(sys.argv[1:]) or ("",)
    for name, draw in FIGURES.items():
        if name.startswith(prefixes):
            draw()
