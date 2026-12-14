"""Shared colors, image helpers and the two drawers (graph + array)."""
import io
import os

import matplotlib
matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.patches import Patch
from PIL import Image

GRAY, BLUE, GREEN, ORANGE = "#D3D1C7", "#85B7EB", "#97C459", "#EF9F27"
RED, PURPLE, TREE = "#E24B4A", "#AFA9EC", "#3B6D11"
EDGE, FADED = "#5F5E5A", "#B4B2A9"
INF = float("inf")


def fmt(x):
    return "inf" if x == INF else str(x)


def fig_to_image(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def save_animation(images, out_dir, name, step_ms):
    os.makedirs(out_dir, exist_ok=True)
    gif = os.path.join(out_dir, f"{name}.gif")
    png = os.path.join(out_dir, f"{name}.png")
    durations = [step_ms] * (len(images) - 1) + [4000]  # pause on the result
    images[0].save(gif, save_all=True, append_images=images[1:], duration=durations, loop=0)
    images[-1].save(png)
    return gif, png


def _footer(fig, snap):
    y = 0.02
    fig.text(0.5, y, snap.get("text", ""), ha="center", fontsize=11, style="italic")
    for line in reversed(snap.get("lines", [])):
        y += 0.04
        fig.text(0.5, y, line, ha="center", fontsize=11)


def _legend(ax, items):
    if items:
        ax.legend(handles=[Patch(color=c, label=l) for c, l in items], loc="upper left",
                  bbox_to_anchor=(0, 1.04), ncol=len(items), fontsize=9, frameon=False)


# ---------------------------------------------------------------------------
# Graph drawer
# snap = {node_color, node_label, edge_color, edge_width, dashed, lines, text}
# ---------------------------------------------------------------------------
def draw_graph(g, snap, title, legend):
    G = nx.DiGraph() if g.directed else nx.Graph()
    G.add_nodes_from(g.nodes)
    for u, v, w in g.edges:
        G.add_edge(u, v)

    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=100)
    ax.set_axis_off()
    size = 2400 if max(len(n) for n in g.nodes) <= 3 else 3600

    ecolor, ewidth, dashed = snap.get("edge_color", {}), snap.get("edge_width", {}), snap.get("dashed", set())
    for u, v, w in g.edges:
        k = g.key(u, v)
        style = "dashed" if k in dashed else "solid"
        color = ecolor.get(k, FADED if k in dashed else EDGE)
        width = ewidth.get(k, 3.5 if k in ecolor else 1.5)
        extra = dict(arrows=True, arrowsize=20) if g.directed else {}
        nx.draw_networkx_edges(G, g.pos, edgelist=[(u, v)], ax=ax, edge_color=color, width=width,
                               style=style, node_size=size, **extra)
    if g.weighted:
        labels = {(u, v): w for u, v, w in g.edges}
        nx.draw_networkx_edge_labels(G, g.pos, edge_labels=labels, ax=ax, font_size=11, rotate=False,
                                     bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))

    colors = [snap.get("node_color", {}).get(n, GRAY) for n in G.nodes]
    nx.draw_networkx_nodes(G, g.pos, ax=ax, node_color=colors, node_size=size,
                           edgecolors="#444441", linewidths=1)
    labels = snap.get("node_label") or {n: n for n in G.nodes}
    nx.draw_networkx_labels(G, g.pos, labels=labels, ax=ax, font_size=10 if size > 2400 else 12,
                            font_weight="bold")

    _legend(ax, legend)
    ax.set_title(title, fontsize=14, pad=30)
    ax.margins(0.14)
    fig.subplots_adjust(bottom=0.06 + 0.04 * (len(snap.get("lines", [])) + 1))
    _footer(fig, snap)
    return fig


# ---------------------------------------------------------------------------
# Array drawer (bars)
# snap = {values, colors, marks{index: "i"}, lines, text}
# ---------------------------------------------------------------------------
def draw_array(snap, title, legend):
    vals, colors = snap["values"], snap["colors"]
    n = len(vals)
    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=100)
    ax.bar(range(n), vals, color=colors, edgecolor="#444441", linewidth=0.8, width=0.75)

    top = max(max(vals), 1)
    low = min(min(vals), 0)
    for i, v in enumerate(vals):
        ax.text(i, v + top * 0.02 if v >= 0 else v - top * 0.06, str(v),
                ha="center", fontsize=12, fontweight="bold")
    marks = snap.get("marks", {})
    ax.set_xticks(range(n))
    ax.set_xticklabels([f"[{i}]\n{marks.get(i, '')}" for i in range(n)], fontsize=11)
    ax.set_ylim(low * 1.2, top * 1.18)
    ax.set_yticks([])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)

    _legend(ax, legend)
    ax.set_title(title, fontsize=14, pad=30)
    fig.subplots_adjust(bottom=0.16 + 0.04 * len(snap.get("lines", [])))
    _footer(fig, snap)
    return fig
