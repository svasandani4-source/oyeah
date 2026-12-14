"""
viz - step-by-step pictures for DSA algorithms.

    from viz import visualize, ALGORITHMS
    info = visualize("dijkstra")                       # class sample graph
    info = visualize("bfs", data="A-B, B-C, A-D")      # your own graph
    info = visualize("binary_search", data="5,1,9,3", target="9")
"""
from . import array_algos as arr
from . import graph_algos as gr
from .common import draw_array, draw_graph, fig_to_image, save_animation

# name -> (kind, function, default sample, short description)
ALGORITHMS = {
    "bfs": ("graph", gr.bfs, "undirected", "Breadth-first search (level by level)"),
    "dfs": ("graph", gr.dfs, "undirected", "Depth-first search (go deep, backtrack)"),
    "dijkstra": ("graph", gr.dijkstra, "directed", "Shortest paths, non-negative weights"),
    "bellman_ford": ("graph", gr.bellman_ford, "negative", "Shortest paths, negative weights OK"),
    "prim": ("graph", gr.prim, "undirected", "Minimum spanning tree, grow from one node"),
    "kruskal": ("graph", gr.kruskal, "undirected", "Minimum spanning tree, cheapest edges first"),
    "topological_sort": ("graph", gr.topological_sort, "dag", "Kahn's algorithm on a DAG"),
    "bubble_sort": ("array", arr.bubble_sort, None, "Swap neighbours, O(n^2)"),
    "selection_sort": ("array", arr.selection_sort, None, "Pick the minimum, O(n^2)"),
    "insertion_sort": ("array", arr.insertion_sort, None, "Insert like cards, O(n^2)"),
    "merge_sort": ("array", arr.merge_sort, None, "Divide and merge, O(n log n)"),
    "quick_sort": ("array", arr.quick_sort, None, "Pivot partition, O(n log n) average"),
    "heap_sort": ("array", arr.heap_sort, None, "Max-heap, O(n log n)"),
    "linear_search": ("array", arr.linear_search, None, "Check one by one, O(n)"),
    "binary_search": ("array", arr.binary_search, None, "Halve the range, O(log n)"),
}

ALIASES = {
    "breadth_first_search": "bfs", "depth_first_search": "dfs", "bellman": "bellman_ford",
    "topo": "topological_sort", "topological": "topological_sort", "topo_sort": "topological_sort",
    "kahn": "topological_sort", "toposort": "topological_sort", "mst": "kruskal",
    "bubble": "bubble_sort", "selection": "selection_sort", "insertion": "insertion_sort",
    "merge": "merge_sort", "quick": "quick_sort", "quicksort": "quick_sort", "heap": "heap_sort",
    "mergesort": "merge_sort", "heapsort": "heap_sort", "linear": "linear_search",
    "binary": "binary_search",
}


def normalize(name):
    key = name.strip().lower().replace("-", "_").replace(" ", "_").replace("'s", "")
    key = ALIASES.get(key, key)
    if key not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm '{name}'. Choose one of: {', '.join(ALGORITHMS)}")
    return key


def visualize(algorithm, data="", start="", target="", out_dir="outputs"):
    """Run one algorithm, draw every step. Returns a dict with paths, result and step texts."""
    name = normalize(algorithm)
    kind, fn, sample, desc = ALGORITHMS[name]
    title_name = {"bfs": "BFS", "dfs": "DFS", "bellman_ford": "Bellman-Ford"}.get(
        name, name.replace("_", " ").title())
    notes = []

    if kind == "graph":
        g = gr.parse_graph(data if data.strip() else gr.SAMPLES[sample])
        if name in ("prim", "kruskal") and g.directed:
            g = g.as_undirected()
            notes.append("MST needs an undirected graph, so edge directions were ignored.")
        if name == "topological_sort" and not g.directed:
            raise ValueError("Topological sort needs a DIRECTED graph. Use arrows: A->B, B->C")
        if name == "dijkstra" and any(w < 0 for _, _, w in g.edges):
            notes.append("Warning: Dijkstra can give WRONG answers with negative weights. "
                         "Use bellman_ford instead.")
        start = start.strip() or g.nodes[0]
        if start not in g.nodes:
            raise ValueError(f"Start node '{start}' is not in the graph. Nodes: {', '.join(g.nodes)}")
        snaps, result, legend = fn(g, start)
        title = f"{title_name} from {start}" if name not in ("kruskal", "topological_sort") else title_name
        images = [fig_to_image(draw_graph(g, s, f"{title}  -  step {i}", legend))
                  for i, s in enumerate(snaps)]
        step_ms = 1500
    else:
        values = arr.parse_numbers(data) if data.strip() else list(arr.SAMPLE)
        tgt = None
        if name.endswith("search"):
            raw = str(target).strip()
            try:
                tgt = (int(float(raw)) if float(raw).is_integer() else float(raw)) if raw else values[2]
            except ValueError:
                raise ValueError(f"Target must be a number, got '{target}'")
        snaps, result, legend = fn(values, tgt)
        title = title_name + (f" for {tgt}" if tgt is not None else "")
        images = [fig_to_image(draw_array(s, f"{title}  -  step {i}", legend))
                  for i, s in enumerate(snaps)]
        step_ms = 1000

    gif, png = save_animation(images, out_dir, name, step_ms)
    return dict(algorithm=name, gif=gif, png=png, result=result, notes=notes,
                steps=[s["text"] for s in snaps])
