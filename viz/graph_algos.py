"""Graph algorithms that record a snapshot at every important step.

Every function: (graph, start) -> (snapshots, result_text, legend)
"""
import heapq
import re
from collections import deque

import networkx as nx

from .common import BLUE, FADED, GRAY, GREEN, INF, ORANGE, PURPLE, RED, TREE, fmt

# Fixed positions for the A-F class graphs (x, y)
POS6 = {"A": (0, 1), "B": (1, 2), "C": (1, 0), "D": (2, 2), "E": (2, 0), "F": (3, 1)}

SAMPLES = {
    "undirected": "A-B:4, A-C:2, B-C:5, B-D:10, C-E:3, D-E:4, D-F:11, E-F:8",
    "directed": "A->B:4, A->C:2, B->C:5, B->D:10, C->E:3, D->F:11, E->D:4",
    "negative": "A->B:4, A->C:2, C->B:-1, B->D:3, C->E:4, E->D:-2, D->F:2, E->F:5",
    "dag": ("Python->DataStruct, Python->Discrete, Discrete->Graphs, DataStruct->Graphs, "
            "DataStruct->Algorithms, Graphs->Dijkstra, Algorithms->Dijkstra"),
}


class Graph:
    def __init__(self, nodes, edges, directed):
        self.nodes, self.edges, self.directed = nodes, edges, directed
        self.weighted = any(w != 1 for _, _, w in edges)
        self.adj = {n: [] for n in nodes}
        for u, v, w in edges:
            self.adj[u].append((v, w))
            if not directed:
                self.adj[v].append((u, w))
        for n in self.adj:
            self.adj[n].sort()
        self.pos = self._layout()

    def key(self, u, v):
        """Edge id: (u, v) for directed graphs, sorted pair for undirected."""
        return (u, v) if self.directed else tuple(sorted((u, v)))

    def as_undirected(self):
        return Graph(self.nodes, self.edges, directed=False)

    def _layout(self):
        if set(self.nodes) <= set(POS6):
            return {n: POS6[n] for n in self.nodes}
        G = nx.DiGraph() if self.directed else nx.Graph()
        G.add_nodes_from(self.nodes)
        G.add_edges_from((u, v) for u, v, _ in self.edges)
        if self.directed and nx.is_directed_acyclic_graph(G):
            for level, layer in enumerate(nx.topological_generations(G)):
                for n in layer:
                    G.nodes[n]["layer"] = level
            return nx.multipartite_layout(G, subset_key="layer")
        return nx.spring_layout(G, seed=7)


def parse_graph(text):
    """'A-B:4, B-C' (undirected) or 'A->B:4, B->C:-2' (directed). Weight defaults to 1."""
    nodes, edges, directed = [], [], None
    for part in re.split(r"[,;\n]+", text):
        part = part.strip()
        if not part:
            continue
        m = re.match(r"^(\w+)\s*(->|-)\s*(\w+)\s*(?::\s*(-?\d+(?:\.\d+)?))?$", part)
        if not m:
            raise ValueError(f"Cannot read '{part}'. Write edges like A-B:4 or A->B:4")
        u, arrow, v, w = m.groups()
        if directed is None:
            directed = arrow == "->"
        elif directed != (arrow == "->"):
            raise ValueError("Use only '-' (undirected) OR only '->' (directed), not both.")
        w = float(w) if w else 1
        w = int(w) if float(w).is_integer() else w
        edges.append((u, v, w))
        for n in (u, v):
            if n not in nodes:
                nodes.append(n)
    if not edges:
        raise ValueError("No edges found. Example: A-B:4, B-C:2")
    if len(nodes) > 12:
        raise ValueError("Please use at most 12 nodes so the pictures stay readable.")
    return Graph(nodes, edges, directed)


# ---------------------------------------------------------------------------
# BFS
# ---------------------------------------------------------------------------
def bfs(g, start):
    snaps, level, queue, done, tree = [], {start: 0}, deque([start]), [], set()

    def snap(text, cur=None, edge=None):
        nc = {n: ORANGE if n == cur else GREEN if n in done else BLUE if n in level else GRAY
              for n in g.nodes}
        ec = {e: TREE for e in tree}
        if edge:
            ec[g.key(*edge)] = RED
        snaps.append(dict(node_color=nc, edge_color=ec,
                          node_label={n: f"{n}\nlvl {level.get(n, '-')}" for n in g.nodes},
                          lines=[f"Queue (front -> back): [{', '.join(queue)}]",
                                 "Visit order: " + " -> ".join(done)], text=text))

    snap(f"Start at {start}: put it in the queue (level 0)")
    while queue:
        u = queue.popleft()
        snap(f"Take {u} from the FRONT of the queue", cur=u)
        for v, _ in g.adj[u]:
            if v not in level:
                level[v] = level[u] + 1
                queue.append(v)
                tree.add(g.key(u, v))
                snap(f"{u}->{v}: {v} is new -> level {level[v]}, add to BACK of queue", u, (u, v))
            else:
                snap(f"{u}->{v}: {v} already seen -> skip", u, (u, v))
        done.append(u)
    snap("Done! BFS visits nodes level by level (closest first)")
    legend = [(GRAY, "not seen"), (BLUE, "in queue"), (ORANGE, "current"), (GREEN, "done"),
              (TREE, "BFS tree edge")]
    return snaps, f"BFS order from {start}: {' -> '.join(done)}", legend


# ---------------------------------------------------------------------------
# DFS (recursive)
# ---------------------------------------------------------------------------
def dfs(g, start):
    snaps, visited, order, path, finished, tree = [], set(), [], [], [], set()

    def snap(text, cur=None, edge=None):
        nc = {n: ORANGE if n == cur else GREEN if n in finished else BLUE if n in path else GRAY
              for n in g.nodes}
        ec = {e: TREE for e in tree}
        if edge:
            ec[g.key(*edge)] = RED
        snaps.append(dict(node_color=nc, edge_color=ec,
                          lines=["Call stack (path): " + " -> ".join(path),
                                 "Visit order: " + " -> ".join(order)], text=text))

    def visit(u, came_from=None):
        visited.add(u)
        path.append(u)
        order.append(u)
        snap(f"Visit {u} - go as DEEP as possible", u, came_from)
        for v, _ in g.adj[u]:
            if v not in visited:
                tree.add(g.key(u, v))
                visit(v, (u, v))
                snap(f"Back at {u} (returned from {v})", u)
            else:
                snap(f"{u}->{v}: {v} already visited -> skip", u, (u, v))
        path.pop()
        finished.append(u)
        snap(f"{u} has no new neighbours -> finished, BACKTRACK")

    snap(f"Start DFS at {start}")
    visit(start)
    snap("Done! DFS goes deep first, then backtracks")
    legend = [(GRAY, "not visited"), (BLUE, "on stack"), (ORANGE, "current"), (GREEN, "finished"),
              (TREE, "DFS tree edge")]
    return snaps, f"DFS order from {start}: {' -> '.join(order)}", legend


# ---------------------------------------------------------------------------
# Dijkstra
# ---------------------------------------------------------------------------
def _path_edges(g, prev, end):
    edges, node = set(), end
    while prev.get(node) is not None:
        edges.add(g.key(prev[node], node))
        node = prev[node]
    return edges


def dijkstra(g, start):
    dist = {n: INF for n in g.nodes}
    prev = {n: None for n in g.nodes}
    dist[start] = 0
    heap, final, snaps = [(0, start)], set(), []

    def snap(text, cur=None, edge=None, tree=()):
        nc = {n: ORANGE if n == cur else GREEN if n in final else BLUE if dist[n] < INF else GRAY
              for n in g.nodes}
        ec = {e: TREE for e in tree}
        if edge:
            ec[g.key(*edge)] = RED
        snaps.append(dict(node_color=nc, edge_color=ec,
                          node_label={n: f"{n}\n{fmt(dist[n])}" for n in g.nodes},
                          lines=["Heap (dist, node): " + ", ".join(f"({d},{n})" for d, n in sorted(heap))],
                          text=text))

    snap(f"Start: dist({start}) = 0, all others = inf")
    while heap:
        d, u = heapq.heappop(heap)
        if u in final:
            continue
        final.add(u)
        snap(f"Pop {u} (smallest distance {d}) -> {u} is FINAL", u)
        for v, w in g.adj[u]:
            if d + w < dist[v]:
                old = fmt(dist[v])
                dist[v], prev[v] = d + w, u
                heapq.heappush(heap, (dist[v], v))
                snap(f"Relax {u}->{v}: {old} -> {dist[v]} (cheaper road found!)", u, (u, v))
    tree = set().union(*[_path_edges(g, prev, n) for n in g.nodes])
    snap("Done! Green edges = shortest-path tree from " + start, tree=tree)
    legend = [(GRAY, "unreached"), (BLUE, "guess"), (ORANGE, "current"), (GREEN, "final"),
              (TREE, "shortest paths")]
    result = ", ".join(f"{n}={fmt(dist[n])}" for n in g.nodes)
    return snaps, f"Shortest distances from {start}: {result}", legend


# ---------------------------------------------------------------------------
# Bellman-Ford (works with negative weights)
# ---------------------------------------------------------------------------
def bellman_ford(g, start):
    dist = {n: INF for n in g.nodes}
    prev = {n: None for n in g.nodes}
    dist[start] = 0
    all_edges = list(g.edges) + ([] if g.directed else [(v, u, w) for u, v, w in g.edges])
    snaps = []

    def snap(text, cur=None, edge=None, tree=(), round_no=0):
        nc = {n: ORANGE if n == cur else BLUE if dist[n] < INF else GRAY for n in g.nodes}
        ec = {e: TREE for e in tree}
        if edge:
            ec[g.key(*edge)] = RED
        snaps.append(dict(node_color=nc, edge_color=ec,
                          node_label={n: f"{n}\n{fmt(dist[n])}" for n in g.nodes},
                          lines=[f"Round {round_no} of max {len(g.nodes) - 1}"], text=text))

    snap(f"Start: dist({start}) = 0. Relax EVERY edge, up to {len(g.nodes) - 1} rounds")
    for r in range(1, len(g.nodes)):
        changed = False
        for u, v, w in all_edges:
            if dist[u] < INF and dist[u] + w < dist[v]:
                old = fmt(dist[v])
                dist[v], prev[v] = dist[u] + w, u
                changed = True
                snap(f"Relax {u}->{v} (w={w}): {old} -> {dist[v]}", v, (u, v), round_no=r)
        if not changed:
            snap(f"Round {r}: nothing changed -> stop early", round_no=r)
            break
    for u, v, w in all_edges:
        if dist[u] < INF and dist[u] + w < dist[v]:
            snap(f"Edge {u}->{v} can STILL be relaxed -> NEGATIVE CYCLE!", edge=(u, v))
            return snaps, "Negative cycle found - shortest paths are not defined", []
    tree = set().union(*[_path_edges(g, prev, n) for n in g.nodes])
    snap("Done! Green edges = shortest-path tree", tree=tree)
    legend = [(GRAY, "unreached"), (BLUE, "current best"), (ORANGE, "just updated"),
              (TREE, "shortest paths")]
    result = ", ".join(f"{n}={fmt(dist[n])}" for n in g.nodes)
    return snaps, f"Shortest distances from {start}: {result}", legend


# ---------------------------------------------------------------------------
# Prim (minimum spanning tree, grows from one node)
# ---------------------------------------------------------------------------
def prim(g, start):
    in_tree, tree, total, snaps = {start}, set(), 0, []

    def snap(text, cur=None, chosen=None, candidates=()):
        nc = {n: ORANGE if n == cur else GREEN if n in in_tree else GRAY for n in g.nodes}
        ec = {e: BLUE for e in candidates}
        ec.update({e: TREE for e in tree})
        if chosen:
            ec[chosen] = RED
        snaps.append(dict(node_color=nc, edge_color=ec,
                          lines=[f"Tree weight so far: {total}"], text=text))

    snap(f"Start the tree at {start}")
    while len(in_tree) < len(g.nodes):
        crossing = [(w, u, v) for u in in_tree for v, w in g.adj[u] if v not in in_tree]
        if not crossing:
            snap("Graph is not connected - cannot reach the rest")
            break
        cand = {g.key(u, v) for _, u, v in crossing}
        w, u, v = min(crossing)
        snap(f"Blue = edges leaving the tree. Cheapest: {u}-{v} ({w})", chosen=g.key(u, v),
             candidates=cand)
        in_tree.add(v)
        tree.add(g.key(u, v))
        total += w
        snap(f"Add {v} to the tree", cur=v)
    snap(f"Done! Minimum spanning tree weight = {total}")
    legend = [(GRAY, "not in tree"), (GREEN, "in tree"), (BLUE, "candidate edge"),
              (RED, "cheapest"), (TREE, "MST edge")]
    edges = ", ".join(f"{a}-{b}" for a, b in sorted(tree))
    return snaps, f"MST (Prim) weight {total}: {edges}", legend


# ---------------------------------------------------------------------------
# Kruskal (minimum spanning tree, sorted edges + union-find)
# ---------------------------------------------------------------------------
def kruskal(g, start=None):
    parent = {n: n for n in g.nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    palette = [GRAY, BLUE, PURPLE, ORANGE, "#5DCAA5", "#ED93B1", "#F0997B", "#FAC775"]
    tree, rejected, total, snaps = set(), set(), 0, []

    def snap(text, edge=None):
        roots = sorted({find(n) for n in g.nodes})
        comp = {}
        for n in g.nodes:
            r = find(n)
            size = sum(1 for m in g.nodes if find(m) == r)
            comp[n] = GRAY if size == 1 else palette[1 + roots.index(r) % (len(palette) - 1)]
        ec = {e: TREE for e in tree}
        if edge:
            ec[edge] = RED
        snaps.append(dict(node_color=comp, edge_color=ec, dashed=set(rejected),
                          lines=[f"Tree weight so far: {total}   (same color = same group)"],
                          text=text))

    order = sorted(g.edges, key=lambda e: e[2])
    snap("Sort edges by weight: " + ", ".join(f"{u}-{v}({w})" for u, v, w in order))
    for u, v, w in order:
        k = g.key(u, v)
        if find(u) != find(v):
            parent[find(u)] = find(v)
            tree.add(k)
            total += w
            snap(f"{u}-{v} ({w}): different groups -> ADD (merge groups)", k)
        else:
            rejected.add(k)
            snap(f"{u}-{v} ({w}): same group -> would make a CYCLE, skip", k)
        if len(tree) == len(g.nodes) - 1:
            break
    snap(f"Done! Minimum spanning tree weight = {total}")
    legend = [(GRAY, "alone"), (TREE, "MST edge"), (RED, "checking"), (FADED, "rejected")]
    edges = ", ".join(f"{a}-{b}" for a, b in sorted(tree))
    return snaps, f"MST (Kruskal) weight {total}: {edges}", legend


# ---------------------------------------------------------------------------
# Topological sort (Kahn)
# ---------------------------------------------------------------------------
def topological_sort(g, start=None):
    indeg = {n: 0 for n in g.nodes}
    for u, v, _ in g.edges:
        indeg[v] += 1
    queue = deque(n for n in g.nodes if indeg[n] == 0)
    order, removed, snaps = [], set(), []

    def snap(text, cur=None, edge=None):
        nc = {n: ORANGE if n == cur else GREEN if n in order else BLUE if n in queue else GRAY
              for n in g.nodes}
        ec = {edge: RED} if edge else {}
        snaps.append(dict(node_color=nc, edge_color=ec, dashed=removed - {edge},
                          node_label={n: f"{n}\nin={indeg[n]}" for n in g.nodes},
                          lines=[f"Queue: [{', '.join(queue)}]", "Order: " + " -> ".join(order)],
                          text=text))

    snap(f"Count in-degrees. Nodes with in=0 go into the queue")
    while queue:
        u = queue.popleft()
        snap(f"Take {u} from the queue -> add to the order", u)
        order.append(u)
        for v, _ in g.adj[u]:
            indeg[v] -= 1
            removed.add((u, v))
            if indeg[v] == 0:
                queue.append(v)
                snap(f"Remove {u}->{v}: in({v}) = 0 -> {v} joins the queue", u, (u, v))
            else:
                snap(f"Remove {u}->{v}: in({v}) = {indeg[v]} -> {v} still waits", u, (u, v))
    if len(order) < len(g.nodes):
        stuck = [n for n in g.nodes if n not in order]
        snap(f"Queue empty but {stuck} remain -> CYCLE, no topological order")
        return snaps, "The graph has a cycle - no topological order exists", []
    snap("Done! Every edge points forward in this order")
    legend = [(GRAY, "waiting"), (BLUE, "in queue"), (ORANGE, "current"), (GREEN, "in order")]
    return snaps, "Topological order: " + " -> ".join(order), legend
