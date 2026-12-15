"""
skill_tree.py - the DSA concepts and what you must know BEFORE each one.

This is a DAG (directed acyclic graph): an edge  A -> B  means "learn A before B".
brain.py runs a topological sort on it to decide which concepts are unlocked.

CONCEPTS[name] = (prerequisites, problem-bank topic used for practice or None)
Edit freely - just keep it acyclic (brain.py checks this for you).
"""

CONCEPTS = {
    # --- foundations -------------------------------------------------------
    "Arrays & Hashing":   ([], "Arrays & Hashing"),
    "Recursion":          ([], None),
    "Bit Manipulation":   ([], "Bit Manipulation"),
    # --- array patterns ----------------------------------------------------
    "Two Pointers":       (["Arrays & Hashing"], "Two Pointers"),
    "Sliding Window":     (["Two Pointers"], "Sliding Window"),
    "Prefix Sum":         (["Arrays & Hashing"], "Prefix Sum"),
    "Binary Search":      (["Arrays & Hashing"], "Binary Search"),
    "Stack":              (["Arrays & Hashing"], "Stack & Monotonic Stack"),
    "Greedy & Intervals": (["Arrays & Hashing"], "Greedy & Intervals"),
    "Linked List":        (["Arrays & Hashing"], "Linked List"),
    # --- trees -------------------------------------------------------------
    "Trees":              (["Linked List", "Recursion"], "Trees (DFS/BFS)"),
    "BST":                (["Trees", "Binary Search"], "Binary Search Tree"),
    "Heap":               (["Trees"], "Heap / Priority Queue"),
    "Tries":              (["Trees", "Arrays & Hashing"], "Tries"),
    "Backtracking":       (["Recursion"], "Backtracking"),
    # --- graphs ------------------------------------------------------------
    "Graph Basics":       (["Arrays & Hashing"], None),
    "BFS":                (["Graph Basics"], "Graphs: BFS & DFS"),
    "DFS":                (["Graph Basics", "Recursion"], "Graphs: BFS & DFS"),
    "Topological Sort":   (["BFS", "DFS"], "Graphs: Topological Sort & Union-Find"),
    "Union-Find":         (["Graph Basics"], "Graphs: Topological Sort & Union-Find"),
    "Dijkstra":           (["BFS", "Heap"], "Graphs: Shortest Paths & MST"),
    "Bellman-Ford":       (["Dijkstra"], "Graphs: Shortest Paths & MST"),
    "MST":                (["Union-Find", "Heap"], "Graphs: Shortest Paths & MST"),
    # --- dynamic programming -------------------------------------------------
    "DP 1D":              (["Recursion"], "Dynamic Programming 1D"),
    "DP 2D":              (["DP 1D"], "Dynamic Programming 2D & Knapsack"),
}

# Words that point to a concept (used to understand free text like "dijkstras algo")
ALIASES = {
    "array": "Arrays & Hashing", "hashing": "Arrays & Hashing", "hash map": "Arrays & Hashing",
    "two pointer": "Two Pointers", "window": "Sliding Window", "prefix": "Prefix Sum",
    "stack": "Stack", "monotonic": "Stack", "greedy": "Greedy & Intervals", "interval": "Greedy & Intervals",
    "linked": "Linked List", "tree": "Trees", "binary search tree": "BST", "heap": "Heap",
    "priority queue": "Heap", "trie": "Tries", "backtrack": "Backtracking", "recursion": "Recursion",
    "graph": "Graph Basics", "breadth": "BFS", "depth": "DFS", "topolog": "Topological Sort",
    "kahn": "Topological Sort", "union": "Union-Find", "disjoint": "Union-Find", "dijkstra": "Dijkstra",
    "bellman": "Bellman-Ford", "spanning": "MST", "prim": "MST", "kruskal": "MST",
    "dynamic programming": "DP 1D", "dp": "DP 1D", "knapsack": "DP 2D", "bit": "Bit Manipulation",
}
