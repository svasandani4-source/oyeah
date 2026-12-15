"""
Graph Tutor Crew - Step 1: one agent + one tool

  START -> tutor -> (does it want a tool?) -> tools -> tutor -> ... -> END

Run (free, with Groq):
  pip install langgraph langchain langchain-groq networkx matplotlib pillow
  (keep the viz/ folder next to this file)
  export GROQ_API_KEY=gsk_...         (free key: console.groq.com -> API Keys)
  python step1_single_agent.py

Other providers later: set MODEL, e.g. MODEL=anthropic:claude-sonnet-5-5
"""
import heapq
import os
from typing import Annotated, TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# ---------------------------------------------------------------------------
# 1) The sample graph from class (directed, weighted)
# ---------------------------------------------------------------------------
SAMPLE_GRAPH = {
    "A": {"B": 4, "C": 2},
    "B": {"C": 5, "D": 10},
    "C": {"E": 3},
    "D": {"F": 11},
    "E": {"D": 4},
    "F": {},
}


def dijkstra(graph, start):
    """Classic Dijkstra with a min-heap. Also records a trace for teaching."""
    dist = {node: float("inf") for node in graph}
    prev = {node: None for node in graph}
    dist[start] = 0
    heap = [(0, start)]
    visited = set()
    trace = []

    while heap:
        d, u = heapq.heappop(heap)
        if u in visited:
            continue  # old, longer entry in the heap -> skip it
        visited.add(u)
        trace.append(f"Pop {u} (distance {d})")
        for v, w in graph[u].items():
            new_d = d + w
            if new_d < dist[v]:
                trace.append(f"   relax {u}->{v}: {dist[v]} -> {new_d}")
                dist[v] = new_d
                prev[v] = u
                heapq.heappush(heap, (new_d, v))
    return dist, prev, trace


# ---------------------------------------------------------------------------
# 2) The TOOL: the docstring is what the LLM reads to decide when to use it
# ---------------------------------------------------------------------------
@tool
def run_dijkstra(start: str, end: str) -> str:
    """Run Dijkstra's algorithm on the class sample graph (nodes A-F).
    Returns the shortest path, its total weight and a step-by-step trace."""
    start, end = start.strip().upper(), end.strip().upper()
    if start not in SAMPLE_GRAPH or end not in SAMPLE_GRAPH:
        return f"Unknown node. Valid nodes: {', '.join(SAMPLE_GRAPH)}"

    dist, prev, trace = dijkstra(SAMPLE_GRAPH, start)
    edges = ", ".join(f"{u}->{v}({w})" for u, nbrs in SAMPLE_GRAPH.items() for v, w in nbrs.items())
    out = [f"Edges: {edges}", "Trace:", *trace]

    if dist[end] == float("inf"):
        out.append(f"No path from {start} to {end}.")
    else:
        path, node = [], end
        while node is not None:
            path.append(node)
            node = prev[node]
        out.append(f"Shortest path {start}->{end}: {' -> '.join(reversed(path))} (total {dist[end]})")
    return "\n".join(out)


@tool
def visualize_algorithm(algorithm: str, data: str = "", start: str = "", target: str = "") -> str:
    """Draw a DSA algorithm step by step: an animated GIF of every step + a final PNG.
    Use this whenever the student wants to SEE, draw, animate or visualize an algorithm.

    algorithm: one of bfs, dfs, dijkstra, bellman_ford, prim, kruskal, topological_sort,
        bubble_sort, selection_sort, insertion_sort, merge_sort, quick_sort, heap_sort,
        linear_search, binary_search
    data: optional, leave empty for the class sample.
        Graph algorithms: edges like "A-B:4, B-C:2" (undirected) or "A->B:4, B->C:-1" (directed).
        Sorting/searching: numbers like "5, 2, 9, 1".
    start: start node for graph algorithms (default: first node).
    target: the number to find, for linear_search / binary_search."""
    from viz import visualize

    try:
        info = visualize(algorithm, data, start, target)
    except ValueError as err:
        return f"Could not draw it: {err}"
    steps = "\n".join(f"{i}. {t}" for i, t in enumerate(info["steps"][:40]))
    notes = "\n".join(info["notes"])
    return (f"Saved animation: {info['gif']}\nSaved final picture: {info['png']}\n"
            f"Result: {info['result']}\n{notes}\nSteps shown in the animation:\n{steps}")


TOOLS = [run_dijkstra, visualize_algorithm]


def text_of(msg):
    """Plain text of a message (works with every LangChain version)."""
    content = msg.content
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)

# ---------------------------------------------------------------------------
# 3) STATE: the shared "notebook" every node reads and writes
#    add_messages = new messages are APPENDED, not overwritten
# ---------------------------------------------------------------------------
class State(TypedDict):
    messages: Annotated[list, add_messages]


SYSTEM_PROMPT = (
    "You are a friendly tutor for a graph algorithms / DSA course in Python. "
    "Explain very simply, like to a beginner, with short sentences and small examples. "
    "Keep answers SHORT (about 150-250 words) unless the student asks for more detail.\n"
    "- If the student wants to START or LEARN a topic (e.g. 'I want to start graphs'): give a "
    "2-3 sentence intro of what it is and why it is useful, then a numbered learning path "
    "(5-8 subtopics, easiest first), then offer to visualize the first algorithm. "
    "Do NOT call a tool for this.\n"
    "- If the student wants to see, draw, animate or visualize an algorithm, call "
    "visualize_algorithm. The animation is shown to the student automatically and has its "
    "own color legend: do NOT mention file paths and do NOT invent or list the colors. "
    "Instead explain the 3-5 most important steps from the tool's step list.\n"
    "- For shortest paths on the class sample graph, you may call run_dijkstra and walk "
    "through the trace."
)


# ---------------------------------------------------------------------------
# 4) NODE: a plain Python function  state in -> state update out
# ---------------------------------------------------------------------------
def make_tutor(llm, context=None):
    llm_with_tools = llm.bind_tools(TOOLS)  # tells the LLM which tools exist

    def tutor(state: State):
        prompt = SYSTEM_PROMPT
        if context:  # Step 5: extra knowledge about the student (the shared brain)
            prompt += "\n\n" + context(state)
        reply = llm_with_tools.invoke([SystemMessage(prompt)] + state["messages"])
        return {"messages": [reply]}

    return tutor


# ---------------------------------------------------------------------------
# 5) GRAPH: nodes + edges  (yes, a real graph, like in your course)
# ---------------------------------------------------------------------------
def build_graph(llm, context=None):
    """context: optional function state -> extra text for the tutor's prompt."""
    builder = StateGraph(State)
    builder.add_node("tutor", make_tutor(llm, context))
    builder.add_node("tools", ToolNode(TOOLS))  # runs whatever tool the LLM asked for

    builder.add_edge(START, "tutor")
    # tools_condition: if the last message has tool_calls -> "tools", else -> END
    builder.add_conditional_edges("tutor", tools_condition)
    builder.add_edge("tools", "tutor")  # after a tool, go back so tutor can explain
    return builder.compile()


def main():
    # temperature=0 -> more predictable answers (good for teaching + tool use)
    llm = init_chat_model(os.getenv("MODEL", "groq:openai/gpt-oss-120b"), temperature=0)
    graph = build_graph(llm)

    question = input("Ask the tutor (Enter for demo): ").strip() or \
        "What is the shortest path from A to F, and why?"

    # stream_mode="updates" -> we see each node's output as it happens
    for step in graph.stream({"messages": [HumanMessage(question)]}, stream_mode="updates"):
        for node, update in step.items():
            msg = update["messages"][-1]
            print(f"\n===== {node} =====")
            if getattr(msg, "tool_calls", None):
                for call in msg.tool_calls:
                    print(f"-> calls tool {call['name']}({call['args']})")
            else:
                print(text_of(msg))


if __name__ == "__main__":
    main()
