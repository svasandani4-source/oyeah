"""
coach.py - the COACH agent: tracks your LeetCode/GFG practice in long-term memory.

Same pattern as the Step 1 tutor (agent node + tools node + loop),
but its tools read and write the SQLite memory in progress_db.py.
"""
from typing import Annotated, TypedDict

from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

import progress_db as db


@tool
def mark_problem(problem: str, status: str = "solved", notes: str = "", topic: str = "") -> str:
    """Save that the student solved / attempted / wants to revisit a problem.
    problem: the problem name, e.g. "Two Sum" or "number of islands" (typos OK).
    status: "solved", "attempted" (tried, not finished) or "revisit" (solved but want to redo).
    notes: optional short note, e.g. "used a hash map" or "struggled with edge cases".
    topic: only needed if the problem is NOT in the bank (then it is added as a custom problem)."""
    return db.mark(problem, status, notes, topic)


@tool
def undo_problem(problem: str) -> str:
    """Remove the saved status of a problem (if the student marked it by mistake)."""
    return db.unmark(problem)


@tool
def show_progress(topic: str = "") -> str:
    """Show progress. No topic: overview of all topics (solved/total, by Easy/Medium/Hard).
    With a topic (e.g. "sliding window"): every problem in it with its status and link."""
    return db.summary_text(topic)


@tool
def suggest_next(topic: str = "", count: int = 3) -> str:
    """Recommend the next problems to solve, in easy -> hard order (revisits first).
    topic: optional, e.g. "graphs" or "dp". Empty = continue where the student is."""
    return db.next_problems(topic, count)


@tool
def progress_chart() -> str:
    """Draw a bar chart of progress per topic and save it as a PNG."""
    return f"Saved chart: {db.chart()}"


@tool
def weak_spots(count: int = 3) -> str:
    """Find the student's weakest concepts in the shared brain (open mistakes first, then low
    mastery) and suggest practice problems for the weakest one. Use for "what are my weak spots",
    "what should I practice to improve", or when the student keeps making mistakes."""
    import brain
    tree = brain.skill_tree()
    from skill_tree import CONCEPTS
    mis = brain.misconceptions()
    # open mistakes first, then concepts you are learning, then unlocked ones you haven't started
    started = [c for c, v in tree.items()
               if v["open_misconceptions"] or v["status"] == "learning" or (v["status"] == "ready" and v["unlocked"])]
    ranked = sorted(started, key=lambda c: (-tree[c]["open_misconceptions"],
                                            tree[c]["status"] != "learning", tree[c]["mastery"]))
    if not ranked:
        return "No weak spots found yet - solve some problems or take a quiz first."
    lines = ["Weakest concepts:"]
    for c in ranked[:max(1, int(count))]:
        notes = [m["text"] for m in mis if m["concept"] == c]
        lines.append(f"- {c}: mastery {tree[c]['mastery']:.0%}" + (f", open mistakes: {'; '.join(notes)}" if notes else ""))
    topic = CONCEPTS[ranked[0]][1]
    if topic:
        lines.append("")
        lines.append(db.next_problems(topic, 3))
    return "\n".join(lines)


@tool
def learning_path(goal: str) -> str:
    """The shortest learning path to a goal concept, e.g. "Dijkstra" or "DP 2D": every prerequisite
    the student has not mastered yet, in the right order (topological sort of the skill tree)."""
    import brain
    try:
        path = brain.learning_path(goal)
    except ValueError as err:
        return str(err)
    tree = brain.skill_tree()
    return "Learning path: " + " -> ".join(f"{c} ({tree[c]['mastery']:.0%})" for c in path)


@tool
def skill_tree_picture(goal: str = "") -> str:
    """Draw the student's skill tree (mastery per concept, locked/unlocked). Optional goal: highlight
    the learning path to that concept."""
    import brain
    path = None
    if goal.strip():
        try:
            path = brain.learning_path(goal)
        except ValueError as err:
            return str(err)
    return f"Saved chart: {brain.draw_skill_tree(highlight_path=path)}"


COACH_TOOLS = [mark_problem, undo_problem, show_progress, suggest_next, progress_chart,
               weak_spots, learning_path, skill_tree_picture]

COACH_PROMPT = (
    "You are a friendly DSA practice coach. The student practices LeetCode and GFG problems, "
    "organised in 19 patterns with 10 problems each, from easy to hard.\n"
    "Rules:\n"
    "- ALWAYS use the tools. Never invent progress or problems from memory.\n"
    "- When the student says they solved/tried/want to redo problems, call mark_problem once per problem.\n"
    "- If a tool says a name matches several problems, ask the student which one.\n"
    "- After saving, briefly cheer them on and, if useful, call suggest_next.\n"
    "- Keep answers short. Always include the links of suggested problems.\n"
    "- The STUDENT PROFILE below (if given) comes from the shared brain that all agents use. "
    "Prefer problems that train weak concepts and open mistakes. For 'weak spots' use weak_spots, "
    "for 'how do I get to X' use learning_path, for 'show my skill tree' use skill_tree_picture."
)


class CoachState(TypedDict):
    messages: Annotated[list, add_messages]


def build_coach(llm, context=None):
    """context: optional function state -> extra text for the coach's prompt (the shared brain)."""
    llm_with_tools = llm.bind_tools(COACH_TOOLS)

    def coach(state: CoachState):
        prompt = COACH_PROMPT + ("\n\n" + context(state) if context else "")
        return {"messages": [llm_with_tools.invoke([SystemMessage(prompt)] + state["messages"])]}

    builder = StateGraph(CoachState)
    builder.add_node("coach", coach)
    builder.add_node("tools", ToolNode(COACH_TOOLS))
    builder.add_edge(START, "coach")
    builder.add_conditional_edges("coach", tools_condition)
    builder.add_edge("tools", "coach")
    return builder.compile()
