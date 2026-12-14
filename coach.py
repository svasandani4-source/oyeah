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


COACH_TOOLS = [mark_problem, undo_problem, show_progress, suggest_next, progress_chart]

COACH_PROMPT = (
    "You are a friendly DSA practice coach. The student practices LeetCode and GFG problems, "
    "organised in 19 patterns with 10 problems each, from easy to hard.\n"
    "Rules:\n"
    "- ALWAYS use the tools. Never invent progress or problems from memory.\n"
    "- When the student says they solved/tried/want to redo problems, call mark_problem once per problem.\n"
    "- If a tool says a name matches several problems, ask the student which one.\n"
    "- After saving, briefly cheer them on and, if useful, call suggest_next.\n"
    "- Keep answers short. Always include the links of suggested problems."
)


class CoachState(TypedDict):
    messages: Annotated[list, add_messages]


def build_coach(llm):
    llm_with_tools = llm.bind_tools(COACH_TOOLS)

    def coach(state: CoachState):
        return {"messages": [llm_with_tools.invoke([SystemMessage(COACH_PROMPT)] + state["messages"])]}

    builder = StateGraph(CoachState)
    builder.add_node("coach", coach)
    builder.add_node("tools", ToolNode(COACH_TOOLS))
    builder.add_edge(START, "coach")
    builder.add_conditional_edges("coach", tools_condition)
    builder.add_edge("tools", "coach")
    return builder.compile()
