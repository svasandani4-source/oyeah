"""
Graph Tutor Crew - Step 2: a SUPERVISOR that delegates to 2 WORKER agents

                 +-------------+
   student ----> | supervisor  | --FINISH--> answer
                 +-------------+
                   |         ^  \
                   v         |   v
              +---------+   +------------+
              |  tutor  |   | quiz_maker |
              | (Step 1 |   +------------+
              |  graph!)|
              +---------+

New ideas in this step:
  1. Supervisor = an LLM that only DECIDES who works next (structured output)
  2. Conditional edges = the supervisor's decision picks the next node
  3. Subgraph = the whole Step 1 graph is used as ONE node ("tutor")
  4. Memory for the chat = a checkpointer + thread_id, so "quiz me on that" works

Run:
  python step2_supervisor.py
  Try:  "Explain BFS"  then  "Now quiz me on it"
        "Visualize merge sort and then give me a quiz"
"""
import os
from typing import Annotated, Literal, TypedDict

try:  # optional: read GROQ_API_KEY from a .env file
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from step1_single_agent import build_graph as build_tutor  # reuse Step 1!
from step1_single_agent import text_of

MAX_STEPS_PER_QUESTION = 4  # safety: stop endless back-and-forth


def transcript(messages, last_n=8):
    """Turn the chat into plain text for the supervisor and quiz maker
    (hides tool calls and tool results - they only need the conversation)."""
    lines = []
    for m in messages:
        if isinstance(m, HumanMessage):
            lines.append(f"STUDENT: {text_of(m)}")
        elif isinstance(m, AIMessage) and not m.tool_calls and text_of(m).strip():
            who = m.response_metadata.get("agent", "tutor")
            lines.append(f"{who.upper()}: {text_of(m)[:1500]}")
    return "\n\n".join(lines[-last_n:])


# ---------------------------------------------------------------------------
# 1) STATE: messages + the supervisor's decision
# ---------------------------------------------------------------------------
class State(TypedDict):
    messages: Annotated[list, add_messages]
    next: str          # who works next: "tutor" | "quiz_maker" | "FINISH"
    reason: str        # why (nice for debugging / the UI later)
    turn_steps: int    # how many decisions for the current question


# ---------------------------------------------------------------------------
# 2) STRUCTURED OUTPUT: force the supervisor to answer in this exact shape
# ---------------------------------------------------------------------------
class Route(BaseModel):
    next: Literal["tutor", "quiz_maker", "FINISH"] = Field(
        description="Who should act next, or FINISH if the student's last request is fully answered")
    reason: str = Field(description="One short sentence explaining the choice")


SUPERVISOR_PROMPT = """You are the supervisor of a teaching team for a graph algorithms / DSA course.
Your team:
- tutor: explains concepts simply, runs Dijkstra, and draws/visualizes algorithms as animations.
- quiz_maker: writes practice questions to check if the student understood.

Decide who acts next.
Rules:
1. If the STUDENT's latest message is not answered yet, pick the worker that fits it.
2. If the student asked for two things (e.g. "explain X and quiz me"), send the workers one after the other.
3. As soon as everything the student asked in their latest message is done, answer FINISH.
4. Never send the same worker twice in a row for the same request."""

QUIZ_PROMPT = """You are the quiz maker for a graph algorithms / DSA course.
Write 3 short multiple-choice questions (A-D) about the topic the student is learning,
from easy to harder. Base them on the conversation. Use simple language.
At the very end, under the heading 'Answers', give each answer with a one-line reason."""


def build_crew(llm):
    try:
        router = llm.with_structured_output(Route)
    except Exception:  # some models/providers can't do structured output
        router = None

    # ---- node: supervisor -------------------------------------------------
    def supervisor(state: State):
        steps = state.get("turn_steps", 0)
        last = state["messages"][-1]
        if steps >= MAX_STEPS_PER_QUESTION:
            return {"next": "FINISH", "reason": "Step limit reached", "turn_steps": steps}

        nxt, reason = None, ""
        if router is not None:
            try:
                route = router.invoke([
                    SystemMessage(SUPERVISOR_PROMPT),
                    HumanMessage("Conversation so far:\n\n" + transcript(state["messages"])
                                 + "\n\nWho should act next?"),
                ])
                nxt, reason = route.next, route.reason
            except Exception as err:  # bad JSON etc. -> simple backup rule
                reason = f"(router failed: {type(err).__name__}) "
        if nxt is None:  # backup: keyword rule
            if isinstance(last, HumanMessage):
                q = text_of(last).lower()
                nxt = "quiz_maker" if any(w in q for w in ("quiz", "test me", "practice")) else "tutor"
            else:
                nxt = "FINISH"
            reason += "keyword rule"

        if isinstance(last, HumanMessage) and nxt == "FINISH":
            nxt, reason = "tutor", "The student is still waiting for an answer"
        return {"next": nxt, "reason": reason, "turn_steps": steps + 1}

    # ---- node: quiz maker -------------------------------------------------
    def quiz_maker(state: State):
        reply = llm.invoke([
            SystemMessage(QUIZ_PROMPT),
            HumanMessage("Conversation:\n\n" + transcript(state["messages"]) + "\n\nWrite the quiz now."),
        ])
        # response_metadata marks who wrote it (it is NOT sent to the LLM API)
        return {"messages": [AIMessage(content=text_of(reply), response_metadata={"agent": "quiz_maker"})]}

    # ---- the graph --------------------------------------------------------
    builder = StateGraph(State)
    builder.add_node("supervisor", supervisor)
    builder.add_node("tutor", build_tutor(llm))  # a whole graph used as one node (subgraph)
    builder.add_node("quiz_maker", quiz_maker)

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges("supervisor", lambda s: s["next"],
                                  {"tutor": "tutor", "quiz_maker": "quiz_maker", "FINISH": END})
    builder.add_edge("tutor", "supervisor")       # workers always report back
    builder.add_edge("quiz_maker", "supervisor")
    return builder.compile(checkpointer=MemorySaver())  # remembers the chat per thread_id


# ---------------------------------------------------------------------------
# Pretty printing of what each agent does
# ---------------------------------------------------------------------------
def show(namespace, node, data):
    if node == "supervisor":
        print(f"\n[supervisor] -> {data['next']}   ({data['reason']})")
    elif namespace and node == "tutor":  # inside the tutor subgraph
        msg = data["messages"][-1]
        if msg.tool_calls:
            for call in msg.tool_calls:
                print(f"   [tutor] calls tool {call['name']}({call['args']})")
        else:
            print(f"\n[tutor]\n{text_of(msg)}")
    elif namespace and node == "tools":
        first = text_of(data["messages"][-1]).splitlines()[:2]
        print("   [tool] " + " | ".join(first))
    elif node == "quiz_maker":
        print(f"\n[quiz_maker]\n{text_of(data['messages'][-1])}")
    # the parent-level "tutor" update repeats what we already printed -> skip


def main():
    llm = init_chat_model(os.getenv("MODEL", "groq:openai/gpt-oss-120b"), temperature=0)
    crew = build_crew(llm)
    config = {"configurable": {"thread_id": "student-1"}}  # one conversation = one thread

    print("Graph Tutor Crew (Step 2). Type 'quit' to stop.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue
        inputs = {"messages": [HumanMessage(question)], "turn_steps": 0}
        for namespace, update in crew.stream(inputs, config, stream_mode="updates", subgraphs=True):
            for node, data in update.items():
                show(namespace, node, data)


if __name__ == "__main__":
    main()
