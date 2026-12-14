"""
O(Yeah) - Step 3: a COACH agent with LONG-TERM MEMORY

                      +------------+
     student -------> | supervisor | --FINISH--> answer
                      +------------+
                     /      |       \
                    v       v        v
               +-------+ +-------+ +------------+
               | tutor | | coach | | quiz_maker |
               +-------+ +-------+ +------------+
                            |
                     progress.db (SQLite)  <- survives restarts!

New ideas in this step:
  1. Two kinds of memory:
       short-term = the chat (MemorySaver, gone when you quit)
       long-term  = progress.db (your solved problems, kept forever)
  2. Worker isolation: every worker gets a CLEAN copy of the chat and returns only
     its final answer, so agents don't get confused by each other's tool calls.

Run:
  python step3_coach_crew.py
  Try: "I solved Two Sum and Valid Anagram"
       "I tried 3sum but couldn't finish"
       "What should I do next in graphs?"
       "Show my progress"  /  "Draw my progress chart"
       "Explain sliding window and give me a quiz"
"""
import os
from typing import Annotated, Literal, TypedDict

try:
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

from coach import build_coach
from step1_single_agent import build_graph as build_tutor, text_of
from step2_supervisor import QUIZ_PROMPT, transcript

MAX_STEPS_PER_QUESTION = 4
WORKERS = ("tutor", "coach", "quiz_maker")


class State(TypedDict):
    messages: Annotated[list, add_messages]
    next: str
    reason: str
    turn_steps: int


class Route(BaseModel):
    next: Literal["tutor", "coach", "quiz_maker", "FINISH"] = Field(
        description="Who should act next, or FINISH if the student's last request is fully answered")
    reason: str = Field(description="One short sentence explaining the choice")


SUPERVISOR_PROMPT = """You are the supervisor of a teaching team for a DSA / graph algorithms course.
Your team:
- tutor: explains concepts and algorithms simply, runs Dijkstra, draws/visualizes algorithms.
- coach: tracks which LeetCode/GFG problems the student solved/attempted, shows progress
  per topic, recommends the next problems (easy -> hard), draws a progress chart.
- quiz_maker: writes practice questions to check understanding.

Decide who acts next.
Rules:
1. If the STUDENT's latest message is not answered yet, pick the worker that fits it.
   Anything about solved problems, LeetCode, GFG, progress, "what next to practice" -> coach.
2. If the student asked for several things, send the workers one after the other.
   If the student wants to START or LEARN a topic: first tutor (intro + learning path),
   then coach (first practice problems for that topic).
3. As soon as everything in the student's latest message is done, answer FINISH.
4. Never send the same worker twice in a row for the same request."""

COACH_WORDS = ("solved", "leetcode", "gfg", "progress", "next problem", "practice", "attempted", "revisit")


def clean_history(messages):
    """Only what the student said + each agent's final answers (no tool calls / tool results)."""
    return [m for m in messages
            if isinstance(m, HumanMessage)
            or (isinstance(m, AIMessage) and not m.tool_calls and text_of(m).strip())]


def as_worker(agent_graph, name):
    """Wrap an agent graph: give it a clean chat, return only its final answer."""
    def run(state: State, config):
        result = agent_graph.invoke({"messages": clean_history(state["messages"])}, config)
        final = result["messages"][-1]
        return {"messages": [AIMessage(content=text_of(final), response_metadata={"agent": name})]}
    return run


def build_crew(llm):
    try:
        router = llm.with_structured_output(Route)
    except Exception:
        router = None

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
            except Exception as err:
                reason = f"(router failed: {type(err).__name__}) "
        if nxt is None:  # backup keyword rule
            if isinstance(last, HumanMessage):
                q = text_of(last).lower()
                if any(w in q for w in COACH_WORDS):
                    nxt = "coach"
                elif any(w in q for w in ("quiz", "test me")):
                    nxt = "quiz_maker"
                else:
                    nxt = "tutor"
            else:
                nxt = "FINISH"
            reason += "keyword rule"
        if isinstance(last, HumanMessage) and nxt == "FINISH":
            nxt, reason = "tutor", "The student is still waiting for an answer"
        # Rule 4 enforced in CODE (LLMs sometimes ignore prompt rules):
        # the worker who just answered is never called again right away.
        last_agent = last.response_metadata.get("agent") if isinstance(last, AIMessage) else None
        if nxt == last_agent:
            nxt, reason = "FINISH", f"{last_agent} already answered this request"
        return {"next": nxt, "reason": reason, "turn_steps": steps + 1}

    def quiz_maker(state: State):
        reply = llm.invoke([
            SystemMessage(QUIZ_PROMPT),
            HumanMessage("Conversation:\n\n" + transcript(state["messages"]) + "\n\nWrite the quiz now."),
        ])
        return {"messages": [AIMessage(content=text_of(reply), response_metadata={"agent": "quiz_maker"})]}

    builder = StateGraph(State)
    builder.add_node("supervisor", supervisor)
    builder.add_node("tutor", as_worker(build_tutor(llm), "tutor"))
    builder.add_node("coach", as_worker(build_coach(llm), "coach"))
    builder.add_node("quiz_maker", quiz_maker)

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges("supervisor", lambda s: s["next"],
                                  {**{w: w for w in WORKERS}, "FINISH": END})
    for w in WORKERS:
        builder.add_edge(w, "supervisor")
    return builder.compile(checkpointer=MemorySaver())


def show(namespace, node, data):
    if not namespace:  # top level
        if node == "supervisor":
            print(f"\n[supervisor] -> {data['next']}   ({data['reason']})")
        elif node == "quiz_maker":
            print(f"\n[quiz_maker]\n{text_of(data['messages'][-1])}")
        return  # tutor/coach final answers are printed from inside (below)
    agent = namespace[0].split(":")[0]
    msg = data["messages"][-1]
    if node == "tools":
        lines = text_of(msg).splitlines()
        print("   [tool] " + "\n          ".join(lines[:4]) + (" ..." if len(lines) > 4 else ""))
    elif msg.tool_calls:
        for call in msg.tool_calls:
            print(f"   [{agent}] calls {call['name']}({call['args']})")
    else:
        print(f"\n[{agent}]\n{text_of(msg)}")


def main():
    llm = init_chat_model(os.getenv("MODEL", "groq:openai/gpt-oss-120b"), temperature=0)
    crew = build_crew(llm)
    config = {"configurable": {"thread_id": "student-1"}}
    print("🔥 O(Yeah) - your DSA crew (tutor + coach + quiz maker). Type 'quit' to stop.")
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
