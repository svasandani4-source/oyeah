"""
O(Yeah) - Step 5: the agents SHARE ONE BRAIN

Same crew as Step 3 (supervisor + tutor + coach + quiz maker), but now every agent
reads and writes the shared student model in brain.py:

  quiz maker  -> writes the answer key; grades your answers IN CODE; updates mastery;
                 saves every wrong answer as a misconception
  tutor       -> reads your profile + open misconceptions before every answer,
                 and addresses your mistakes directly
  coach       -> reads the brain to suggest problems for your weak concepts,
                 learning paths and the skill-tree picture
  supervisor  -> a CODE rule: if you are answering an open quiz, the quiz maker grades it
  reflection  -> THINK IT THROUGH: when the student makes the SAME mistake twice, the crew asks
                 WHY they chose that answer, explains the topic based on their reasoning, and
                 asks them to WRITE the correct answer in their own words (checked by the LLM).
  teacher     -> only when the student ASKS for the teacher: the graph PAUSES with interrupt()
                 until the teacher answers, then RESUMES and saves the teacher's note in the brain.

Run:
  python step5_brain_crew.py       (or: streamlit run app.py)
  Try:  "Quiz me on Dijkstra"  ->  "1-A, 2-B, 3-C"  ->  "Explain Dijkstra again"
        "What are my weak spots?"  /  "How do I get to MST?"  /  "Show my skill tree"
        Get the same thing wrong twice -> "Why did you choose B?" -> explain -> write the answer
        "I want to ask my teacher about recursion" -> pauses for the teacher
"""
import os
import re
from typing import Annotated, TypedDict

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
from langgraph.types import Command, interrupt

import brain
import quiz
import reflection
from coach import build_coach
from step1_single_agent import build_graph as build_tutor, text_of
from step2_supervisor import transcript
from step3_coach_crew import (COACH_WORDS, MAX_STEPS_PER_QUESTION, SUPERVISOR_PROMPT, WORKERS,
                              Route, clean_history, show)


class State(TypedDict):
    messages: Annotated[list, add_messages]
    next: str
    reason: str
    turn_steps: int


SUPERVISOR_PROMPT_5 = SUPERVISOR_PROMPT + """
5. 'Weak spots', 'skill tree', 'learning path', 'how do I get to X' -> coach.
6. 'Quiz me' / 'test me' -> quiz_maker."""

TUTOR_BRAIN_RULES = """How to use the profile:
- If an OPEN MISCONCEPTION is related to the question, start by addressing it directly in 1-2
  sentences (e.g. "Last time you thought Dijkstra works with negative weights - here is why it doesn't"),
  then answer. If it helps, offer to visualize a contrasting algorithm (e.g. bellman_ford).
- If prerequisites of the topic are missing, mention them briefly.
- Never show this profile itself to the student.
- NEVER write quiz questions or multiple-choice questions yourself: only the quiz maker can save
  and grade them. If the student wants a quiz, say the quiz maker will send one."""


QUIZ_WORDS = re.compile(r"\b(quiz|quize|test me|practice questions?)\b", re.I)
TEACHER_WORDS = re.compile(r"\b(teacher|professor|human|real person)\b", re.I)


def answered_this_turn(messages):
    """Agents that already answered since the student's last message."""
    done = set()
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            break
        if isinstance(m, AIMessage):
            done.add(m.response_metadata.get("agent"))
    return done


def focus_of(messages):
    """The concept the student is talking about: from the newest student message that names one."""
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            c = brain.find_concept(text_of(m))
            if c:
                return c
    return None


def brain_worker(agent_graph, name):
    """Like Step 3's worker (clean chat in, final answer out) + logs to the shared brain."""
    def run(state: State, config):
        result = agent_graph.invoke({"messages": clean_history(state["messages"])}, config)
        final = result["messages"][-1]
        focus = focus_of(state["messages"])
        question = next((text_of(m) for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), "")
        brain.log(name, focus, "explained" if name == "tutor" else "coached", question[:120])
        return {"messages": [AIMessage(content=text_of(final), response_metadata={"agent": name})]}
    return run


def build_crew(llm):
    try:
        router = llm.with_structured_output(Route)
    except Exception:
        router = None

    def tutor_context(state):
        return brain.profile_text(focus_of(state["messages"])) + "\n\n" + TUTOR_BRAIN_RULES

    def coach_context(state):
        return brain.profile_text(focus_of(state["messages"]))

    def supervisor(state: State):
        steps = state.get("turn_steps", 0)
        last = state["messages"][-1]
        if steps >= MAX_STEPS_PER_QUESTION:
            return {"next": "FINISH", "reason": "Step limit reached", "turn_steps": steps}
        # Code rule: the student asks for a human -> teacher handover
        if isinstance(last, HumanMessage) and TEACHER_WORDS.search(text_of(last)):
            return {"next": "teacher", "reason": "The student asked for the teacher", "turn_steps": steps + 1}
        # Code rule: we are in the middle of "think it through" -> the reflection agent continues
        if isinstance(last, HumanMessage) and reflection.active():
            return {"next": "reflect", "reason": "The student is thinking a repeated mistake through",
                    "turn_steps": steps + 1}
        # Code rule: after grading, the SAME mistake happened again -> think it through
        if isinstance(last, AIMessage) and last.response_metadata.get("agent") == "quiz_maker" \
                and brain.stuck_concepts():
            return {"next": "reflect", "reason": "Repeated mistake: " + brain.stuck_concepts()[0]["reason"],
                    "turn_steps": steps + 1}
        # Code rule: the reflection agent asked the student something -> wait for the answer
        if isinstance(last, AIMessage) and last.response_metadata.get("agent") == "reflection":
            why = "Waiting for the student's own words" if reflection.active() else "Worked through"
            return {"next": "FINISH", "reason": why, "turn_steps": steps + 1}
        # Code rule: answers to an open quiz always go to the quiz maker for grading
        if isinstance(last, HumanMessage) and quiz.looks_like_answers(text_of(last)):
            return {"next": "quiz_maker", "reason": "The student is answering the open quiz",
                    "turn_steps": steps + 1}
        # Code rule: a NEW quiz was just sent -> stop, the student has to answer it first
        if isinstance(last, AIMessage) and last.response_metadata.get("agent") == "quiz_maker" \
                and brain.pending_quiz() is not None:
            return {"next": "FINISH", "reason": "Quiz sent - waiting for the student's answers",
                    "turn_steps": steps + 1}
        # Code rule: the student asked for a quiz too ("explain DFS and quiz me") -> quiz maker follows
        if isinstance(last, AIMessage) and last.response_metadata.get("agent") in ("tutor", "coach"):
            asked = next((text_of(m) for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), "")
            if QUIZ_WORDS.search(asked) and not quiz.looks_like_answers(asked) \
                    and "quiz_maker" not in answered_this_turn(state["messages"]):
                return {"next": "quiz_maker", "reason": "The student also asked for a quiz",
                        "turn_steps": steps + 1}
        # Code rule (saves an LLM request): an agent answered, and the student asked for ONE thing
        if isinstance(last, AIMessage):
            asked = next((text_of(m) for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), "")
            if not re.search(r"\b(and|then|also|after|plus)\b|&", asked.lower()):
                return {"next": "FINISH", "reason": "Answered (single request - no LLM call needed)",
                        "turn_steps": steps + 1}
        nxt, reason = None, ""
        if router is not None:
            try:
                route = router.invoke([
                    SystemMessage(SUPERVISOR_PROMPT_5),
                    HumanMessage("Conversation so far:\n\n" + transcript(state["messages"])
                                 + "\n\nWho should act next?"),
                ])
                nxt, reason = route.next, route.reason
            except Exception as err:
                reason = f"(router failed: {type(err).__name__}) "
        if nxt is None:  # backup keyword rule
            if isinstance(last, HumanMessage):
                q = text_of(last).lower()
                if any(w in q for w in COACH_WORDS + ("weak", "skill tree", "path")):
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
        # Code rule: no agent answers twice for the same student message (prevents loops)
        done = answered_this_turn(state["messages"])
        if nxt in done:
            nxt, reason = "FINISH", f"{nxt} already answered this request"
        return {"next": nxt, "reason": reason, "turn_steps": steps + 1}

    def quiz_maker(state: State):
        last = state["messages"][-1]
        if isinstance(last, HumanMessage) and quiz.looks_like_answers(text_of(last)):
            text = quiz.grade(text_of(last))  # grading in code -> brain
        else:
            profile = brain.profile_text(focus_of(state["messages"]))
            text = quiz.make_quiz(llm, transcript(state["messages"]), profile)
        return {"messages": [AIMessage(content=text, response_metadata={"agent": "quiz_maker"})]}

    def teacher(state: State):
        """HUMAN IN THE LOOP. interrupt() stops the whole graph here and hands `case` to the app.
        When the app resumes with Command(resume={"note": "..."}), interrupt() returns that dict
        and this node runs on from here. (On resume LangGraph re-runs this node from the top,
        so everything BEFORE interrupt() must only read, never write.)"""
        cases = brain.needs_teacher()
        asked = next((text_of(m) for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), "")
        if TEACHER_WORDS.search(asked) or not cases:
            concept, reason = focus_of(state["messages"]), "The student asked for the teacher"
        else:
            concept, reason = cases[0]["concept"], cases[0]["reason"]
        case = brain.teacher_case(concept, reason)
        case["student_said"] = asked

        answer = interrupt(case)  # ---- the graph PAUSES here until the teacher answers ----

        note = (answer.get("note", "") if isinstance(answer, dict) else str(answer or "")).strip()
        brain.record_teacher_help(case["concept"], note)
        if note:
            text = f"**Message from your teacher about {case['concept']}:**\n\n{note}"
        else:
            text = (f"I told your teacher that {case['concept']} is tricky for you right now - "
                    "they will pick it up in class. Meanwhile, ask the tutor for another explanation!")
        return {"messages": [AIMessage(content=text, response_metadata={"agent": "teacher"})]}

    def reflect(state: State):
        """Think it through: ask why -> explain from their reasoning -> they write the answer."""
        last = state["messages"][-1]
        if isinstance(last, HumanMessage) and reflection.active():
            text = reflection.step(llm, text_of(last))
        else:
            stuck = brain.stuck_concepts()
            concept, why = ((stuck[0]["concept"], stuck[0]["reason"]) if stuck
                            else (focus_of(state["messages"]), "repeated mistake"))
            text = reflection.start(concept, why)
        return {"messages": [AIMessage(content=text, response_metadata={"agent": "reflection"})]}

    builder = StateGraph(State)
    builder.add_node("supervisor", supervisor)
    builder.add_node("teacher", teacher)
    builder.add_node("reflect", reflect)
    builder.add_node("tutor", brain_worker(build_tutor(llm, tutor_context), "tutor"))
    builder.add_node("coach", brain_worker(build_coach(llm, coach_context), "coach"))
    builder.add_node("quiz_maker", quiz_maker)

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges("supervisor", lambda s: s["next"],
                                  {**{w: w for w in WORKERS}, "teacher": "teacher", "reflect": "reflect", "FINISH": END})
    for w in WORKERS + ("teacher", "reflect"):
        builder.add_edge(w, "supervisor")
    return builder.compile(checkpointer=MemorySaver())  # a checkpointer is REQUIRED for interrupt()


def main():
    llm = init_chat_model(os.getenv("MODEL", "groq:openai/gpt-oss-120b"), temperature=0)
    crew = build_crew(llm)
    config = {"configurable": {"thread_id": "student-1"}}
    print("O(Yeah) - Step 5: the crew shares one brain. Type 'quit' to stop.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue
        inputs = {"messages": [HumanMessage(question)], "turn_steps": 0}
        while True:  # runs again after each teacher answer (resume)
            paused = None
            for namespace, update in crew.stream(inputs, config, stream_mode="updates", subgraphs=True):
                for node, data in update.items():
                    if node == "__interrupt__":
                        paused = data[0].value
                    elif not namespace and node in ("teacher", "reflect"):
                        print(f"\n[teacher]\n{text_of(data['messages'][-1])}")
                    else:
                        show(namespace, node, data)
            if paused is None:
                break
            print_case(paused)
            note = input("Teacher, your message for the student (Enter = skip): ").strip()
            inputs = Command(resume={"note": note})


def print_case(case):
    print("\n" + "=" * 60)
    print(f"TEACHER NEEDED - {case['concept']}")
    print(f"Why: {case['reason']}")
    if case.get("mastery") is not None:
        print(f"Mastery: {case['mastery']:.0%}")
    for m in case.get("mistakes", []):
        print(f"Mistake: {m}")
    for q in case.get("wrong_questions", []):
        print(f"Answered wrong: {q}")
    print(f"Student said: {case.get('student_said', '')}")
    print("=" * 60)

if __name__ == "__main__":
    main()
