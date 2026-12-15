"""
quiz.py - the QUIZ MAKER, connected to the shared brain.

1. make_quiz: the LLM writes 3 multiple-choice questions as STRUCTURED data
   (question, 4 options, correct letter, why, and what a wrong answer reveals).
   The answer key is saved in the brain; the student only sees the questions.
2. grade: when the student answers ("1-B, 2-A, 3-C" or just "B A C"), the grading is
   done in CODE (not by the LLM), so it is always right. Each answer updates the
   concept's mastery, and every wrong answer becomes a misconception in the notebook.
"""
import re
from typing import List, Literal  # noqa: F401

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

import brain
from skill_tree import CONCEPTS

LETTERS = "ABCD"


class QuizQuestion(BaseModel):
    concept: str = Field(description="Which skill-tree concept this question tests: one of " + ", ".join(CONCEPTS))
    question: str = Field(description="The question, short and clear")
    options: List[str] = Field(description="Exactly 4 answer options, WITHOUT letters in front")
    correct: Literal["A", "B", "C", "D"] = Field(description="Letter of the correct option")
    why: str = Field(description="One simple sentence: why the correct answer is right")
    mistake_if_wrong: str = Field(description="What a wrong answer shows the student believes, "
                                              "e.g. 'thinks Dijkstra works with negative edge weights'")


class Quiz(BaseModel):
    title: str = Field(description="Short quiz title, e.g. 'Quiz: Dijkstra'")
    questions: List[QuizQuestion] = Field(description="Exactly 3 questions, easy to harder")


QUIZ_PROMPT = """You are the quiz maker for a DSA course. Write a quiz of 3 multiple-choice questions
(4 options each) about the topic the student is learning, from easy to harder, in simple language.
Every wrong option should be a TYPICAL MISTAKE, so a wrong answer tells us what the student misunderstands.
If the student profile lists open misconceptions on this topic, one question MUST check that misconception."""


def _render(quiz):
    lines = [f"**{quiz['title']}**", ""]
    for i, q in enumerate(quiz["questions"], 1):
        lines.append(f"**{i}. {q['question']}**")
        lines += [f"- {LETTERS[j]}) {opt}" for j, opt in enumerate(q["options"][:4])]
        lines.append("")
    lines.append("Reply with your answers, for example: `1-B, 2-A, 3-C`")
    return "\n".join(lines)


JSON_FORMAT = """Answer with ONLY one JSON object, no other text, exactly in this shape:
{"title": "Quiz: <topic>",
 "questions": [
  {"concept": "<one of: """ + ", ".join(CONCEPTS) + """>",
   "question": "<short question>",
   "options": ["<option>", "<option>", "<option>", "<option>"],
   "correct": "<A, B, C or D>",
   "why": "<one simple sentence why the correct answer is right>",
   "mistake_if_wrong": "<what a wrong answer shows, e.g. thinks Dijkstra works with negative edge weights>"}
 ]}
Exactly 3 questions. Write the options WITHOUT letters in front. Do NOT reveal the answers anywhere else."""


def _text(reply):
    c = reply.content
    return c if isinstance(c, str) else "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)


def _parse_quiz(text):
    """Find the JSON in the LLM's reply and check it. Raises ValueError with a clear reason."""
    import json
    cleaned = re.sub(r"```(?:json)?", "", text)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object found")
    data = json.loads(cleaned[start:end + 1])
    questions = []
    for q in data.get("questions", []):
        opts = [re.sub(r"^\s*[A-Da-d][).:]\s*", "", str(o)).strip() for o in q.get("options", [])]
        letter = str(q.get("correct", "")).strip()[:1].upper()
        if len(opts) < 4 or letter not in LETTERS or not q.get("question"):
            continue  # skip a broken question instead of failing the whole quiz
        questions.append(QuizQuestion(
            concept=str(q.get("concept", "")), question=str(q["question"]), options=opts[:4],
            correct=letter, why=str(q.get("why", "")),
            mistake_if_wrong=str(q.get("mistake_if_wrong", "") or "answered a question on this topic wrong")))
    if not questions:
        raise ValueError("the JSON had no usable questions")
    return Quiz(title=str(data.get("title", "Quiz")), questions=questions[:5])


def make_quiz(llm, conversation, profile):
    """The LLM writes the quiz as JSON text; Python checks it (works with every model).
    The answer key goes into the brain, the student sees only the questions."""
    request = f"{profile}\n\nConversation:\n\n{conversation}\n\nWrite the quiz now."
    messages = [SystemMessage(QUIZ_PROMPT + "\n\n" + JSON_FORMAT), HumanMessage(request)]
    problem = None
    for _ in range(2):  # one retry if the JSON was broken
        text = _text(llm.invoke(messages))
        try:
            quiz = _parse_quiz(text)
            break
        except (ValueError, TypeError) as err:  # json errors are ValueErrors too
            problem = err
            messages += [AIMessage(text), HumanMessage(f"That was not valid ({err}). Answer again with ONLY the JSON object.")]
    else:
        return ("Sorry, I could not create a quiz this time (" + str(problem)[:80] + "). Please ask again.")
    data = quiz.model_dump() if hasattr(quiz, "model_dump") else quiz.dict()
    brain.save_quiz(data)
    for q in data["questions"]:
        brain.log("quiz_maker", q["concept"], "quiz_asked", q["question"])
    return _render(data)


def parse_answers(text, n):
    """'1-B, 2:a, 3 c' or 'B A C' or 'bac' -> {0: 'B', 1: 'A', 2: 'C'}"""
    found = {int(num) - 1: letter.upper()
             for num, letter in re.findall(r"(\d+)\s*[-:.)=]?\s*([a-dA-D])\b", text)
             if 1 <= int(num) <= n}
    for num, opt in re.findall(r"(\d+)\s*[-:.)=]\s*([1-4])\b", text):  # "2-1" = option 1 = A
        if 1 <= int(num) <= n and int(num) - 1 not in found:
            found[int(num) - 1] = LETTERS[int(opt) - 1]
    if found:
        return found
    compact = re.sub(r"[\s,;/|-]", "", text)
    if re.fullmatch(r"[a-dA-D]+", compact or "x") and len(compact) == n:
        return {i: ch.upper() for i, ch in enumerate(compact)}
    return {}


def looks_like_answers(text):
    """True if the message is (only) quiz answers, e.g. '1-B, 2-A, 3-C' or 'b a c'."""
    quiz = brain.pending_quiz()
    n = len(quiz["questions"]) if quiz else 3
    return len(text) <= 60 and bool(parse_answers(text, n))


def grade(text):
    """Grade the open quiz in code and write the results into the shared brain."""
    quiz = brain.pending_quiz()
    if not quiz:
        return ("I can only grade quizzes that **I** (the quiz maker) sent, and there is no open one right now - "
                "it was already graded, or the questions came from another agent.\n\n"
                "Ask me for one, e.g. **quiz me on DFS**, and then answer like `1-A, 2-C, 3-B`.")
    qs = quiz["questions"]
    answers = parse_answers(text, len(qs))
    right, lines, wrong_concepts, right_concepts = 0, [], set(), set()
    wrong_details = []  # kept for the "think it through" step
    for i, q in enumerate(qs):
        given = answers.get(i)
        concept = brain.find_concept(q["concept"])
        correct_text = q["options"][LETTERS.index(q["correct"])]
        if given is None:
            lines.append(f"{i + 1}. (no answer) - correct: **{q['correct']}) {correct_text}**. {q['why']}")
            continue
        ok = given == q["correct"]
        if concept:
            brain.record_quiz(concept, ok, q["question"])
        if ok:
            right += 1
            if concept:
                right_concepts.add(concept)
            lines.append(f"{i + 1}. **Correct** ({given}). {q['why']}")
        else:
            wrong_details.append({"concept": concept, "question": q["question"], "options": q["options"],
                                  "given": given, "given_text": q["options"][LETTERS.index(given)],
                                  "correct": q["correct"], "correct_text": correct_text,
                                  "why": q["why"], "mistake": q["mistake_if_wrong"]})
            if concept:
                wrong_concepts.add(concept)
                brain.add_misconception(concept, q["mistake_if_wrong"])
            lines.append(f"{i + 1}. **Not quite** - you said {given}, correct is **{q['correct']}) {correct_text}**. "
                         f"{q['why']}  \n   _Saved to your notebook: {q['mistake_if_wrong']}_")
    # A concept answered fully right this time -> its old misconceptions count as fixed
    fixed = []
    for c in right_concepts - wrong_concepts:
        if brain.misconceptions(c):
            brain.resolve_misconception(c, agent="quiz_maker")
            fixed.append(c)
    brain.clear_quiz()
    brain.kv_set("last_wrong", wrong_details)
    tree = brain.skill_tree()
    touched = sorted(right_concepts | wrong_concepts)
    tail = []
    if touched:
        tail.append("**Mastery now:** " + ", ".join(f"{c} {tree[c]['mastery']:.0%}" for c in touched))
    if fixed:
        tail.append("**Fixed mistakes in your notebook:** " + ", ".join(fixed))
    if wrong_concepts:
        tail.append("The tutor and coach will now focus on these mistakes. Ask the tutor to explain "
                    + ", ".join(sorted(wrong_concepts)) + " again, or the coach for practice problems.")
    return "\n".join([f"**Score: {right}/{len(qs)}**", ""] + lines) + "\n\n" + "\n\n".join(tail)
