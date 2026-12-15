"""
reflection.py - "THINK IT THROUGH": what happens when a student makes the SAME mistake twice.

Instead of just showing the right answer again, the student does the thinking:

  1. WHY     - "You made this mistake twice. Why did you choose B?"      (student writes)
  2. EXPLAIN - the agent explains the topic based on the student's reasoning,
               then asks: "Now write the correct answer in your own words."  (student writes)
  3. CHECK   - the LLM checks the written answer (as JSON, checked in Python).
               Right -> mistake fixed in the shared brain, mastery goes up.
               Wrong -> a hint and one more try; after that the agent shows the answer.

The conversation state (which step we are in) is saved in the shared brain,
so it survives page reloads. Typing "skip" ends it.
"""
import json
import re

from langchain_core.messages import HumanMessage, SystemMessage

import brain

KEY = "reflection"
MAX_TRIES = 2

EXPLAIN_PROMPT = """You are a patient DSA tutor. The student made the SAME mistake twice.
You get: the question, the student's answer, the correct answer, the typical mistake behind it,
and the student's OWN explanation of why they chose their answer.
Write a short reply (max 120 words, simple language):
1. One sentence that takes their reasoning seriously (which part of it makes sense).
2. Explain simply where the reasoning goes wrong and the key idea, with a tiny example.
Do NOT ask any question at the end - the app will ask the next question itself."""

JUDGE_PROMPT = """Check a student's WRITTEN answer to a DSA question. Be fair about wording:
what matters is that the key idea is right, not the exact words.
Answer with ONLY one JSON object: {"correct": true or false, "feedback": "<1-2 short, kind sentences>"}
If it is wrong, the feedback is a HINT that does not give the full answer away."""


def active():
    return brain.kv_get(KEY) is not None


def _text(reply):
    c = reply.content
    return c if isinstance(c, str) else "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)


def start(concept, reason):
    """Begin step 1 for a concept the student is stuck on. Returns the message to show."""
    wrong = brain.kv_get("last_wrong") or []
    item = next((w for w in wrong if w.get("concept") == concept), wrong[0] if wrong else None)
    if item is None:  # no saved question (e.g. stuck through many quizzes) -> ask about the concept
        mis = brain.misconceptions(concept)
        item = {"concept": concept, "question": f"Explain the key idea of {concept} in your own words.",
                "given": "-", "given_text": "-", "correct": "-", "correct_text": "-",
                "why": "", "mistake": mis[0]["text"] if mis else reason}
    brain.kv_set(KEY, {"stage": "why", "item": item, "tries": 0})
    brain.log("reflection", concept, "reflection_started", item["mistake"])
    if item["given"] != "-":
        return (f"**Let's think this one through together.** You made the same mistake about "
                f"**{concept}** twice: _{item['mistake']}_.\n\n"
                f"In the question **\"{item['question']}\"** you chose **{item['given']}) {item['given_text']}**.\n\n"
                "**Why did you choose that answer?** Write your reasoning in a sentence or two - "
                "there are no wrong reasons here, it helps me explain it better. (Type `skip` to stop.)")
    return (f"**Let's think this one through together.** You keep getting stuck on **{concept}** "
            f"(_{item['mistake']}_).\n\n**How do you understand {concept} right now?** "
            "Write it in your own words. (Type `skip` to stop.)")


def step(llm, student_text):
    """Continue the reflection with the student's message. Returns the message to show."""
    st = brain.kv_get(KEY)
    if st is None:
        return "There is nothing to think through right now."
    item, concept = st["item"], st["item"]["concept"]

    if student_text.strip().lower() in ("skip", "stop", "later"):
        brain.kv_del(KEY)
        brain.mark_handled(concept)
        return "Okay, we can come back to it later. Ask the tutor anytime to explain it again."

    if st["stage"] == "why":  # step 2: explain based on the student's reasoning
        facts = (f"Question: {item['question']}\nStudent's answer: {item['given']}) {item['given_text']}\n"
                 f"Correct answer: {item['correct']}) {item['correct_text']}\nWhy: {item['why']}\n"
                 f"Typical mistake: {item['mistake']}\nStudent's own reasoning: {student_text}")
        explanation = _text(llm.invoke([SystemMessage(EXPLAIN_PROMPT), HumanMessage(facts)]))
        brain.log("reflection", concept, "reflection_reasoning", student_text[:200])
        brain.kv_set(KEY, {"stage": "write", "item": item, "tries": 0})
        return (f"{explanation}\n\n---\n\n**Now you:** answer this in your own words - "
                f"a full sentence, not just a letter:\n\n> {item['question']}")

    # step 3: check the written answer
    facts = (f"Question: {item['question']}\nCorrect answer: {item['correct_text']}\nKey idea: {item['why']}\n"
             f"Student's written answer: {student_text}")
    verdict = _judge(llm, facts)
    tries = st["tries"] + 1
    brain.log("reflection", concept, "written_answer", student_text[:200])
    if verdict.get("correct"):
        brain.kv_del(KEY)
        brain.mark_handled(concept)
        brain.record_quiz(concept, True, "written answer: " + item["question"], agent="reflection")
        brain.resolve_misconception(concept, agent="reflection")
        m = brain.skill_tree()[concept]["mastery"]
        return (f"**That's right!** {verdict.get('feedback', '')}\n\n"
                f"I marked the mistake as fixed in your notebook. **{concept}** mastery is now {m:.0%}.")
    if tries < MAX_TRIES:
        brain.kv_set(KEY, {"stage": "write", "item": item, "tries": tries})
        return f"**Not quite yet.** {verdict.get('feedback', '')}\n\nTry once more in your own words."
    brain.kv_del(KEY)
    brain.mark_handled(concept)
    answer = item["correct_text"] if item["correct_text"] != "-" else item["why"]
    return (f"**Good effort.** {verdict.get('feedback', '')}\n\nThe answer is: **{answer}**. {item['why']}\n\n"
            "Read it once, then try a new quiz on it later - that is how it sticks.")


def _judge(llm, facts):
    """LLM verdict as JSON, checked in Python. If it can't be read, ask once more."""
    messages = [SystemMessage(JUDGE_PROMPT), HumanMessage(facts)]
    for _ in range(2):
        text = _text(llm.invoke(messages))
        cleaned = re.sub(r"```(?:json)?", "", text)
        start_i, end_i = cleaned.find("{"), cleaned.rfind("}")
        try:
            data = json.loads(cleaned[start_i:end_i + 1])
            return {"correct": bool(data.get("correct")), "feedback": str(data.get("feedback", ""))}
        except (ValueError, TypeError):
            messages.append(HumanMessage("Answer with ONLY the JSON object."))
    return {"correct": False, "feedback": "I could not check this answer automatically."}
