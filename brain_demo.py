"""
brain_demo.py - see the shared brain work WITHOUT any LLM or API key.

It plays the story "the quiz maker finds a mistake -> the tutor and coach react"
on a separate demo database (demo_brain.db), so your real progress is untouched.

Run:  python brain_demo.py
"""
import os

os.environ["PROGRESS_DB"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_brain.db")
if os.path.exists(os.environ["PROGRESS_DB"]):
    os.remove(os.environ["PROGRESS_DB"])

import brain  # noqa: E402  (must come after setting PROGRESS_DB)
import progress_db as db  # noqa: E402


def say(who, text):
    print(f"\n[{who}] {text}")


say("coach", "Student solved some array + graph problems:")
for p in ["Two Sum", "Contains Duplicate", "Group Anagrams", "Top K Frequent Elements",
          "Product of Array Except Self", "First Missing Positive", "BFS of Graph", "Number of Islands"]:
    print("   ", db.mark(p))

say("quiz_maker", "Quiz on graph basics: 3 correct answers")
for _ in range(3):
    print("   ", brain.record_quiz("Graph Basics", True))

say("quiz_maker", "Quiz on Dijkstra: 'Can Dijkstra handle negative edges?' -> student says YES (wrong)")
print("   ", brain.record_quiz("Dijkstra", False, "Can Dijkstra handle negative edges?"))
print("   ", brain.add_misconception("Dijkstra", "thinks Dijkstra works with negative edge weights"))

say("tutor", "Before explaining, the tutor reads the shared brain:")
print(brain.profile_text("Dijkstra"))

say("coach", "Learning path to Dijkstra (prerequisites in topological order):")
print("    " + " -> ".join(brain.learning_path("Dijkstra")))

say("tutor", "Shows the Bellman-Ford animation, student understands -> misconception fixed")
print("   ", brain.resolve_misconception("Dijkstra", agent="tutor"))

path = brain.draw_skill_tree(highlight_path=brain.learning_path("Dijkstra"))
say("brain", f"Skill tree saved to {path}")
