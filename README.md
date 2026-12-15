# 🔥 O(Yeah) - your DSA agent crew

**A multi-agent tutor for Data Structures & Algorithms, built with LangGraph.**
A supervisor agent sends every question to the right specialist: a **tutor** that explains and *animates* algorithms, a **coach** that tracks your LeetCode / GFG practice, and a **quiz maker** that checks if you really understood.

<p align="center">
  <img src="docs/dijkstra.gif" width="70%" alt="Dijkstra visualization">
</p>

---

## ✨ Features

- 🧭 **Supervisor routing**: one LLM decides which agent should answer, and can chain them ("explain DFS **and** quiz me")
- 🎞️ **15 animated algorithms**: every step drawn as a GIF, on sample data or **your own input**
- 🏋️ **Practice coach**: 190 problems in 19 DSA patterns (10 per pattern, easy → hard), with progress tracking
- 🧠 **Two kinds of memory**: the chat remembers the conversation; your solved problems are saved forever in SQLite
- 🌳 **Shared brain (blackboard architecture)**: one student model that every agent reads and writes - a **skill tree** of 25 concepts with mastery scores, a **misconception notebook** ("thinks Dijkstra works with negative weights") and a **learning log**. Concepts unlock with **topological sort** over their prerequisites - the app uses DSA to teach DSA
- 🧠 **Think it through**: when a student makes the **same mistake twice**, the crew asks *why* they chose that answer, explains the topic based on **their own reasoning**, and asks them to **write the correct answer in their own words** (checked by the LLM). Right → the mistake is marked fixed; wrong → a hint and one more try
- 👩‍🏫 **Teacher on request (human in the loop)**: "I want to ask my teacher" **pauses** the crew with LangGraph's `interrupt()` until the teacher answers; the teacher's note is saved in the shared brain and the tutor reuses it
- 🔁 **The agents learn about you together**: the quiz maker grades your answers (in code, not by the LLM) and saves each mistake; the tutor reads your mistakes and addresses them next time; the coach picks problems for your weak concepts
- 📝 **Quiz maker**: multiple-choice questions on whatever you just learned
- 🛡️ **Teaches edge cases**: detects cycles in topological sort, warns when Dijkstra meets negative weights
- 🖥️ **Streamlit web app**: chat, inline animations, a clickable problem tracker, and live progress

## 🏗️ Architecture

```mermaid
flowchart TD
    S([Student]) --> SUP{Supervisor}
    SUP -->|explain / visualize| T[Tutor]
    SUP -->|solved / progress / what next| C[Coach]
    SUP -->|quiz me| Q[Quiz maker]
    T --> SUP
    C --> SUP
    Q --> SUP
    SUP -->|done| A([Answer])
    T -.tools.-> V[("viz - 15 algorithm animations")]
    C -.tools.-> DB[("progress.db (SQLite)")]
```

- The **supervisor** uses *structured output* (`{next, reason}`) to pick the next agent. Its key rules (step limit, "never call the same agent twice in a row") are enforced **in code**, not only in the prompt.
- **Tutor** and **coach** are each their own LangGraph agent (LLM + tools loop), plugged into the main graph as nodes.
- Each worker gets a **clean copy** of the chat and returns only its final answer, so the agents don't confuse each other.

## 🎞️ Algorithms you can visualize

| Graphs | Sorting | Searching |
|---|---|---|
| BFS, DFS | Bubble, Selection, Insertion | Linear search |
| Dijkstra, Bellman-Ford | Merge sort | Binary search |
| Prim, Kruskal | Quick sort | |
| Topological sort (Kahn) | Heap sort | |

<p align="center">
  <img src="docs/quick_sort.gif" width="48%" alt="Quick sort">
  <img src="docs/topological_sort.gif" width="48%" alt="Topological sort">
</p>

## 🌳 The shared brain

<p align="center">
  <img src="docs/skill_tree.png" width="90%" alt="Skill tree with learning path to Dijkstra">
</p>

## 🏋️ Practice tracking

19 patterns × 10 problems: Arrays & Hashing, Two Pointers, Sliding Window, Prefix Sum, Binary Search, Stacks, Linked Lists, Trees, BST, Heaps, Backtracking, Graphs (BFS/DFS, Topological Sort & Union-Find, Shortest Paths & MST), DP 1D, DP 2D & Knapsack, Greedy & Intervals, Tries, Bit Manipulation.

Tell the coach *"I solved Two Sum and Number of Islands"* (typos are fine), or click the status in the tracker page.

<p align="center">
  <img src="docs/progress_chart.png" width="70%" alt="Progress chart">
</p>
<p align="center">
  <img src="docs/app_tracker.png" width="80%" alt="Problem tracker">
</p>

## 🚀 Quick start

```bash
git clone https://github.com/svasandani4-source/oyeah.git
cd oyeah
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Get a **free** API key at [console.groq.com](https://console.groq.com) and put it in a `.env` file:

```
GROQ_API_KEY=gsk_your_key_here
```

Run the web app:

```bash
streamlit run app.py
```

Or the terminal version: `python step5_brain_crew.py`

Want to see the shared brain without an API key? `python brain_demo.py`

> Other models work too: set `MODEL`, e.g. `MODEL=anthropic:claude-sonnet-5-5` (with `pip install langchain-anthropic` and your own API key).

## 💬 Try asking

```
I want to start graphs
Visualize Dijkstra from A to F
Show binary search for 23 in 4, 8, 15, 16, 23, 42
Visualize topological sort for A->B, B->C, C->A
Explain DFS simply and then quiz me
Quiz me on Dijkstra          (then answer: 1-A, 2-B, 3-C)
Explain Dijkstra again       (the tutor now knows your mistake)
What are my weak spots?
How do I get to MST?
(make the same quiz mistake twice -> "Why did you choose B?" -> explain -> write the answer)
I want to ask my teacher about recursion   (the crew pauses for the teacher)
I solved Two Sum, Valid Anagram and Number of Islands
What should I practice next?
Draw my progress chart
```

## 📁 Project structure

```
app.py                 Streamlit web app (chat + problem tracker)
step1_single_agent.py  Step 1: one agent + tools (the tutor)
step2_supervisor.py    Step 2: supervisor + tutor + quiz maker
step3_coach_crew.py    Step 3: + coach with long-term memory
step5_brain_crew.py    Step 5: all agents share one brain (the full crew)
quiz.py                Quiz maker: structured quizzes, grading in code
reflection.py          Think it through: why -> explain -> write the answer
coach.py               Coach agent and its 5 tools
brain.py               Shared brain: mastery, misconceptions, learning log, unlocks, paths
skill_tree.py          25 DSA concepts and their prerequisites (a DAG)
brain_demo.py          Watch the shared brain work, no API key needed
progress_db.py         SQLite memory: problems, progress, history, chart
problem_bank.py        190 problems in 19 patterns (edit freely)
viz/                   Step-by-step drawings for 15 algorithms
```

The project was built **step by step**, so each `stepN_*.py` file is a working checkpoint. That makes it easy to follow how a single agent grows into a multi-agent system.

## 🛠️ Tech stack

LangGraph · LangChain · Groq (gpt-oss-120b) · SQLite · Streamlit · NetworkX · Matplotlib

## 🗺️ Roadmap

- [ ] More visualizations: trees, tries, dynamic programming tables
- [ ] Streaks and spaced repetition for the "revisit" problems
