"""
brain.py - the SHARED BRAIN (student model) that all agents read and write.

Blackboard architecture: instead of passing messages to each other, the agents
leave what they learn about the student on one shared "blackboard":

  1. Skill tree      - mastery 0-100% per concept; a concept UNLOCKS when all its
                       prerequisites reach 60% (decided with topological sort!)
  2. Misconceptions  - HOW the student is wrong, e.g. "thinks BFS uses a stack"
  3. Learning log    - who did what: explained, quizzed, solved...

Mastery of a concept = practice score + quiz score:
  practice = solved problems in its problem-bank topic (Easy 1, Medium 2, Hard 3 points;
             12 points = 100%) - read live from progress.db, so nothing is counted twice
  quiz     = moves up after a correct answer and down after a wrong one
  If one of the two has no data yet, the other one counts alone.

Everything lives in the same progress.db as the coach's data.
"""
import difflib
from collections import deque
from datetime import datetime

import progress_db as db
from skill_tree import ALIASES, CONCEPTS

UNLOCK_AT = 0.6      # prerequisites need this much mastery to unlock a concept
MASTERED_AT = 0.8    # counts as "mastered"
PRACTICE_TARGET = 12  # practice points for 100% (e.g. 2 easy + 3 medium + 1 hard = 11)
QUIZ_RATE = 0.3      # how fast quiz answers move the quiz score
ESCALATE_REPEAT = 2  # the SAME mistake seen this often -> ask the teacher
ESCALATE_WRONG = 3   # or this many wrong quiz answers on one concept since the teacher last helped
POINTS = {"Easy": 1, "Medium": 2, "Hard": 3}


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------
def connect():
    con = db.connect()  # also creates the coach's tables
    con.executescript("""
        CREATE TABLE IF NOT EXISTS quiz_scores (
            concept TEXT PRIMARY KEY, score REAL, attempts INTEGER, correct INTEGER, updated TEXT);
        CREATE TABLE IF NOT EXISTS misconceptions (
            id INTEGER PRIMARY KEY, concept TEXT, text TEXT, count INTEGER DEFAULT 1,
            status TEXT DEFAULT 'open', source TEXT, created TEXT, updated TEXT);
        CREATE TABLE IF NOT EXISTS brain_log (
            id INTEGER PRIMARY KEY, at TEXT, agent TEXT, concept TEXT, kind TEXT, detail TEXT);
        CREATE TABLE IF NOT EXISTS teacher_notes (
            id INTEGER PRIMARY KEY, concept TEXT, note TEXT, teacher TEXT, at TEXT);
    """)
    _add_column(con, "misconceptions", "escalated", "INTEGER DEFAULT 0")
    _add_column(con, "quiz_scores", "wrong_since_teacher", "INTEGER DEFAULT 0")
    return con


def _add_column(con, table, column, kind):
    """Older progress.db files don't have the new columns yet - add them once."""
    if column not in [r["name"] for r in con.execute(f"PRAGMA table_info({table})")]:
        con.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
        con.commit()


def _now():
    return datetime.now().isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# The skill tree as a graph
# ---------------------------------------------------------------------------
def topo_order():
    """Kahn's algorithm on the skill tree (raises if someone added a cycle)."""
    indeg = {c: 0 for c in CONCEPTS}
    children = {c: [] for c in CONCEPTS}
    for c, (pre, _) in CONCEPTS.items():
        for p in pre:
            if p not in CONCEPTS:
                raise ValueError(f"'{c}' needs unknown concept '{p}'")
            indeg[c] += 1
            children[p].append(c)
    queue = deque(c for c in CONCEPTS if indeg[c] == 0)
    order = []
    while queue:
        u = queue.popleft()
        order.append(u)
        for v in children[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    if len(order) != len(CONCEPTS):
        raise ValueError("The skill tree has a cycle - check the prerequisites in skill_tree.py")
    return order


def find_concept(text):
    """Map free text ("dijkstras algo", "binary search tree") to a concept name, or None.
    Exact name first; otherwise the LONGEST matching name/alias wins."""
    if not text or not text.strip():
        return None
    t = text.lower().strip()
    for c in CONCEPTS:
        if t == c.lower():
            return c
    candidates = [(c.lower(), c) for c in CONCEPTS] + list(ALIASES.items())
    hits = [(len(word), c) for word, c in candidates if word in t]
    hits += [(len(t), c) for c in CONCEPTS if len(t) >= 3 and t in c.lower()]
    if hits:
        return max(hits)[1]
    close = difflib.get_close_matches(t, [c.lower() for c in CONCEPTS], n=1, cutoff=0.6)
    return next(c for c in CONCEPTS if c.lower() == close[0]) if close else None


def _need(concept):
    c = find_concept(concept)
    if not c:
        raise ValueError(f"Unknown concept '{concept}'. Concepts: {', '.join(CONCEPTS)}")
    return c


# ---------------------------------------------------------------------------
# Mastery
# ---------------------------------------------------------------------------
def _practice_scores():
    """Practice score per concept from the coach's solved problems (read live)."""
    points = {}
    for r in db.problems():
        if r["status"] == "solved":
            points[r["topic"]] = points.get(r["topic"], 0) + POINTS.get(r["difficulty"], 2)
    out = {}
    for c, (_, topic) in CONCEPTS.items():
        out[c] = None if topic is None else min(1.0, points.get(topic, 0) / PRACTICE_TARGET)
    return out


def skill_tree():
    """{concept: {mastery, practice, quiz, quiz_attempts, status, prereqs, open_misconceptions}}
    status: mastered / learning / ready (unlocked, not started) / locked"""
    con = connect()
    quiz = {r["concept"]: r for r in con.execute("SELECT * FROM quiz_scores")}
    open_mis = {}
    for r in con.execute("SELECT concept, COUNT(*) n FROM misconceptions WHERE status='open' GROUP BY concept"):
        open_mis[r["concept"]] = r["n"]
    practice = _practice_scores()

    tree = {}
    for c in topo_order():  # topological order: prerequisites are always computed first
        pre, _ = CONCEPTS[c]
        q = quiz.get(c)
        p = practice[c]
        has_p = p is not None and p > 0
        has_q = q is not None and q["attempts"] > 0
        if has_p and has_q:
            m = 0.5 * p + 0.5 * q["score"]
        elif has_q:
            m = q["score"]
        else:
            m = p or 0.0
        unlocked = all(tree[x]["mastery"] >= UNLOCK_AT for x in pre)
        if m >= MASTERED_AT:
            status = "mastered"
        elif m > 0 or has_q:
            status = "learning"
        elif unlocked:
            status = "ready"
        else:
            status = "locked"
        tree[c] = dict(mastery=round(m, 3), practice=p, quiz=q["score"] if q else None,
                       quiz_attempts=q["attempts"] if q else 0, status=status, prereqs=pre,
                       unlocked=unlocked, open_misconceptions=open_mis.get(c, 0))
    return tree


# ---------------------------------------------------------------------------
# Writing to the brain (called by the agents' tools)
# ---------------------------------------------------------------------------
def log(agent, concept, kind, detail="", con=None):
    c = find_concept(concept) if concept else None
    own = con is None
    con = con or connect()
    con.execute("INSERT INTO brain_log (at, agent, concept, kind, detail) VALUES (?, ?, ?, ?, ?)",
                (_now(), agent, c, kind, detail))
    if own:
        con.commit()


def record_quiz(concept, correct, question="", agent="quiz_maker"):
    """A quiz answer moves the quiz score: correct -> up, wrong -> down."""
    c = _need(concept)
    con = connect()
    row = con.execute("SELECT * FROM quiz_scores WHERE concept=?", (c,)).fetchone()
    score, attempts, right = (row["score"], row["attempts"], row["correct"]) if row else (0.3, 0, 0)
    score = score + QUIZ_RATE * (1 - score) if correct else score - QUIZ_RATE * score
    con.execute("INSERT INTO quiz_scores (concept, score, attempts, correct, updated) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(concept) DO UPDATE SET score=excluded.score, attempts=excluded.attempts, "
                "correct=excluded.correct, updated=excluded.updated",
                (c, score, attempts + 1, right + (1 if correct else 0), _now()))
    if not correct:
        con.execute("UPDATE quiz_scores SET wrong_since_teacher = COALESCE(wrong_since_teacher, 0) + 1 "
                    "WHERE concept=?", (c,))
    log(agent, c, "quiz_correct" if correct else "quiz_wrong", question, con)
    con.commit()
    m = skill_tree()[c]["mastery"]
    return f"{c}: {'correct' if correct else 'wrong'} -> mastery now {m:.0%}"


def add_misconception(concept, text, source="quiz_maker"):
    """Save HOW the student is wrong. A similar open note is counted again instead of duplicated."""
    c = _need(concept)
    con = connect()
    for r in con.execute("SELECT * FROM misconceptions WHERE concept=? AND status='open'", (c,)):
        if difflib.SequenceMatcher(None, r["text"].lower(), text.lower()).ratio() > 0.75:
            con.execute("UPDATE misconceptions SET count=count+1, updated=? WHERE id=?", (_now(), r["id"]))
            log(source, c, "misconception_again", text, con)
            con.commit()
            return f"Misconception #{r['id']} seen again ({r['count'] + 1}x): {r['text']}"
    cur = con.execute("INSERT INTO misconceptions (concept, text, source, created, updated) VALUES (?, ?, ?, ?, ?)",
                      (c, text.strip(), source, _now(), _now()))
    log(source, c, "misconception_new", text, con)
    con.commit()
    return f"New misconception #{cur.lastrowid} for {c}: {text.strip()}"


def resolve_misconception(id_or_concept, agent="tutor"):
    """Mark a misconception as fixed (by id, or all open ones of a concept)."""
    con = connect()
    if str(id_or_concept).strip().isdigit():
        rows = con.execute("SELECT * FROM misconceptions WHERE id=? AND status='open'", (int(id_or_concept),)).fetchall()
    else:
        rows = con.execute("SELECT * FROM misconceptions WHERE concept=? AND status='open'",
                           (_need(id_or_concept),)).fetchall()
    for r in rows:
        con.execute("UPDATE misconceptions SET status='fixed', updated=? WHERE id=?", (_now(), r["id"]))
        log(agent, r["concept"], "misconception_fixed", r["text"], con)
    con.commit()
    return f"Marked {len(rows)} misconception(s) as fixed." if rows else "No open misconception found."


# ---------------------------------------------------------------------------
# Reading from the brain
# ---------------------------------------------------------------------------
def misconceptions(concept=None, status="open"):
    con = connect()
    sql, args = "SELECT * FROM misconceptions WHERE status=?", [status]
    if concept:
        sql += " AND concept=?"
        args.append(_need(concept))
    return [dict(r) for r in con.execute(sql + " ORDER BY count DESC, updated DESC", args)]


def recent_log(limit=10):
    return [dict(r) for r in connect().execute("SELECT * FROM brain_log ORDER BY id DESC LIMIT ?", (limit,))]


def learning_path(goal):
    """Shortest learning path: every not-yet-mastered prerequisite of the goal (recursively),
    in topological order, ending with the goal itself."""
    g = _need(goal)
    tree = skill_tree()
    needed, stack = set(), [g]
    while stack:  # DFS backwards over prerequisites
        c = stack.pop()
        if c in needed:
            continue
        needed.add(c)
        stack.extend(p for p in CONCEPTS[c][0] if tree[p]["mastery"] < MASTERED_AT)
    return [c for c in topo_order() if c in needed and (c == g or tree[c]["mastery"] < MASTERED_AT)]


def next_concepts(limit=3):
    """What to learn next: concepts with open mistakes, then ones you are learning, then new
    unlocked ones (in topological order)."""
    tree = skill_tree()
    order = topo_order()
    cands = [c for c in order if tree[c]["status"] != "mastered"
             and (tree[c]["unlocked"] or tree[c]["open_misconceptions"])]
    # open mistakes first, then what you are already learning, then new unlocked concepts
    cands.sort(key=lambda c: (-tree[c]["open_misconceptions"], tree[c]["status"] != "learning",
                              -tree[c]["mastery"], order.index(c)))
    return cands[:limit]


def profile_text(focus=None):
    """Short summary of the student for an agent's prompt."""
    tree = skill_tree()
    if focus:
        f = find_concept(focus)
    else:
        f = None
    mastered = [c for c, v in tree.items() if v["status"] == "mastered"]
    learning = [f"{c} {v['mastery']:.0%}" for c, v in tree.items() if v["status"] == "learning"]
    lines = [
        "STUDENT PROFILE (shared brain):",
        "Mastered: " + (", ".join(mastered) or "nothing yet"),
        "Learning: " + (", ".join(learning) or "nothing yet"),
        "Ready to learn next: " + (", ".join(next_concepts()) or "-"),
    ]
    mis = misconceptions()
    if f:
        mis = [m for m in mis if m["concept"] == f] or mis
    if mis:
        lines.append("Open misconceptions (address these!):")
        lines += [f"  #{m['id']} [{m['concept']}] {m['text']} (seen {m['count']}x)" for m in mis[:5]]
    if f:
        v = tree[f]
        locked = [p for p in v["prereqs"] if tree[p]["mastery"] < UNLOCK_AT]
        lines.append(f"Focus concept {f}: mastery {v['mastery']:.0%}, status {v['status']}"
                     + (f", missing prerequisites: {', '.join(locked)}" if locked else ""))
    notes = teacher_notes(f, 3) if f else teacher_notes(None, 2)
    if notes:
        lines.append("Notes from the human TEACHER (follow their way of explaining!):")
        lines += [f"  [{n['concept']}] {n['note']}" for n in notes]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Picture of the skill tree
# ---------------------------------------------------------------------------
def draw_skill_tree(out_dir="outputs", highlight_path=None):
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx

    tree = skill_tree()
    G = nx.DiGraph()
    for c, (pre, _) in CONCEPTS.items():
        G.add_node(c)
        for p in pre:
            G.add_edge(p, c)
    level = {}
    for c in topo_order():
        level[c] = 1 + max([level[p] for p in CONCEPTS[c][0]], default=-1)
        G.nodes[c]["layer"] = level[c]
    pos = nx.multipartite_layout(G, subset_key="layer", align="vertical")

    colors = {"mastered": "#97C459", "learning": "#85B7EB", "ready": "#FAC775", "locked": "#D3D1C7"}
    path = list(highlight_path or [])
    path_edges = set(zip(path, path[1:]))
    fig, ax = plt.subplots(figsize=(16, 9), dpi=100)
    ax.set_axis_off()
    curve = "arc3,rad=0.18"  # curved lines don't run behind other circles
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#B4B2A9", width=1.2, arrows=True,
                           arrowsize=14, node_size=3600, connectionstyle=curve)
    if path_edges:
        on_path = [e for e in G.edges if e[1] in path and e[0] in path]
        nx.draw_networkx_edges(G, pos, edgelist=on_path, ax=ax, edge_color="#E24B4A", width=3,
                               arrows=True, arrowsize=18, node_size=3600, connectionstyle=curve)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=3600,
                           node_color=[colors[tree[c]["status"]] for c in G.nodes],
                           edgecolors=["#E24B4A" if c in path else "#444441" for c in G.nodes],
                           linewidths=[3 if c in path else 1 for c in G.nodes])
    labels = {}
    for c in G.nodes:
        name = c.replace("Topological Sort", "Topo Sort").replace("Bellman-Ford", "Bellman- Ford")
        name = name.replace(" ", "\n") if len(name) > 9 else name
        warn = " !" if tree[c]["open_misconceptions"] else ""
        labels[c] = f"{name}\n{tree[c]['mastery']:.0%}{warn}"
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax, font_size=8, font_weight="bold")

    from matplotlib.patches import Patch
    legend = [Patch(color=colors[s], label=s) for s in ("mastered", "learning", "ready", "locked")]
    if path:
        legend.append(Patch(color="#E24B4A", label="your learning path"))
    ax.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=5, frameon=False, fontsize=11)
    done = sum(1 for v in tree.values() if v["status"] == "mastered")
    title = f"Skill tree: {done}/{len(tree)} mastered   ('!' = open misconception)"
    if path:
        title += f"\nPath to {path[-1]}: " + " -> ".join(path)
    ax.set_title(title, fontsize=14)
    ax.margins(0.06)
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "skill_tree.png")
    fig.savefig(out)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# The open quiz (its answer key waits here until the student answers)
# ---------------------------------------------------------------------------
def save_quiz(quiz):
    import json
    con = connect()
    con.execute("CREATE TABLE IF NOT EXISTS pending_quiz (id INTEGER PRIMARY KEY CHECK (id = 1), data TEXT, created TEXT)")
    con.execute("INSERT OR REPLACE INTO pending_quiz (id, data, created) VALUES (1, ?, ?)", (json.dumps(quiz), _now()))
    con.commit()


def pending_quiz():
    import json
    con = connect()
    con.execute("CREATE TABLE IF NOT EXISTS pending_quiz (id INTEGER PRIMARY KEY CHECK (id = 1), data TEXT, created TEXT)")
    row = con.execute("SELECT data FROM pending_quiz WHERE id = 1").fetchone()
    return json.loads(row["data"]) if row else None


def clear_quiz():
    pending_quiz()  # makes sure the table exists
    con = connect()
    con.execute("DELETE FROM pending_quiz WHERE id = 1")
    con.commit()


# ---------------------------------------------------------------------------
# Teacher handover: when should a human help, and what did they say?
# ---------------------------------------------------------------------------
def needs_teacher():
    """Concepts where the student is stuck: the same mistake seen ESCALATE_REPEAT times, or
    ESCALATE_WRONG wrong quiz answers since the teacher last helped. Most urgent first."""
    con = connect()
    cases = {}
    for r in con.execute("SELECT * FROM misconceptions WHERE status='open' AND COALESCE(escalated,0)=0 "
                         "AND count >= ? ORDER BY count DESC", (ESCALATE_REPEAT,)):
        cases.setdefault(r["concept"], f"made the same mistake {r['count']}x: {r['text']}")
    for r in con.execute("SELECT * FROM quiz_scores WHERE COALESCE(wrong_since_teacher,0) >= ?", (ESCALATE_WRONG,)):
        cases.setdefault(r["concept"], f"{r['wrong_since_teacher']} wrong quiz answers on {r['concept']}")
    return [{"concept": c, "reason": why} for c, why in cases.items()]


def teacher_case(concept, reason="The student asked for the teacher"):
    """Everything the teacher needs to see, in one small dict (shown when the crew pauses)."""
    c = find_concept(concept) if concept else None
    con = connect()
    if c:
        wrong = list(dict.fromkeys(r["detail"] for r in con.execute(  # newest first, no duplicates
            "SELECT detail FROM brain_log WHERE concept=? AND kind='quiz_wrong' ORDER BY id DESC LIMIT 10", (c,))))[:5]
        mistakes = [f"{m['text']} (seen {m['count']}x)" for m in misconceptions(c)]
        mastery = skill_tree()[c]["mastery"]
    else:
        wrong, mistakes, mastery = [], [], None
    return {"concept": c or "general", "reason": reason, "mastery": mastery,
            "mistakes": mistakes, "wrong_questions": wrong}


def record_teacher_help(concept, note, teacher="teacher"):
    """Save the teacher's message and calm the triggers, so the same case doesn't pause again."""
    c = find_concept(concept) if concept else None
    con = connect()
    if note.strip():
        con.execute("INSERT INTO teacher_notes (concept, note, teacher, at) VALUES (?, ?, ?, ?)",
                    (c or "general", note.strip(), teacher, _now()))
    if c:
        con.execute("UPDATE misconceptions SET escalated=1 WHERE concept=? AND status='open'", (c,))
        con.execute("UPDATE quiz_scores SET wrong_since_teacher=0 WHERE concept=?", (c,))
    log(teacher, c, "teacher_note" if note.strip() else "teacher_skipped", note.strip()[:200], con)
    con.commit()


def teacher_notes(concept=None, limit=5):
    con = connect()
    if concept:
        c = find_concept(concept)
        rows = con.execute("SELECT * FROM teacher_notes WHERE concept=? ORDER BY id DESC LIMIT ?", (c, limit))
    else:
        rows = con.execute("SELECT * FROM teacher_notes ORDER BY id DESC LIMIT ?", (limit,))
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Small saved state between messages (e.g. the "think it through" conversation)
# ---------------------------------------------------------------------------
def kv_set(key, value):
    import json
    con = connect()
    con.execute("CREATE TABLE IF NOT EXISTS state_kv (key TEXT PRIMARY KEY, data TEXT, at TEXT)")
    con.execute("INSERT OR REPLACE INTO state_kv (key, data, at) VALUES (?, ?, ?)", (key, json.dumps(value), _now()))
    con.commit()


def kv_get(key):
    import json
    con = connect()
    con.execute("CREATE TABLE IF NOT EXISTS state_kv (key TEXT PRIMARY KEY, data TEXT, at TEXT)")
    row = con.execute("SELECT data FROM state_kv WHERE key=?", (key,)).fetchone()
    return json.loads(row["data"]) if row else None


def kv_del(key):
    kv_get(key)  # makes sure the table exists
    con = connect()
    con.execute("DELETE FROM state_kv WHERE key=?", (key,))
    con.commit()


def mark_handled(concept, agent="reflection"):
    """The repeated mistake on this concept was worked through: don't trigger again right away."""
    c = find_concept(concept)
    if not c:
        return
    con = connect()
    con.execute("UPDATE misconceptions SET escalated=1 WHERE concept=? AND status='open'", (c,))
    con.execute("UPDATE quiz_scores SET wrong_since_teacher=0 WHERE concept=?", (c,))
    log(agent, c, "worked_through", "", con)
    con.commit()


stuck_concepts = needs_teacher  # same rule, clearer name for the reflection loop
