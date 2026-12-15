"""
progress_db.py - LONG-TERM MEMORY for the coach (a SQLite file on your laptop).

Short-term memory (Step 2): the chat itself, lost when you quit.
Long-term memory (this file): which problems you solved, kept forever in progress.db.

Tables:
  problems  - the problem bank (+ problems you add yourself)
  progress  - latest status per problem: solved / attempted / revisit
  history   - every change with a timestamp (so you can see streaks later)
"""
import difflib
import os
import sqlite3
from datetime import datetime

from problem_bank import TOPICS

DB_PATH = os.getenv("PROGRESS_DB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "progress.db"))
STATUSES = ("solved", "attempted", "revisit")
DIFF_ORDER = {"Easy": 0, "Medium": 1, "Hard": 2}
_SEEDED = set()


def connect():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.executescript("""
        CREATE TABLE IF NOT EXISTS problems (
            id INTEGER PRIMARY KEY, topic TEXT, position INTEGER, platform TEXT,
            title TEXT, difficulty TEXT, url TEXT, custom INTEGER DEFAULT 0,
            UNIQUE(topic, title));
        CREATE TABLE IF NOT EXISTS progress (
            problem_id INTEGER PRIMARY KEY REFERENCES problems(id),
            status TEXT, notes TEXT, updated_at TEXT);
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY, problem_id INTEGER, status TEXT, at TEXT);
    """)
    if DB_PATH not in _SEEDED:  # add bank problems once per run (ignores ones already there)
        for topic, items in TOPICS.items():
            for pos, (platform, title, diff, url) in enumerate(items):
                con.execute("INSERT OR IGNORE INTO problems (topic, position, platform, title, difficulty, url)"
                            " VALUES (?, ?, ?, ?, ?, ?)", (topic, pos, platform, title, diff, url))
        con.commit()
        _SEEDED.add(DB_PATH)
    return con


# ---------------------------------------------------------------------------
# Finding things by name (typos are OK)
# ---------------------------------------------------------------------------
def _norm(s):
    return "".join(ch for ch in s.lower() if ch.isalnum())


def find_topic(query):
    if not query.strip():
        return None
    names = list(TOPICS) + [r["topic"] for r in connect().execute("SELECT DISTINCT topic FROM problems")]
    q = _norm(query)
    for name in names:
        if q == _norm(name) or q in _norm(name):
            return name
    close = difflib.get_close_matches(query.lower(), [n.lower() for n in names], n=1, cutoff=0.4)
    return next((n for n in names if n.lower() == close[0]), None) if close else None


def find_problems(query):
    """Exact title -> link slug -> 'contains' -> fuzzy. Returns a list of rows."""
    con = connect()
    rows = con.execute("SELECT * FROM problems").fetchall()
    q = _norm(query)
    exact = [r for r in rows if _norm(r["title"]) == q or _norm(r["url"].rstrip("/").split("/")[-2 if "geeksforgeeks" in r["url"] else -1]) == q]
    if exact:
        return exact
    contains = [r for r in rows if q and q in _norm(r["title"])]
    if contains:
        return contains
    scored = sorted(((difflib.SequenceMatcher(None, q, _norm(r["title"])).ratio(), i)
                     for i, r in enumerate(rows)), reverse=True)
    if scored and scored[0][0] >= 0.85:  # one clear winner (small typo)
        return [rows[scored[0][1]]]
    return [rows[i] for score, i in scored[:3] if score >= 0.6]


# ---------------------------------------------------------------------------
# Writing to memory
# ---------------------------------------------------------------------------
def mark(problem, status="solved", notes="", topic="", difficulty="Medium", url=""):
    status = status.lower().strip()
    if status not in STATUSES:
        return f"Status must be one of {STATUSES}"
    matches = find_problems(problem)
    con = connect()
    if len(matches) > 1 and not any(_norm(m["title"]) == _norm(problem) for m in matches):
        names = "; ".join(f"{m['title']} ({m['topic']})" for m in matches)
        return f"'{problem}' matches several problems: {names}. Which one?"
    if not matches:  # not in the bank -> add as a custom problem
        t = find_topic(topic)
        if not t:
            return (f"'{problem}' is not in the problem bank. Tell me its topic so I can save it "
                    f"(topics: {', '.join(TOPICS)}).")
        platform = "GFG" if "geeksforgeeks" in url else "LeetCode" if "leetcode" in url else "Other"
        con.execute("INSERT OR IGNORE INTO problems (topic, position, platform, title, difficulty, url, custom)"
                    " VALUES (?, 100, ?, ?, ?, ?, 1)", (t, platform, problem.strip(), difficulty, url))
        con.commit()
        matches = con.execute("SELECT * FROM problems WHERE topic=? AND title=?", (t, problem.strip())).fetchall()
    exact = [m for m in matches if _norm(m["title"]) == _norm(problem)]
    p = (exact or matches)[0]
    now = datetime.now().isoformat(timespec="seconds")
    con.execute("INSERT INTO progress (problem_id, status, notes, updated_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(problem_id) DO UPDATE SET status=excluded.status, "
                "notes=CASE WHEN excluded.notes != '' THEN excluded.notes ELSE progress.notes END, "
                "updated_at=excluded.updated_at", (p["id"], status, notes, now))
    con.execute("INSERT INTO history (problem_id, status, at) VALUES (?, ?, ?)", (p["id"], status, now))
    con.commit()
    done = con.execute("SELECT COUNT(*) FROM problems pr JOIN progress g ON g.problem_id = pr.id "
                       "WHERE pr.topic=? AND g.status='solved'", (p["topic"],)).fetchone()[0]
    total = con.execute("SELECT COUNT(*) FROM problems WHERE topic=?", (p["topic"],)).fetchone()[0]
    return (f"Saved: {p['title']} ({p['difficulty']}, {p['platform']}) -> {status}. "
            f"Topic '{p['topic']}': {done}/{total} solved.")


def unmark(problem):
    matches = find_problems(problem)
    if len(matches) != 1:
        return f"Found {len(matches)} matches for '{problem}', please be more specific."
    con = connect()
    con.execute("DELETE FROM progress WHERE problem_id=?", (matches[0]["id"],))
    con.commit()
    return f"Removed progress for {matches[0]['title']}."


# ---------------------------------------------------------------------------
# Reading from memory
# ---------------------------------------------------------------------------
def _rows(topic=None):
    sql = ("SELECT pr.*, g.status, g.notes, g.updated_at FROM problems pr "
           "LEFT JOIN progress g ON g.problem_id = pr.id")
    args = ()
    if topic:
        sql += " WHERE pr.topic = ?"
        args = (topic,)
    return connect().execute(sql + " ORDER BY pr.topic, pr.position", args).fetchall()


def summary():
    """{topic: {'solved':n, 'attempted':n, 'revisit':n, 'total':n, 'by_diff':{...}}} in bank order."""
    out = {t: dict(solved=0, attempted=0, revisit=0, total=0,
                   by_diff={d: [0, 0] for d in DIFF_ORDER}) for t in TOPICS}
    for r in _rows():
        s = out.setdefault(r["topic"], dict(solved=0, attempted=0, revisit=0, total=0,
                                            by_diff={d: [0, 0] for d in DIFF_ORDER}))
        s["total"] += 1
        s["by_diff"].setdefault(r["difficulty"], [0, 0])[1] += 1
        if r["status"]:
            s[r["status"]] += 1
            if r["status"] == "solved":
                s["by_diff"][r["difficulty"]][0] += 1
    return out


def summary_text(topic=""):
    if topic:
        t = find_topic(topic)
        if not t:
            return f"Unknown topic '{topic}'. Topics: {', '.join(TOPICS)}"
        icon = {"solved": "[x]", "attempted": "[~]", "revisit": "[!]", None: "[ ]"}
        lines = [f"{t}:"]
        for r in _rows(t):
            note = f"  - note: {r['notes']}" if r["notes"] else ""
            lines.append(f"{icon[r['status']]} {r['difficulty']:6} {r['title']} ({r['platform']}) {r['url']}{note}")
        lines.append("Legend: [x] solved  [~] attempted  [!] revisit  [ ] not done")
        return "\n".join(lines)
    s = summary()
    total = sum(v["total"] for v in s.values())
    solved = sum(v["solved"] for v in s.values())
    lines = [f"Overall: {solved}/{total} solved"]
    for t, v in s.items():
        bar = "#" * v["solved"] + "-" * (v["total"] - v["solved"])
        d = v["by_diff"]
        extra = []
        if v["attempted"]:
            extra.append(f"{v['attempted']} attempted")
        if v["revisit"]:
            extra.append(f"{v['revisit']} to revisit")
        lines.append(f"{t:40} [{bar}] {v['solved']}/{v['total']}  "
                     f"(E {d['Easy'][0]}/{d['Easy'][1]}, M {d['Medium'][0]}/{d['Medium'][1]}, "
                     f"H {d['Hard'][0]}/{d['Hard'][1]})" + (f"  {', '.join(extra)}" if extra else ""))
    return "\n".join(lines)


def next_problems(topic="", count=3):
    """Revisit ones first, then the next unsolved problems easy -> hard.
    No topic given: continue the started topic with the most progress, else the next new topic."""
    if topic:
        t = find_topic(topic)
        if not t:
            return f"Unknown topic '{topic}'. Topics: {', '.join(TOPICS)}"
    else:
        s = summary()
        started = [k for k, v in s.items() if 0 < v["solved"] + v["attempted"] and v["solved"] < v["total"]]
        fresh = [k for k, v in s.items() if v["solved"] == 0 and v["attempted"] == 0]
        if started:
            t = max(started, key=lambda k: s[k]["solved"] / s[k]["total"])
        elif fresh:
            t = fresh[0]
        else:
            return "Amazing - every problem in the bank is solved!"
    rows = [r for r in _rows(t) if r["status"] != "solved"]
    rows.sort(key=lambda r: (r["status"] != "revisit", DIFF_ORDER.get(r["difficulty"], 1), r["position"]))
    if not rows:
        return f"You solved every problem in '{t}'. Pick another topic!"
    picks = rows[:max(1, min(int(count), 10))]
    return f"Next in '{t}':\n" + "\n".join(
        f"- {r['title']} ({r['difficulty']}, {r['platform']}) {r['url']}"
        + (" <- marked for revisit" if r["status"] == "revisit" else "") for r in picks)


def chart(out_dir="outputs"):
    """Stacked bar chart of progress per topic. Returns the PNG path."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = summary()
    topics = list(s)[::-1]  # first topic at the top
    parts = [("solved", "#97C459"), ("attempted", "#EF9F27"), ("revisit", "#AFA9EC")]
    fig, ax = plt.subplots(figsize=(11, 0.45 * len(topics) + 1.8), dpi=100)
    left = [0] * len(topics)
    for key, color in parts:
        vals = [s[t][key] for t in topics]
        ax.barh(topics, vals, left=left, color=color, label=key, edgecolor="white")
        left = [a + b for a, b in zip(left, vals)]
    rest = [s[t]["total"] - l for t, l in zip(topics, left)]
    ax.barh(topics, rest, left=left, color="#E8E6DF", label="not done", edgecolor="white")
    for i, t in enumerate(topics):
        ax.text(s[t]["total"] + 0.2, i, f"{s[t]['solved']}/{s[t]['total']}", va="center", fontsize=10)
    total = sum(v["total"] for v in s.values())
    solved = sum(v["solved"] for v in s.values())
    ax.set_title(f"DSA progress: {solved}/{total} solved", fontsize=14, pad=30)
    ax.set_xlim(0, max(v["total"] for v in s.values()) + 1.5)
    ax.set_xticks([])
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False)
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "dsa_progress.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def problems(topic=None):
    """All problems (optionally of one topic) with their status, as plain dicts (for the UI)."""
    return [dict(r) for r in _rows(topic)]
