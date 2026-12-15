"""
O(Yeah) - your DSA agent crew. Step 4: Streamlit web app

Run:
  pip install streamlit
  streamlit run app.py
Opens http://localhost:8501 in your browser.
"""
import base64
import os
import re
import shutil
import uuid

import streamlit as st

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

st.set_page_config(page_title="O(Yeah) - your DSA crew", page_icon="🔥", layout="wide")

import progress_db as db  # noqa: E402  (after set_page_config)
from problem_bank import TOPICS  # noqa: E402

AGENTS = {
    "tutor": ("🧑‍🏫", "Tutor"),
    "coach": ("🏋️", "Coach"),
    "quiz_maker": ("📝", "Quiz maker"),
    "reflection": ("🧠", "Think it through"),
    "teacher": ("👩‍🏫", "Your teacher"),
}
IMAGE_RE = re.compile(r"Saved (animation|chart|final picture): (\S+)")


# ---------------------------------------------------------------------------
# The crew (built once, then cached)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Starting the agents...")
def get_crew(model, _key_hint):
    from langchain.chat_models import init_chat_model
    from step5_brain_crew import build_crew  # the crew that shares one brain
    llm = init_chat_model(model, temperature=0)
    return build_crew(llm)


def images_from(text):
    """Find picture paths in a tool result. Prefer the GIF animation over the final PNG."""
    found = IMAGE_RE.findall(text)
    gifs = [p for kind, p in found if kind == "animation"]
    charts = [p for kind, p in found if kind == "chart"]
    keep = []
    for p in gifs + charts:  # copy, so a later run of the same algorithm can't overwrite it
        if os.path.exists(p):
            os.makedirs("outputs/chat", exist_ok=True)
            copy = os.path.join("outputs/chat", f"{uuid.uuid4().hex[:8]}_{os.path.basename(p)}")
            shutil.copy(p, copy)
            keep.append(copy)
    return keep


def show_image(path):
    """GIFs are embedded as HTML so they always ANIMATE (st.image with a width freezes them)."""
    if not os.path.exists(path):
        st.caption(f"(picture {path} was deleted)")
    elif path.endswith(".gif"):
        data = base64.b64encode(open(path, "rb").read()).decode()
        st.markdown(f'<img src="data:image/gif;base64,{data}" '
                    f'style="width:100%; max-width:820px; border-radius:8px">', unsafe_allow_html=True)
    else:
        st.image(path, width=820)


def short(args):
    return ", ".join(f"{k}={v!r}" for k, v in args.items() if v not in ("", None)) or ""


# ---------------------------------------------------------------------------
# Session state (survives Streamlit reruns)
# ---------------------------------------------------------------------------
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "chat" not in st.session_state:
    st.session_state.chat = []  # {"role", "agent", "content", "images", "steps"}


# ---------------------------------------------------------------------------
# Sidebar: settings + progress
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🔥 O(Yeah)")
    st.caption("Your DSA agent crew: tutor · coach · quiz maker")
    page = st.radio("Page", ["💬 Chat", "🌳 Skill tree", "📋 Problem tracker"], label_visibility="collapsed")

    if not os.getenv("GROQ_API_KEY"):
        key = st.text_input("Groq API key", type="password", help="Or put GROQ_API_KEY in a .env file")
        if key:
            os.environ["GROQ_API_KEY"] = key
    model = st.text_input("Model", os.getenv("MODEL", "groq:openai/gpt-oss-120b"))

    st.divider()
    summary = db.summary()
    solved = sum(v["solved"] for v in summary.values())
    total = sum(v["total"] for v in summary.values())
    st.metric("Problems solved", f"{solved} / {total}")
    st.progress(solved / total if total else 0.0)
    started = {t: v for t, v in summary.items() if v["solved"] or v["attempted"] or v["revisit"]}
    for t, v in started.items():
        st.caption(f"{t}: {v['solved']}/{v['total']}")
        st.progress(v["solved"] / v["total"])

    if st.session_state.get("teacher_case"):
        st.warning("👩‍🏫 A student needs the teacher - see the chat")
    st.divider()
    if st.button("🗑️ New conversation", width="stretch"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.chat = []
        st.session_state.teacher_case = None
        st.rerun()


# ---------------------------------------------------------------------------
# Page 1: chat
# ---------------------------------------------------------------------------
def render_message(m):
    if m["role"] == "user":
        with st.chat_message("user"):
            st.markdown(m["content"])
        return
    icon, name = AGENTS.get(m["agent"], ("🤖", m["agent"]))
    with st.chat_message("assistant", avatar=icon):
        st.caption(name)
        if m.get("steps"):
            with st.expander(f"🔍 How the crew worked ({len(m['steps'])} steps)"):
                st.markdown("<br>".join(m["steps"]), unsafe_allow_html=True)
        st.markdown(m["content"])
        for path in m.get("images", []):
            show_image(path)


def run_crew(question=None, resume=None):
    """Run the crew for a new question, or RESUME it after the teacher answered (resume=dict)."""
    from langchain_core.messages import HumanMessage
    from langgraph.types import Command

    crew = get_crew(model, bool(os.getenv("GROQ_API_KEY")))
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    if resume is not None:
        inputs = Command(resume=resume)
    else:
        inputs = {"messages": [HumanMessage(question)], "turn_steps": 0}
    answers, images, steps = [], {}, []

    with st.status("The crew is working...", expanded=True) as status:
        for namespace, update in crew.stream(inputs, config, stream_mode="updates", subgraphs=True):
            for node, data in update.items():
                if node == "__interrupt__":  # the crew PAUSED and waits for the teacher
                    st.session_state.teacher_case = data[0].value
                    line = "⏸️ **Paused** - the crew is waiting for the teacher"
                elif not namespace:  # top-level graph
                    if node == "supervisor":
                        line = f"🧭 **Supervisor** → `{data['next']}` — {data['reason']}"
                    elif node in AGENTS or node == "reflect":
                        msg = data["messages"][-1]  # the message itself says which agent wrote it
                        answers.append((msg.response_metadata.get("agent", node), msg.content))
                        continue
                    else:
                        continue
                else:  # inside an agent (tutor / coach)
                    agent = namespace[0].split(":")[0]
                    msg = data["messages"][-1]
                    if node == "tools":
                        text = msg.content if isinstance(msg.content, str) else str(msg.content)
                        images.setdefault(agent, []).extend(images_from(text))
                        line = f"&nbsp;&nbsp;&nbsp;🔧 `{msg.name}` → {text.splitlines()[0][:120]}"
                    elif msg.tool_calls:
                        line = "&nbsp;&nbsp;&nbsp;" + "<br>".join(
                            f"{AGENTS.get(agent, ('🤖',))[0]} {agent} calls `{c['name']}({short(c['args'])})`"
                            for c in msg.tool_calls)
                    else:
                        continue
                steps.append(line)
                st.markdown(line, unsafe_allow_html=True)
        label = "Waiting for the teacher" if st.session_state.get("teacher_case") else f"Done - {len(steps)} steps"
        status.update(label=label, state="complete", expanded=False)

    for i, (agent, text) in enumerate(answers):
        st.session_state.chat.append(dict(role="assistant", agent=agent, content=text,
                                          images=images.pop(agent, []),
                                          steps=steps if i == 0 else []))


def teacher_panel():
    """Human in the loop: shown while the crew is paused at interrupt()."""
    case = st.session_state.teacher_case
    with st.container(border=True):
        st.markdown(f"### 👩‍🏫 Teacher needed: {case['concept']}")
        st.caption("The crew is paused (LangGraph interrupt). In a real class this panel would go to the "
                   "teacher's screen - here you play the teacher.")
        st.markdown(f"**Why:** {case['reason']}")
        if case.get("mastery") is not None:
            st.markdown(f"**Mastery:** {case['mastery']:.0%}")
        for m in case.get("mistakes", []):
            st.markdown(f"- 🐞 {m}")
        for q in case.get("wrong_questions", []):
            st.markdown(f"- ❌ answered wrong: _{q}_")
        if case.get("student_said"):
            st.markdown(f"**Student said:** {case['student_said']}")
        note = st.text_area("Your message to the student", key="teacher_note",
                            placeholder="Explain it your way - the tutor will reuse your explanation later.")
        c1, c2 = st.columns(2)
        send = c1.button("Send to student", type="primary", width="stretch")
        skip = c2.button("Skip for now", width="stretch")
    if send or skip:
        if send and not note.strip():
            st.error("Write a message first, or press Skip.")
            return
        st.session_state.teacher_case = None
        try:
            run_crew(resume={"note": note.strip() if send else ""})
        except Exception as err:
            st.error(f"{type(err).__name__}: {err}")
            return
        st.rerun()


def chat_page():
    st.header("💬 Ask the crew")
    if not st.session_state.chat:
        st.info("Try: **Visualize Dijkstra from A to F** · **Quiz me on Dijkstra** (then answer like "
                "`1-A, 2-C, 3-B`) · **What are my weak spots?** · **How do I get to MST?** · "
                "**I solved Two Sum and Valid Anagram** · **Show my skill tree**. "
                "Make the same quiz mistake twice and the crew helps you think it through.")
    for m in st.session_state.chat:
        render_message(m)

    if st.session_state.get("teacher_case"):
        teacher_panel()  # the crew is paused: the teacher must answer before the chat goes on
        return
    question = st.chat_input("Ask about an algorithm, or tell the coach what you solved...")
    if question:
        if not os.getenv("GROQ_API_KEY") and model.startswith("groq:"):
            st.error("Please enter your Groq API key in the sidebar first.")
            return
        st.session_state.chat.append(dict(role="user", content=question))
        render_message(st.session_state.chat[-1])
        st.session_state.teacher_case = None
        try:
            run_crew(question)
        except Exception as err:  # rate limits, wrong model name, network...
            st.error(f"{type(err).__name__}: {err}")
            return
        st.rerun()  # redraw: new answers + updated progress in the sidebar


# ---------------------------------------------------------------------------
# Page 2: problem tracker (click instead of typing)
# ---------------------------------------------------------------------------
STATUS_LABEL = {None: "⬜ not done", "solved": "✅ solved", "attempted": "🟠 attempted", "revisit": "🔁 revisit"}
LABEL_STATUS = {label: status for status, label in STATUS_LABEL.items()}


def tracker_page():
    import pandas as pd

    st.header("📋 Problem tracker")
    st.caption("Change the status in the table - it is saved to progress.db right away.")
    c1, c2 = st.columns([3, 1])
    topic_filter = c1.selectbox("Topic", ["All topics"] + list(summary))
    if c2.button("📊 Draw progress chart", width="stretch"):
        show_image(db.chart())

    topics = list(summary) if topic_filter == "All topics" else [topic_filter]
    for topic in topics:
        v = summary[topic]
        rows = db.problems(topic)
        with st.expander(f"{'✅' if v['solved'] == v['total'] else '📁'} {topic} - "
                         f"{v['solved']}/{v['total']} solved",
                         expanded=len(topics) == 1 or st.session_state.get("open_topic") == topic):
            df = pd.DataFrame([{
                "Status": STATUS_LABEL[r["status"]],
                "Problem": r["title"],
                "Level": r["difficulty"],
                "Site": r["platform"],
                "Link": r["url"],
                "Notes": r["notes"] or "",
            } for r in rows])
            edited = st.data_editor(
                df, key=f"tbl_{topic}", hide_index=True, width="stretch",
                disabled=["Problem", "Level", "Site", "Link"],
                column_config={
                    "Status": st.column_config.SelectboxColumn(options=list(LABEL_STATUS), required=True,
                                                                width="small"),
                    "Link": st.column_config.LinkColumn(display_text="open"),
                    "Notes": st.column_config.TextColumn(width="medium"),
                })
            changed = False
            for (_, old), (_, new), r in zip(df.iterrows(), edited.iterrows(), rows):
                if old["Status"] != new["Status"] or old["Notes"] != new["Notes"]:
                    status = LABEL_STATUS.get(new["Status"])
                    if status:
                        db.mark(r["title"], status, new["Notes"] or "", topic)
                    else:
                        db.unmark(r["title"])
                    changed = True
            if changed:
                st.session_state.open_topic = topic  # keep this topic open after saving
                st.rerun()


# ---------------------------------------------------------------------------
# Page 3: skill tree (the shared brain)
# ---------------------------------------------------------------------------
STATUS_BADGE = {"mastered": "🟢 mastered", "learning": "🔵 learning", "ready": "🟡 ready", "locked": "⚪ locked"}


def skill_tree_page():
    import pandas as pd
    import brain
    from skill_tree import CONCEPTS

    st.header("🌳 Skill tree - the crew's shared brain")
    st.caption("Mastery = practice (solved problems) + quiz results. A concept unlocks when all its "
               f"prerequisites reach {brain.UNLOCK_AT:.0%}. All agents read and write this.")
    goal = st.selectbox("🎯 Show my learning path to...", ["-"] + brain.topo_order())
    path = brain.learning_path(goal) if goal != "-" else None
    if path:
        st.success("**Your path:** " + " → ".join(path))
    st.image(brain.draw_skill_tree(highlight_path=path))  # full width, it has many nodes

    tree = brain.skill_tree()
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("🎯 Learn next")
        for c in brain.next_concepts(5):
            st.markdown(f"- **{c}** - {tree[c]['mastery']:.0%} ({tree[c]['status']})")
    with c2:
        st.subheader("🐞 Open misconceptions")
        mis = brain.misconceptions()
        if not mis:
            st.caption("None - the quiz maker writes them here when you answer wrong.")
        for m in mis:
            a, b = st.columns([5, 1])
            a.markdown(f"**{m['concept']}**: {m['text']}  \n<small>seen {m['count']}x · from {m['source']}</small>",
                       unsafe_allow_html=True)
            if b.button("fixed", key=f"fix_{m['id']}"):
                brain.resolve_misconception(m["id"], agent="student")
                st.rerun()

    st.subheader("📊 All concepts")
    st.dataframe(pd.DataFrame([{
        "Concept": c,
        "Status": STATUS_BADGE[v["status"]],
        "Mastery": round(100 * v["mastery"]),
        "Practice": round(100 * v["practice"]) if v["practice"] is not None else None,
        "Quiz answers": v["quiz_attempts"],
        "Needs first": ", ".join(CONCEPTS[c][0]) or "-",
    } for c, v in tree.items()]), hide_index=True, width="stretch", column_config={
        "Mastery": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d%%"),
        "Practice": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d%%"),
    })

    notes = brain.teacher_notes(limit=5)
    if notes:
        st.subheader("👩‍🏫 Teacher's notes (the tutor reuses these)")
        for n in notes:
            st.markdown(f"**{n['concept']}**: {n['note']}  \n<small>{n['at'].replace('T', ' ')}</small>",
                        unsafe_allow_html=True)

    log = brain.recent_log(10)
    if log:
        st.subheader("📓 Learning log")
        for e in log:
            st.caption(f"{e['at'].replace('T', ' ')} · **{e['agent']}** · {e['kind']} · "
                       f"{e['concept'] or ''} {('- ' + e['detail']) if e['detail'] else ''}")


if page.startswith("💬"):
    chat_page()
elif page.startswith("🌳"):
    skill_tree_page()
else:
    tracker_page()
