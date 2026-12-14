import json

import streamlit as st

import scout.graph as scout_graph
from scout.jobs import JobsAPIError
from scout.llm import ConfigError
from scout.runner import ScoutRun

st.set_page_config(page_title="Talent Market Scout", layout="wide")


@st.cache_resource
def get_graph(approve: bool):
    return scout_graph.make_graph(require_plan_approval=approve)


def reset():
    for key in ("stage", "run", "step", "asked"):
        st.session_state.pop(key, None)


def advance(step):
    st.session_state["step"] = step
    st.session_state["stage"] = "pause" if step.status == "interrupt" else "done"
    if step.status == "interrupt":
        st.session_state.setdefault("asked", []).append(step.interrupt)


def guarded(fn):
    try:
        with st.spinner("Working on it. Fetching and analysing postings can take a minute."):
            return fn()
    except (ConfigError, JobsAPIError) as exc:
        st.error(f"Setup problem: {exc}")
    except Exception as exc:
        st.error(f"The run failed: {str(exc)[:300]}")
    return None


st.title("Talent Market Scout")
st.caption("Turns a hiring request into an evidence-backed market brief using live job postings.")

stage = st.session_state.get("stage", "form")

if stage == "form":
    approve = st.sidebar.checkbox("Let me review the search plan before fetching", value=False)
    with st.form("request"):
        role = st.text_input("Role", placeholder="Data Analyst")
        location = st.text_input("Location", placeholder="Bangalore")
        col1, col2, col3 = st.columns(3)
        seniority = col1.text_input("Seniority (optional)")
        work_mode = col2.selectbox("Work mode (optional)", ["", "remote", "onsite", "hybrid"])
        currency = col3.text_input("Currency (optional)", placeholder="INR")
        notes = st.text_area("Anything else (optional)")
        go = st.form_submit_button("Build market brief")
    if go:
        if not role.strip() or not location.strip():
            st.warning("Role and location are both needed.")
        else:
            raw = {
                "role": role,
                "location": location,
                "seniority": seniority or None,
                "work_mode": work_mode or None,
                "currency": currency or None,
                "notes": notes or None,
            }

            def start():
                run = ScoutRun(get_graph(approve))
                st.session_state["run"] = run
                return run.start(raw)

            step = guarded(start)
            if step is not None:
                advance(step)
                st.rerun()

elif stage == "pause":
    step = st.session_state["step"]
    payload = step.interrupt
    if payload["type"] == "clarify":
        st.subheader("A few quick questions")
        with st.form("clarify"):
            answers = {q: st.text_input(q, key=f"q-{i}-{payload['round']}") for i, q in enumerate(payload["questions"])}
            sent = st.form_submit_button("Continue")
        if sent:
            nxt = guarded(lambda: st.session_state["run"].resume(answers))
            if nxt is not None:
                advance(nxt)
                st.rerun()
    else:
        plan = payload["plan"]
        st.subheader("Review the search plan")
        with st.form("plan"):
            titles = st.text_area("Title variants (one per line)", "\n".join(plan["title_variants"]))
            location = st.text_input("Location", plan["location"])
            days = st.number_input("Postings from the last N days", 1, 180, int(plan["max_days_old"]))
            sent = st.form_submit_button("Approve and search")
        if sent:
            edits = {
                "title_variants": [t.strip() for t in titles.splitlines() if t.strip()],
                "location": location,
                "max_days_old": int(days),
            }
            nxt = guarded(lambda: st.session_state["run"].resume({"plan": edits}))
            if nxt is not None:
                advance(nxt)
                st.rerun()

else:
    values = st.session_state["step"].values
    st.markdown(values["brief_markdown"])
    c1, c2, c3 = st.columns(3)
    c1.download_button("Download brief.json", json.dumps(values["brief"], indent=2), "brief.json", "application/json")
    c2.download_button("Download brief.md", values["brief_markdown"], "brief.md", "text/markdown")
    if c3.button("New request"):
        reset()
        st.rerun()
