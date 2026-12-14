import pytest
from streamlit.testing.v1 import AppTest

import scout.graph as scout_graph
from conftest import FakeClient, FakeLLM
from scout.graph import build_graph
from scout.jobs import make_search_tool


@pytest.fixture
def patched(monkeypatch):
    llm = FakeLLM()
    monkeypatch.setattr(
        scout_graph,
        "make_graph",
        lambda require_plan_approval=False, checkpointer=None: build_graph(
            llm, make_search_tool(FakeClient()), require_plan_approval=require_plan_approval
        ),
    )
    import streamlit as st

    st.cache_resource.clear()
    return llm


def test_ui_clear_request_to_brief(patched):
    at = AppTest.from_file("../app.py", default_timeout=30).run()
    at.text_input[0].set_value("Data Analyst")
    at.text_input[1].set_value("Bangalore")
    at.button[0].click().run()
    assert not at.exception
    assert any("Talent market brief" in m.value for m in at.markdown)


def test_ui_pause_and_resume(patched):
    at = AppTest.from_file("../app.py", default_timeout=30).run()
    at.text_input[0].set_value("Engineer")
    at.text_input[1].set_value("Texas")
    at.button[0].click().run()
    assert any("A few quick questions" in s.value for s in at.subheader)
    at.text_input[0].set_value("software")
    at.text_input[1].set_value("Austin")
    at.button[0].click().run()
    assert not at.exception
    assert any("Talent market brief" in m.value for m in at.markdown)
