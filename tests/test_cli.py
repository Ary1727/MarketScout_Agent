import json

import scout.cli as cli
from conftest import FakeClient, FakeLLM
from scout.graph import build_graph
from scout.jobs import make_search_tool


def test_cli_scripted_answers_write_sample_files(monkeypatch, tmp_path, capsys):
    llm = FakeLLM()
    monkeypatch.setattr(
        cli,
        "make_graph",
        lambda require_plan_approval=False: build_graph(
            llm, make_search_tool(FakeClient()), require_plan_approval=require_plan_approval
        ),
    )
    out = tmp_path / "run"
    code = cli.main(
        ["--role", "Engineer", "--location", "Texas", "--answer", "software", "--answer", "Austin", "--out", str(out)]
    )
    assert code == 0
    brief = json.loads((out / "brief.json").read_text())
    assert brief["status"] == "ok"
    asked = json.loads((out / "questions.json").read_text())
    assert len(asked["pauses"]) == 1 and len(asked["answers"]) == 2
    assert "Talent market brief" in (out / "brief.md").read_text()


def test_cli_reports_missing_keys_cleanly(monkeypatch, capsys):
    from scout.llm import ConfigError

    def boom(require_plan_approval=False):
        raise ConfigError("ANTHROPIC_API_KEY is not set.")

    monkeypatch.setattr(cli, "make_graph", boom)
    assert cli.main(["--role", "a", "--location", "b"]) == 2
    assert "Setup problem" in capsys.readouterr().err
