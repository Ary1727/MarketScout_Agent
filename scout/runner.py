from dataclasses import dataclass, field

from langgraph.types import Command

from .graph import new_thread


@dataclass
class Step:
    status: str
    interrupt: dict | None = None
    values: dict = field(default_factory=dict)


class ScoutRun:
    def __init__(self, graph, config: dict | None = None):
        self.graph = graph
        self.config = config or new_thread()

    @staticmethod
    def _step(result: dict) -> Step:
        pending = result.get("__interrupt__")
        if pending:
            return Step("interrupt", pending[0].value, result)
        return Step("done", None, result)

    def start(self, raw_request: dict) -> Step:
        return self._step(self.graph.invoke({"raw_request": raw_request}, self.config))

    def resume(self, value) -> Step:
        return self._step(self.graph.invoke(Command(resume=value), self.config))
