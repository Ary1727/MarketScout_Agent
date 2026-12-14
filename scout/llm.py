import json
import os
from typing import TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from . import config

T = TypeVar("T", bound=BaseModel)


class ConfigError(RuntimeError):
    pass


class StructuredOutputError(RuntimeError):
    pass


class LLM:
    def __init__(self, primary, fallback=None, method: str | None = None):
        self.primary = primary
        self.fallback = fallback
        self.method = method

    def _bind(self, model, schema):
        if self.method:
            return model.with_structured_output(schema, method=self.method)
        return model.with_structured_output(schema)

    def structured(self, schema: type[T], system: str, human: str) -> T:
        messages = [SystemMessage(content=system), HumanMessage(content=human)]
        errors = []
        attempts = [(self.primary, messages), (self.primary, None)]
        if self.fallback is not None:
            attempts.append((self.fallback, messages))
        for model, msgs in attempts:
            if msgs is None:
                hint = (
                    "Your previous reply did not match the required schema "
                    f"({errors[-1] if errors else 'unknown error'}). "
                    "Reply again using exactly the schema."
                )
                msgs = messages + [HumanMessage(content=hint)]
            try:
                result = self._bind(model, schema).invoke(msgs)
                if isinstance(result, dict):
                    result = schema.model_validate(result)
                if result is None:
                    raise ValueError("model returned no structured output")
                return result
            except Exception as exc:
                errors.append(str(exc)[:300])
        raise StructuredOutputError("; ".join(errors))

    def preflight(self) -> None:
        try:
            self.primary.invoke([HumanMessage(content="Reply with the single word OK.")])
        except Exception as exc:
            raise ConfigError(
                f"The LLM check call failed: {str(exc)[:300]}. "
                "Check the API key, the model name (LLM_MODEL) and your credit balance."
            ) from exc

    def tool_model(self, tools: list):
        return self.primary.bind_tools(tools)


def _build(model_name: str):
    from langchain.chat_models import init_chat_model

    kwargs = {} if config.provider_name() == "anthropic" else {"temperature": 0}
    return init_chat_model(model_name, model_provider=config.provider_name(), **kwargs)


def build_llm() -> LLM:
    provider = config.provider_name()
    key_var = config.KEY_VARS.get(provider)
    if key_var is None:
        raise ConfigError(
            f"Unknown LLM_PROVIDER '{config.PROVIDER}'. Use anthropic, openai or google."
        )
    if not os.getenv(key_var):
        raise ConfigError(f"{key_var} is not set. Copy .env.example to .env and add it.")
    primary_name, fallback_name = config.model_names()
    if not primary_name:
        raise ConfigError("Set LLM_MODEL in .env.")
    fallback = _build(fallback_name) if fallback_name else None
    method = "json_schema" if provider == "anthropic" else None
    return LLM(_build(primary_name), fallback, method)


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=str)
