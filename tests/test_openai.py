"""OpenAI adapter: real SDK, mocked HTTP."""

import json

import httpx
import openai
import pytest

from agent.config import Settings
from agent.llm_openai import OpenAILLM, ToolUseBlock, TextBlock, to_openai_messages
from agent.loop import run_agent
from agent.providers import make_llm, resolve_provider
from agent.review import REVIEW_SCHEMA


def completion(content=None, tool_calls=None, finish="stop"):
    return {
        "id": "c1", "object": "chat.completion", "created": 0, "model": "gpt-5",
        "choices": [{"index": 0, "finish_reason": finish,
                     "message": {"role": "assistant", "content": content, "tool_calls": tool_calls}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
                  "prompt_tokens_details": {"cached_tokens": 64}},
    }


def call(id, name, **args):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


class FakeOpenAI:
    def __init__(self, replies):
        self.replies = list(replies)
        self.bodies = []

    def handler(self, request):
        self.bodies.append(json.loads(request.content))
        return httpx.Response(200, json=self.replies.pop(0))

    def client(self):
        return openai.OpenAI(api_key="x", max_retries=0,
                             http_client=httpx.Client(transport=httpx.MockTransport(self.handler)))


def openai_settings():
    s = Settings(provider="openai")
    s.model = "gpt-5"
    return s


def test_history_translation():
    history = [
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": [TextBlock("looking"), ToolUseBlock("t1", "bash", {"command": "ls"})]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "a.py", "is_error": False}]},
        {"role": "user", "content": "keep going"},
    ]
    out = to_openai_messages("sys", history)
    assert [m["role"] for m in out] == ["system", "user", "assistant", "tool", "user"]
    assert out[2]["tool_calls"][0]["function"] == {"name": "bash", "arguments": '{"command": "ls"}'}
    assert out[3] == {"role": "tool", "tool_call_id": "t1", "content": "a.py"}


def test_full_agent_run_through_openai(sandbox, repo):
    fake = FakeOpenAI([
        completion(content="Fixing g.", finish="tool_calls", tool_calls=[
            call("c0", "define_success", acceptance_criteria=["g() returns 2"], assumptions=[]),
            call("c1", "str_replace", path="pkg/mod.py", old_str="def g():\n    return 1", new_str="def g():\n    return 2")]),
        completion(finish="tool_calls", tool_calls=[
            call("c2", "submit", summary="g returned 1", verification="ran it", tests=["tests/test_x.py"])]),
    ])
    llm = OpenAILLM(openai_settings(), client=fake.client())
    result = run_agent("make g return 2", sandbox, llm, openai_settings())

    assert result.status == "submitted"
    assert "return 2" in (repo / "pkg/mod.py").read_text(encoding="utf-8")
    first, second = fake.bodies
    assert first["model"] == "gpt-5" and first["reasoning_effort"] == "high"
    assert {t["function"]["name"] for t in first["tools"]} >= {"bash", "submit"}
    # The tool result went back as a "tool" message tied to the call id.
    assert second["messages"][-1] == {"role": "tool", "tool_call_id": "c1", "content": "Edited pkg/mod.py."}
    assert llm.usage.input_tokens == 200 and llm.usage.cache_read_input_tokens == 128


def test_bad_tool_json_becomes_a_recoverable_error(sandbox):
    bad = {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{not json"}}
    fake = FakeOpenAI([
        completion(finish="tool_calls", tool_calls=[bad]),
        completion(finish="tool_calls", tool_calls=[
            call("c1", "define_success", acceptance_criteria=["x"], assumptions=[]),
            call("c2", "submit", summary="s", verification="v", tests=["tests/test_x.py"])]),
    ])
    run_agent("x", sandbox, OpenAILLM(openai_settings(), client=fake.client()), openai_settings())
    assert "Error" in fake.bodies[1]["messages"][-1]["content"]


def test_structured_review_call():
    fake = FakeOpenAI([completion(content='{"verdict": "approve", "problems": []}')])
    out = OpenAILLM(openai_settings(), client=fake.client()).structured("sys", "review", REVIEW_SCHEMA)
    assert out == {"verdict": "approve", "problems": []}
    fmt = fake.bodies[0]["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True


def test_non_reasoning_model_gets_no_reasoning_effort():
    fake = FakeOpenAI([completion(content="hi")])
    s = openai_settings()
    s.model = "gpt-4.1"
    OpenAILLM(s, client=fake.client()).step("sys", [], [{"role": "user", "content": "hi"}])
    assert "reasoning_effort" not in fake.bodies[0]


def test_provider_resolution(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert resolve_provider(None) == "openai"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant")
    assert resolve_provider(None) == "anthropic"
    assert resolve_provider("openai") == "openai"
    with pytest.raises(ValueError):
        resolve_provider("gemini")


def test_make_llm_swaps_in_openai_default_model(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    s = Settings(provider="openai")
    llm = make_llm(s)
    assert isinstance(llm, OpenAILLM) and s.model == "gpt-5"
    monkeypatch.setenv("OPENAI_MODEL", "gpt-5-mini")
    s2 = Settings(provider="openai")
    make_llm(s2)
    assert s2.model == "gpt-5-mini"
