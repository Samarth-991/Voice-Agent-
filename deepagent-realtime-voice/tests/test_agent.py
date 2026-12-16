"""DeepAgent responder: history conversion (always) and the live agent (opt-in).

Live tests: AGENT_TESTS=1 pytest tests/test_agent.py -s
(needs the configured LLM, e.g. `ollama serve` with llama3.1:8b, and internet for DuckDuckGo).
"""

import asyncio
import os
import time

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

from app.agent.responder import build_direct_prompt, items_to_messages, lookup_decision
from tests.test_realtime_protocol import Conn, assert_valid, user_text


def msg(role, part_type, text):
    key = "text" if part_type in ("input_text", "output_text") else "transcript"
    return {"type": "message", "role": role, "content": [{"type": part_type, key: text}]}


def test_items_become_agent_messages():
    items = [
        msg("user", "input_text", "Start the conversation."),
        msg("assistant", "output_audio", "Hi there!"),
        msg("user", "input_audio", "What's the weather in Paris?"),
        {"type": "mcp_call", "id": "item_1", "name": "web_search",
         "arguments": '{"query": "Paris weather"}', "output": "Sunny, 21C"},
        msg("assistant", "output_audio", "Let me look that up. It's sunny and 21 degrees."),
        # Skipped: an empty (unintelligible) user turn, a cancelled tool call, a
        # reply truncated to nothing by barge-in.
        msg("user", "input_audio", ""),
        {"type": "mcp_call", "id": "item_2", "name": "web_search", "arguments": "{}",
         "output": None},
        msg("assistant", "output_audio", ""),
    ]
    messages = items_to_messages(items)
    assert [type(m) for m in messages] == [HumanMessage, AIMessage, HumanMessage, AIMessage,
                                           ToolMessage, AIMessage]
    call = messages[3].tool_calls[0]
    assert (call["id"], call["name"], call["args"]) == ("item_1", "web_search", {"query": "Paris weather"})
    assert messages[4].tool_call_id == "item_1" and messages[4].content == "Sunny, 21C"


GREETING = "Start the conversation now with a brief, spontaneous greeting in character."


def test_hidden_greeting_prompt_is_left_out_of_the_agent_history():
    items = [msg("user", "input_text", GREETING), msg("assistant", "output_audio", "Hey there!"),
             msg("user", "input_audio", "Hi, how are you?")]
    messages = items_to_messages(items, GREETING)
    assert [(type(m), m.content) for m in messages] == [
        (AIMessage, "Hey there!"), (HumanMessage, "Hi, how are you?")]
    assert len(items_to_messages(items)) == 3  # no startup prompt configured: kept


@pytest.mark.parametrize("head, expected", [
    ("", None), ("LOO", None), (" **Look", None),
    ("LOOKUP", True), ("LOOKUP.", True), ("lookup", True), ("**LOOKUP**", True),
    ("Paris", False), ("I'm doing well", False), ("Looking", False), ("L.A. is", False),
])
def test_lookup_decision(head, expected):
    assert lookup_decision(head) is expected


def test_direct_prompt_mentions_the_document_only_while_one_is_attached():
    from tests.test_documents import long_document

    plain = build_direct_prompt("Be brief.", today="2026-12-16")
    assert "LOOKUP" in plain and plain.endswith("Be brief.") and "document" not in plain
    with_doc = build_direct_prompt("", today="2026-12-16", document=long_document())
    assert 'attached Word document "handbook"' in with_doc


class FakeLLM:
    """Streams a canned reply word by word and records what it was sent."""

    def __init__(self, reply):
        self.reply, self.calls = reply, []

    async def astream(self, messages):
        self.calls.append(messages)
        for i, word in enumerate(self.reply.split(" ")):
            yield AIMessageChunk(content=word if i == 0 else f" {word}")


class FakeAgent:
    def __init__(self):
        self.calls = []

    async def astream(self, inputs, **_):
        self.calls.append(inputs["messages"])
        tool_call = {"id": "call_1", "name": "web_search", "args": {"query": "nasa news"}}
        yield "updates", {"model": {"messages": [AIMessage("", tool_calls=[tool_call])]}}
        yield "updates", {"tools": {"messages": [ToolMessage("Artemis launched.",
                                                             tool_call_id="call_1")]}}
        yield "updates", {"model": {"messages": [AIMessage("Artemis launched today.")]}}


def fake_responder(monkeypatch, reply):
    from app import config
    from app.agent.responder import DeepAgentResponder

    monkeypatch.setattr(config, "STARTUP_GREETING", GREETING)
    monkeypatch.setattr(config, "AGENT_MODE", "lite")
    responder = DeepAgentResponder.__new__(DeepAgentResponder)
    responder._llm, agent = FakeLLM(reply), FakeAgent()
    responder._agent_for = lambda instructions, document=None: agent
    return responder, agent


async def run(responder, items, document=None):
    from app.pipeline.base import ToolCall, TurnContext

    text, tools = "", []
    async for out in responder.respond(TurnContext("", "alloy", "en", items, document=document)):
        if isinstance(out, ToolCall):
            tools.append((out.name, out.output))
        else:
            text += out
    return text.strip(), tools


def test_greeting_turn_is_answered_without_tools(monkeypatch):
    responder, agent = fake_responder(monkeypatch, "Hello there, what's on your mind?")
    text, tools = asyncio.run(run(responder, [msg("user", "input_text", GREETING)]))
    assert text == "Hello there, what's on your mind?" and tools == [] and agent.calls == []
    system, *rest = responder._llm.calls[0]
    assert "web_search" not in system.content and "LOOKUP" not in system.content
    assert [m.content for m in rest] == [GREETING]


def test_small_talk_is_answered_directly_without_the_agent(monkeypatch):
    responder, agent = fake_responder(monkeypatch, "I'm doing well, thanks for asking!")
    items = [msg("user", "input_text", GREETING), msg("assistant", "output_audio", "Hi!"),
             msg("user", "input_audio", "Hi, how are you?")]
    text, tools = asyncio.run(run(responder, items))
    assert text == "I'm doing well, thanks for asking!" and tools == [] and agent.calls == []
    system, *history = responder._llm.calls[0]
    assert "LOOKUP" in system.content
    assert [m.content for m in history] == ["Hi!", "Hi, how are you?"]  # no hidden prompt


def test_lookup_hands_the_turn_to_the_tool_agent(monkeypatch):
    responder, agent = fake_responder(monkeypatch, "LOOKUP")
    question = [msg("user", "input_audio", "What's the latest NASA news?")]
    text, tools = asyncio.run(run(responder, question))
    assert "LOOKUP" not in text and text.endswith("Artemis launched today.")
    assert text.startswith("Let me look that up.")
    assert [name for name, _ in tools] == ["web_search", "web_search"]  # started, finished
    assert [m.content for m in agent.calls[0]] == ["What's the latest NASA news?"]


def test_full_mode_skips_the_direct_answer(monkeypatch):
    from app import config

    responder, agent = fake_responder(monkeypatch, "Paris.")
    monkeypatch.setattr(config, "AGENT_MODE", "full")
    text, _ = asyncio.run(run(responder, [msg("user", "input_audio", "Capital of France?")]))
    assert responder._llm.calls == [] and len(agent.calls) == 1
    assert text.endswith("Artemis launched today.")


@pytest.mark.skipif(os.environ.get("AGENT_TESTS") != "1",
                    reason="set AGENT_TESTS=1 to call Azure OpenAI and DuckDuckGo")
def test_live_agent_searches_and_answers():
    from app.agent.responder import DeepAgentResponder
    from app.server import app

    with TestClient(app) as client:
        client.app.state.pipeline.responder = DeepAgentResponder()
        with client.websocket_connect("/v1/realtime") as ws:
            conn = Conn(ws)
            conn.until("session.created")
            for question, expect_tool in (("Hi! How are you?", False),
                                          ("What is the latest news about NASA today?", True)):
                started = time.monotonic()
                user_text(conn, question)
                conn.send({"type": "response.create"})
                events = conn.until("response.done")
                response = events[-1]["response"]
                tools = [o for o in response["output"] if o["type"] == "mcp_call"]
                reply = response["output"][0]["content"][0]["transcript"]
                print(f"\n{question!r} -> {time.monotonic() - started:.1f}s, "
                      f"tools={[t['arguments'] for t in tools]}\n  {reply}")
                assert response["status"] == "completed" and reply
                assert bool(tools) == expect_tool
                if expect_tool:
                    assert {t["name"] for t in tools} & {"web_search", "fetch_page", "task"}
                    assert all(t["output"] for t in tools)
            assert_valid(conn.events)


@pytest.mark.skipif(os.environ.get("AGENT_TESTS") != "1",
                    reason="set AGENT_TESTS=1 to run the live agent")
def test_live_agent_answers_from_the_attached_document_and_about_anything_else(monkeypatch):
    from app import documents
    from app.agent.responder import DeepAgentResponder
    from app.server import app
    from tests.doc_fixtures import make_pdf
    from tests.test_documents import CODENAME_LINES, fake_to_markdown

    try:
        import markitdown  # noqa: F401
    except ImportError:
        monkeypatch.setattr(documents, "to_markdown", fake_to_markdown)

    with TestClient(app) as client:
        client.app.state.pipeline.responder = DeepAgentResponder()
        client.get("/")
        with client.websocket_connect("/v1/realtime") as ws:
            conn = Conn(ws)
            conn.until("session.created")
            res = client.post("/api/document", params={"name": "atlas_status.pdf"},
                              content=make_pdf(CODENAME_LINES))
            assert res.status_code == 200, res.text
            conn.until("response.done")  # the "document is ready" announcement

            for question, expect_doc, expect_word in (
                ("What is the project codename in my document?", True, "bluebird"),
                ("What is the capital of France?", False, "paris"),
            ):
                started = time.monotonic()
                user_text(conn, question)
                conn.send({"type": "response.create"})
                response = conn.until("response.done")[-1]["response"]
                tools = [o["name"] for o in response["output"] if o["type"] == "mcp_call"]
                reply = response["output"][0]["content"][0]["transcript"]
                print(f"\n{question!r} -> {time.monotonic() - started:.1f}s, tools={tools}\n  {reply}")
                assert response["status"] == "completed"
                assert ("read_document" in tools) == expect_doc
                assert expect_word in reply.lower()
            assert_valid(conn.events)
