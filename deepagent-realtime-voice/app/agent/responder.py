"""DeepAgent responder: a LangChain Deep Agent on Ollama or Azure OpenAI.

Tools: ``web_search`` (DuckDuckGo) and ``fetch_page`` for quick lookups,
``read_document`` while the user has a document attached; in
``AGENT_MODE=full`` also ``write_todos`` for planning multi-step requests and
a ``researcher`` subagent (via the ``task`` tool) for in-depth research. A harness profile
hides the virtual-filesystem tools and the general-purpose subagent, which a
voice conversation doesn't need.

Replies stream token by token (the session speaks them sentence by sentence);
tool calls are reported as ``ToolCall`` events. Memory is the realtime
conversation itself: each turn replays the session's items (what the user
actually heard after barge-in, plus earlier tool calls/results).
"""

import json
import logging
import re
from contextlib import aclosing
from datetime import date
from typing import Any, AsyncIterator

from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from langchain.agents.middleware import TodoListMiddleware
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from app import config
from app.agent.llm import build_llm
from app.agent.tools import fetch_page, make_read_document, web_search
from app.documents import Document
from app.pipeline.base import ToolCall, TurnContext
from app.realtime.memory import is_startup_prompt

logger = logging.getLogger("deepagent.agent")

VOICE_STYLE = """You are a helpful voice assistant. Everything you write is spoken aloud by a text-to-speech engine.
- Answer in one to three short, natural, conversational sentences unless the user asks for detail.
- Write plain spoken sentences only: no markdown, lists, headings, emojis, code, or URLs."""

VOICE_PROMPT = VOICE_STYLE + """
- Answer from your own knowledge whenever you can. Greetings, small talk, questions about you, opinions, advice, and well-known facts (geography, history, science, definitions, math, how things work) need no search.
- Use web_search only for things that change or that you don't know: news, weather, prices, scores, schedules, recent events, or specific details you're unsure of. If the snippets don't contain the actual answer, read the most promising result with fetch_page.
- Never mention tools, searching, or whether you need them; just answer.
{research_rule}{document_rule}- When you use web results, give the answer directly; mention the source only if it matters.
- Today's date is {today}."""

# The opening greeting is answered without tools: small models otherwise search for
# the hidden instruction's own wording ("brief spontaneous greeting").
GREETING_PROMPT = VOICE_STYLE + "\n- Today's date is {today}."

# Lite mode asks the model without tools first: small models (llama3.1:8b) call a
# tool on almost every turn once tools are bound, even for "what's the capital of France".
LOOKUP_WORD = "LOOKUP"
DIRECT_PROMPT = VOICE_STYLE + """
- You can't browse the web{document_clause} yourself. If answering needs live or recent information (news, weather, prices, scores, schedules, recent events), a specific fact you don't know{document_need}, reply with only the word """ + LOOKUP_WORD + """ and nothing else; it will be looked up for you.
- Otherwise answer right away from your own knowledge. Greetings, small talk, questions about you, opinions, advice, jokes, and well-known facts (geography, history, science, definitions, math, how things work) never need a lookup.
- Today's date is {today}."""
DIRECT_DOCUMENT_CLAUSE = " or read the user's attached document"
DIRECT_DOCUMENT_NEED = ", or anything about the attached {label} document \"{title}\""

# Only while a document is attached; the conversation itself stays open-ended.
DOCUMENT_RULE = (
    "- The user attached a {label} document, \"{title}\". For any question about it, call "
    "read_document with the topic you need (an empty query reads the beginning) and answer from "
    "what it returns; if the document doesn't cover it, say so. The user can still ask about "
    "anything else: answer those questions as usual, without the document.\n"
)

RESEARCH_RULE = (
    "- If answering needs more than two searches or pages (comparisons, multi-part questions, "
    "in-depth topics), delegate to the researcher subagent with the task tool instead of "
    "searching yourself, then summarize its findings briefly.\n"
)
# Small models over-use tools and sometimes write a call out as text instead of making it.
LITE_RULES = (
    "- Use at most two tool calls per answer. If a search finds nothing useful, say so briefly "
    "instead of searching again.\n"
    "- Call tools only through the tool-calling interface; never write a tool call, JSON, or a "
    "function name in your reply.\n"
)

PLANNING_PROMPT = (
    "You have a write_todos tool for planning. Use it only for genuinely multi-step requests "
    "(three or more distinct steps), never for simple questions, and keep it updated as you work."
)

RESEARCHER = {
    "name": "researcher",
    "description": (
        "Researches a question that needs several web searches or reading multiple pages "
        "(comparisons, multi-part questions, in-depth topics) and returns a concise factual "
        "summary. Not for simple lookups."
    ),
    "system_prompt": (
        "You are an efficient web researcher working for a voice assistant, so speed matters. "
        "Use web_search to find sources and fetch_page to read the most relevant ones, running "
        "independent searches in parallel. Use at most four tool calls in total, then stop. "
        "Reply with a concise plain-text summary (under 120 words) of the facts that answer the "
        "question, including key numbers and dates."
    ),
}

FILESYSTEM_TOOLS = frozenset({"ls", "read_file", "write_file", "edit_file", "delete", "glob",
                              "grep", "execute"})
VOICE_PROFILE = HarnessProfile(
    excluded_tools=FILESYSTEM_TOOLS,
    general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
)

# Spoken right away when the agent starts a tool call without saying anything itself.
ACKS = {
    "web_search": "Let me look that up.",
    "fetch_page": "Let me check that page.",
    "read_document": "Let me check the document.",
    "task": "Let me research that, it may take a moment.",
    "write_todos": "Let me plan that out.",
}
DEFAULT_ACK = "One moment."
MAX_TOOL_OUTPUT_CHARS = 4000


def _profile_key(llm) -> str:
    # deepagents resolves profiles by the model's provider (and identifier, if any).
    from deepagents._models import get_model_identifier, get_model_provider

    provider, identifier = get_model_provider(llm), get_model_identifier(llm)
    return f"{provider}:{identifier}" if identifier else provider


def _text(message: BaseMessage) -> str:
    return str(message.text or "")


def build_prompt(instructions: str, *, lite: bool, today: str,
                 document: Document | None = None) -> str:
    prompt = VOICE_PROMPT.format(
        today=today, research_rule=LITE_RULES if lite else RESEARCH_RULE,
        document_rule=DOCUMENT_RULE.format(label=document.label, title=document.title)
        if document else "")
    return f"{prompt}\n\n{instructions}" if instructions else prompt


def build_direct_prompt(instructions: str, *, today: str, document: Document | None = None) -> str:
    prompt = DIRECT_PROMPT.format(
        today=today,
        document_clause=DIRECT_DOCUMENT_CLAUSE if document else "",
        document_need=DIRECT_DOCUMENT_NEED.format(label=document.label, title=document.title)
        if document else "")
    return f"{prompt}\n\n{instructions}" if instructions else prompt


def lookup_decision(head: str) -> bool | None:
    """Start of a tool-free reply -> True (it asked for a lookup), False (it's an
    answer), or None (too short to tell yet)."""
    word = re.sub(r"^\W+", "", head).upper()
    if word.startswith(LOOKUP_WORD):
        return True
    return None if LOOKUP_WORD.startswith(word) else False


def agent_tools(document: Document | None = None) -> list:
    tools = [web_search, fetch_page]
    return tools + [make_read_document(document)] if document else tools


def items_to_messages(items: list[dict], startup_prompt: str = "") -> list[BaseMessage]:
    """Realtime conversation items -> LangChain messages for the agent. The hidden
    startup-greeting prompt is dropped: left in the history, it reads as a request."""
    messages: list[BaseMessage] = []
    for item in items:
        kind = item.get("type")
        if is_startup_prompt(item, startup_prompt):
            continue
        if kind == "message":
            text = " ".join(
                (part.get("text") or part.get("transcript") or "").strip()
                for part in item.get("content") or []
            ).strip()
            if not text:
                continue
            if item.get("role") == "user":
                messages.append(HumanMessage(text))
            elif item.get("role") == "assistant":
                messages.append(AIMessage(text))
        elif kind == "mcp_call" and item.get("output") is not None:
            try:
                args = json.loads(item.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            messages.append(AIMessage("", tool_calls=[
                {"id": item["id"], "name": item.get("name") or "tool", "args": args}]))
            messages.append(ToolMessage(item["output"], tool_call_id=item["id"]))
    return messages


class DeepAgentResponder:
    def __init__(self) -> None:
        self._llm = build_llm()
        register_harness_profile(_profile_key(self._llm), VOICE_PROFILE)
        self._agent_key = ""
        self._agent_document: Document | None = None
        self._agent: Any = None

    def _agent_for(self, instructions: str, document: Document | None = None):
        today = date.today().isoformat()
        key = f"{today}\n{instructions}"
        if key != self._agent_key or document is not self._agent_document:
            lite = config.AGENT_MODE == "lite"
            prompt = build_prompt(instructions, lite=lite, today=today, document=document)
            tools = agent_tools(document)
            self._agent = create_deep_agent(
                model=self._llm, tools=tools, system_prompt=prompt,
                subagents=[] if lite else [{**RESEARCHER, "tools": agent_tools()}],
                # deepagents 0.7 no longer adds planning by default.
                middleware=[] if lite else [TodoListMiddleware(system_prompt=PLANNING_PROMPT)],
            )
            self._agent_key, self._agent_document = key, document
        return self._agent

    async def _greet(self, turn: TurnContext) -> AsyncIterator[str]:
        prompt = GREETING_PROMPT.format(today=date.today().isoformat())
        if turn.instructions:
            prompt = f"{prompt}\n\n{turn.instructions}"
        # Earlier spoken turns (remembered conversation) only; no tool traffic.
        history = [m for m in items_to_messages(turn.items, config.STARTUP_GREETING)
                   if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and not m.tool_calls)]
        messages = [SystemMessage(prompt), *history, HumanMessage(config.STARTUP_GREETING)]
        async for chunk in self._llm.astream(messages):
            text = _text(chunk)
            if text:
                yield text

    async def _answer_directly(self, turn: TurnContext,
                               messages: list[BaseMessage]) -> AsyncIterator[str | None]:
        """Stream a tool-free answer, or yield ``None`` once if the model asks for a lookup."""
        prompt = build_direct_prompt(turn.instructions, today=date.today().isoformat(),
                                     document=turn.document)
        head, decided = "", None
        async with aclosing(self._llm.astream([SystemMessage(prompt), *messages])) as stream:
            async for chunk in stream:
                text = _text(chunk)
                if not text:
                    continue
                if decided is False:
                    yield text
                    continue
                head += text
                decided = lookup_decision(head)
                if decided:
                    break
                if decided is False:
                    yield head
        if decided is not False:  # asked for a lookup, or said nothing usable
            logger.info("Direct answer deferred to the agent (%r)", head.strip()[:40])
            yield None

    async def respond(self, turn: TurnContext) -> AsyncIterator[str | ToolCall]:
        if turn.items and is_startup_prompt(turn.items[-1], config.STARTUP_GREETING):
            async for text in self._greet(turn):
                yield text
            return
        messages = items_to_messages(turn.items, config.STARTUP_GREETING)
        if not messages:
            return
        if config.AGENT_MODE == "lite":
            lookup = False
            async for text in self._answer_directly(turn, messages):
                if text is None:
                    lookup = True
                    break
                yield text
            if not lookup:
                return
        agent = self._agent_for(turn.instructions, turn.document)
        spoke = False          # anything said this turn (suppresses the canned ack)
        streamed_step = False  # text streamed for the current model step
        calls: dict[str, ToolCall] = {}
        stream = agent.astream({"messages": messages}, stream_mode=["messages", "updates"],
                               config={"recursion_limit": config.AGENT_RECURSION_LIMIT})
        async for mode, payload in stream:
            if mode == "messages":
                chunk, meta = payload
                # Main agent's model tokens only (LangGraph already drops subagent
                # tokens without subgraphs=True; the node check is belt and braces).
                if meta.get("langgraph_node") != "model" or not isinstance(chunk, AIMessageChunk):
                    continue
                text = _text(chunk)
                if text:
                    spoke = streamed_step = True
                    yield text
                continue

            for node, data in payload.items():
                if node not in ("model", "tools") or not isinstance(data, dict):
                    continue
                out = data.get("messages") or []
                for message in out if isinstance(out, list) else [out]:
                    if isinstance(message, AIMessage):
                        text = _text(message).strip()
                        if text and not streamed_step:  # model didn't stream: speak it whole
                            spoke = True
                            yield text
                        streamed_step = False
                        yield " "  # keep sentences from separate steps apart
                        if message.tool_calls and not spoke:
                            spoke = True
                            yield ACKS.get(message.tool_calls[0]["name"], DEFAULT_ACK) + " "
                        for tc in message.tool_calls:
                            call = ToolCall(tc["id"], tc["name"], json.dumps(tc.get("args") or {}))
                            calls[call.call_id] = call
                            logger.info("Tool call %s(%s)", call.name, call.arguments[:200])
                            yield call
                    elif isinstance(message, ToolMessage):
                        started = calls.get(message.tool_call_id) or ToolCall(
                            message.tool_call_id, message.name or "tool", "{}")
                        output = _text(message).strip()[:MAX_TOOL_OUTPUT_CHARS]
                        yield ToolCall(started.call_id, started.name, started.arguments,
                                       output=output,
                                       error=output if message.status == "error" else None)
