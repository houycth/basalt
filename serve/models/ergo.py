"""The Ergo dialect: the model's Jinja chat template, `<ctrl1>` reasoning `<ctrl2>`, and JSON calls in `<ctrl3>..<ctrl4>`.

A turn is `Label<ctrl0>...<ctrl100>`; the assistant's is `<ctrl1>{reasoning}<ctrl2>{answer}` then its calls, each
`<ctrl3>{"name":NAME,"arguments":{...}}<ctrl4>`. The template writes the tools at the end of the first system turn and
a tool result as a `CodeExecutor` turn; its generation prompt opens the reasoning (`Assistant<ctrl0><ctrl1>`) and,
with thinking off, closes it at once (`<ctrl1><ctrl2>`). The turn ends at `<ctrl100>`, the text at `<eos>`.
"""
from __future__ import annotations

import json

from serve import frontend
from serve.frontend import Event
from serve.models import Dialect

THINK_CLOSE = "<ctrl2>"
CALL_OPEN = "<ctrl3>"
CALL_CLOSE = "<ctrl4>"
TURN_END = "<ctrl100>"
EOS = "<eos>"
ARGS_KEY = "arguments"


class ErgoParser:
    """The model's text after the generation prompt. `state` is "reasoning", "content" or "call" (a call's JSON); text
    is held back while it may still be the start of a marker. Without tools in the request a call marker is text."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        self.state = "reasoning" if thinking else "content"
        self.buf = ""
        self.calls = bool(tools)
        self.stream_tools = stream_tools
        self.call: frontend.JsonCall | None = None

    def _text(self, out: list, kind: str, marker: str) -> bool:
        """Text up to `marker`; True when the marker came (and was taken)."""
        at = self.buf.find(marker)
        if at >= 0:
            if at:
                out.append(Event(kind, self.buf[:at]))
            self.buf = self.buf[at + len(marker):]
            return True
        keep = frontend.hold_back(self.buf, (marker,))
        if len(self.buf) > keep:
            out.append(Event(kind, self.buf[:len(self.buf) - keep]))
            self.buf = self.buf[len(self.buf) - keep:]
        return False

    def _reasoning(self, out: list) -> bool:
        if not self._text(out, "reasoning", THINK_CLOSE):
            return False
        self.state = "content"
        return True

    def _content(self, out: list) -> bool:
        if not self.calls:
            if self.buf:
                out.append(Event("content", self.buf))
                self.buf = ""
            return False
        if not self._text(out, "content", CALL_OPEN):
            return False
        self.call = frontend.JsonCall("", ARGS_KEY, self.stream_tools)
        self.state = "call"
        return True

    def _call(self, out: list) -> bool:
        end = self.buf.find(CALL_CLOSE)
        keep = 0 if end >= 0 else frontend.hold_back(self.buf, (CALL_CLOSE,))
        take = self.buf[:end] if end >= 0 else self.buf[:len(self.buf) - keep]
        self.buf = self.buf[end + len(CALL_CLOSE):] if end >= 0 else self.buf[len(self.buf) - keep:]
        self.call.add(take, out)
        if end < 0:
            return False
        if not self.call.end(out):      # a marker whose JSON names no function: text
            out.append(Event("content", CALL_OPEN + self.call.raw + CALL_CLOSE))
        self.call, self.state = None, "content"
        return True

    def feed(self, delta: str) -> list[Event]:
        self.buf += delta
        out: list[Event] = []
        step = {"reasoning": self._reasoning, "content": self._content, "call": self._call}
        while step[self.state](out):
            pass
        return out

    def finish(self) -> list[Event]:
        """End of generation: what is held is text; a call cut off mid-way is a call when its JSON is whole, else its
        streamed arguments stay open (see frontend.JsonCall.cut_off)."""
        out: list[Event] = []
        if self.state == "call":
            if not self.call.cut_off(out):
                out.append(Event("content", CALL_OPEN + self.call.raw + self.buf))
            self.call = None
        elif self.buf:
            out.append(Event(self.state, self.buf))
        self.buf = ""
        return out


class _Renderer:
    """The pack's template, given each tool as the `{"type": "function", "function": ...}` object it reads."""

    def __init__(self, source: str):
        self.inner = frontend.ChatTemplate(source)
        self.source = source

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        wrapped = [t if "function" in t else {"type": "function", "function": t} for t in tools] if tools else tools
        return self.inner.render(messages, tools=wrapped, add_generation_prompt=add_generation_prompt, **kwargs)


class Ergo(Dialect):
    name = "ergo"
    stop_texts = (TURN_END, EOS)
    reasoning_close = THINK_CLOSE
    call_newlines = 0                   # the template writes the answer and the calls with nothing between
    image_pad = ""                      # text only: the template refuses any other content
    image_start = ""
    # chat_template.jinja: tools and several calls per turn, system messages, every assistant message's
    # reasoning_content kept; no effort level (thinking is on or off)
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": False,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def template_kwargs(self, kwargs):
        out = dict(kwargs)
        out.pop("preserve_reasoning", None)    # the template keeps every message's reasoning_content
        return out

    def template(self, source):
        return _Renderer(source)

    def parser(self, thinking, tools, stream_tools=True):
        return ErgoParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def forced_opening(self, name):
        if name is None:
            return CALL_OPEN
        return CALL_OPEN + '{"name":' + json.dumps(name, ensure_ascii=False) + ',"' + ARGS_KEY + '":'
