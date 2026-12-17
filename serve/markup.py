"""Tool-call markup in the answer that never became a call: detected, reported, and written once more.

A reply can end in `<tool_call>` markup the parser read as text: a name that is no tool, a block cut off, or a block
inside a code fence the reply left open.  The client then gets markup where it expected a call, and an agent loop stops
there.  The hold below keeps the answer's text from such an opener until the reply shows whether it was a call, so the
reply's end can be written again in place of it (`tool_retry_note`), and the tail is named in the request's done line
when it cannot be.
"""
from __future__ import annotations

import re

from serve.frontend import CALL_END, CALL_START, FUNC_END, FUNC_START, Event

TOOL_RETRY_MIN_ROOM = 64        # output tokens the retry needs after its note
_OPENER = re.compile(r"<tool_call>|<function=")


def _line_start(text: str, at: int) -> bool:
    head = text[:at].rstrip(" \t")
    return not head or head.endswith("\n")


_WORD = re.compile(r"[^\W\d][\w.\-]*")


def _prose_start(head: str, final: bool) -> bool | None:
    """(Lapilli, v0.16) What a block's first written characters after its opener's line say (`head`, leading blanks off):
    True a sentence, so the opener was prose that names the form; False markup: `<`, `{`, `[`, a code fence, or a call
    written `name(`; None not known yet (`final` False: more of it may come; at the text's end, a lone word is no sentence)."""
    if not head:
        return None if not final else False
    if head[0] in "<{[`":
        return False
    m = _WORD.match(head)
    if m is None:
        return True
    if m.end() == len(head):
        return None if not final else False
    return head[m.end()] != "("


def prose_after_opener(body: str) -> bool:
    """(Lapilli, v0.16) A block (`body`: from its opener on) whose first written line after the opener's is a sentence
    (_prose_start): the opener was prose that names the form, not a call.  The hold reads the same, as the text comes
    (ToolMarkupHold.push)."""
    return _prose_start(body.partition("\n")[2].lstrip(), final=True) is True


def markup_names(text: str) -> list[str]:
    """The tool names written in `<function=NAME>` openers of a piece of text."""
    return [m.group(1).strip() for m in re.finditer(r"<function=([^<>\n]+?)>", text)]


def dead_markup_tail(text: str) -> tuple[int, str] | None:
    """The tool-call markup a reply's text ends in: (where the run of blocks at the end starts, why it is no call), or
    None when the text does not end in one.  A block opens with `<tool_call>` (or a bare `<function=`) at the start of a
    line; the reason is "cut_off" (no closer), "unreadable" (it closed and the parser read no call), or "fence" (a code
    fence the reply left open around it, so the parser took it for an example).  Text after a block's closer means the
    reply went on: None."""
    s = text.rstrip()
    start, reason, end = None, None, len(s)
    while True:
        part = s[:end]
        iw = max((m.start() for m in re.finditer(re.escape(CALL_START), part) if _line_start(part, m.start())), default=-1)
        ib = max((m.start() for m in re.finditer(re.escape(FUNC_START), part) if _line_start(part, m.start())), default=-1)
        bare = ib > iw and (iw < 0 or CALL_END in part[iw:ib])
        i = ib if bare else iw
        if i < 0:
            break
        body = part[i:]
        closer = FUNC_END if bare else CALL_END
        k = body.find(closer)
        if k >= 0 and body[k + len(closer):].strip():
            break                                   # the block closed and text follows it: not the reply's end
        closed = k >= 0
        if reason is None:
            reason = "unreadable" if closed or body.endswith(FUNC_END) else "cut_off"
        elif not closed:
            break                                   # an unclosed block before the last one: the run starts after it
        start, end = i, len(part[:i].rstrip())
    if start is None:
        return None
    if s[:start].count("```") % 2:
        return start, "fence"                       # the reply left a code fence open: the block is inside it
    return start, reason


def tool_retry_note(reason: str, names: list[str], declared: list[str]) -> str:
    """The user turn the one retry reads: why the call was not run, the tools that exist, and the form to write."""
    what = {"rejected": "it names " + ", ".join(f"`{x}`" for x in names) + ", which is not one of the tools you can call",
            "fence": "it was written inside a code fence that was never closed, so it was read as an example",
            "cut_off": "it was cut off before its end",
            "unreadable": "it is not in a form that can be read"}.get(reason, "it is not in a form that can be read")
    listed = ", ".join(declared[:40]) + (f" and {len(declared) - 40} more" if len(declared) > 40 else "")
    example = f"{CALL_START}\n{FUNC_START}TOOL_NAME>\n<parameter=PARAMETER_NAME>\nvalue\n</parameter>\n{FUNC_END}\n{CALL_END}\n"
    return (f"[Basalt server] Your last reply ended with a tool call that was not run: {what}. The tools you can call "
            f"are: {listed}. Write the call again, on a line of its own and outside any code fence, in this form:\n"
            f"{example}"
            "or answer in plain text if no tool is needed.")


class ToolMarkupHold:
    """The answer's text from a tool-call opener at the start of a line is held back until the reply goes on past the
    block (then it goes out as it is) or ends in it (then the server may write the reply's end again, once, in place of
    it).  Disarmed it holds nothing; it always keeps the text it sent, for the done line's report."""

    def __init__(self, armed: bool):
        self.armed = armed
        self.held: list[Event] = []
        self.text = ""                     # the held text
        self.closed = False                # a closer is in the held text
        self.sent: list[str] = []
        self.prev = ""                     # the last characters sent (a line start at the reply's start)
        self.fences = 0                    # ``` marks sent so far
        self.calls = False                 # a tool call came out: the reply does not end in dead markup
        # (v0.16) the held block's first written characters after its opener's line say what it is: `unread` 1 while the
        # opener's line goes on, 2 once it ended (`head`: what came after it, until it says), 0 once known; 1 again as each
        # block starts
        self.unread, self.head = 1, ""

    def _send(self, ev: Event) -> Event:
        if ev.text:
            self.sent.append(ev.text)
            self.prev = (self.prev + ev.text)[-16:]
            self.fences += ev.text.count("```")
        return ev

    def _opener(self, text: str) -> int:
        """Where a call opener at the start of a line, outside a fence, begins in `text` (-1: none)."""
        for m in _OPENER.finditer(text):
            seen = self.prev + text[:m.start()]
            if _line_start(seen, len(seen)) and (self.fences + text[:m.start()].count("```")) % 2 == 0:
                return m.start()
        return -1

    def push(self, evs: list) -> list:
        out = []
        for ev in evs:
            if ev.kind != "content":
                if ev.kind in ("tool_start", "tool_call"):
                    self.calls = True
                out += self.release()
                out.append(ev)
                continue
            text = ev.text or ""
            if not self.held:
                at = self._opener(text) if self.armed and text else -1
                if at < 0:
                    out.append(self._send(ev))
                    continue
                if at:
                    out.append(self._send(Event("content", text[:at])))
                ev, text = Event("content", text[at:]), text[at:]
                self.unread, self.head = 1, ""          # (v0.16) a block starts
            self.held.append(ev)
            self.text += text
            if not self.closed:                         # until a closer arrives the block is open: held, no scan
                near = self.text[-(len(text) + len(CALL_END)):]
                self.closed = CALL_END in near or FUNC_END in near
            # (v0.16) the block's first written characters after its opener's line say what the block is: read once, as
            # they arrive, whether its closer came with them or not (the same text, however its tokens fall, is judged the
            # same; a long line held is never scanned again and again)
            if self.unread and (self.unread == 2 or "\n" in text):
                after = text.partition("\n")[2] if self.unread == 1 else text   # what follows the opener's line
                head = (self.head + after).lstrip()
                self.unread, self.head = 2, head
                if head:                                # markup at once (most blocks), else a word: _prose_start
                    kind = False if head[0] in "<{[`" else _prose_start(head, final=False)
                    if kind is not None:
                        self.unread = 0
                        if kind:                        # a sentence: prose that names the form, as prose_after_opener
                            out += self.release()       # says of a whole text: it goes out, and on as it comes
                            continue
            if self.closed and text.strip() and dead_markup_tail(self.text) is None:
                out += self.release()                   # text after the block: the reply goes on
        return out

    def split(self, at: int) -> list:
        """Release the held text up to `at` (the answer's own prose before the markup that is no call) and keep the rest
        held, for the retry that writes the reply's end again."""
        out, taken, rest = [], 0, []
        for i, ev in enumerate(self.held):
            text = ev.text or ""
            if taken + len(text) <= at:
                out.append(self._send(ev))
                taken += len(text)
                continue
            head, tail = text[:at - taken], text[at - taken:]
            if head:
                out.append(self._send(Event("content", head)))
            rest = ([Event("content", tail)] if tail else []) + self.held[i + 1:]
            break
        self.held = rest
        self.text = self.text[at:]
        self.closed = CALL_END in self.text or FUNC_END in self.text
        return out

    def release(self) -> list:
        evs, self.held, self.text, self.closed = self.held, [], "", False
        return [self._send(ev) for ev in evs]

    def drop(self) -> str:
        """The held text, dropped: the reply's end is written again in its place."""
        text, self.held, self.text, self.closed = self.text, [], "", False
        return text

    def reply_text(self) -> str:
        return "".join(self.sent)
