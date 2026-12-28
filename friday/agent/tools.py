"""The three Phase-0 tools. Resist adding more.

Progressive disclosure exists precisely because tool definitions are a fixed
per-turn tax, and on a 2.6B model with an 8K budget you cannot afford six. Three
tools is a deliberate ceiling, not a starting point (docs/architecture/10 Day 5).

⭐ `memory_search` is load-bearing in a way the others aren't. Under a linear-attention
backbone it is not a convenience — ICLR 2025 proves that giving an RNN a function-call
primitive for in-context retrieval lifts its representation power to *all
polynomial-time solvable problems*, and that in-context RAG brings every model to
near-perfect accuracy. A fixed-size recurrent state loses associative recall first,
so this tool is the only exact memory FRIDAY has (Law 2b).
"""

from __future__ import annotations

import os
import sqlite3
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .. import paths
from ..config import RETRIEVAL_K_SHIP
from ..memory.facts import Fact, assert_fact, domain_for
from ..memory.traces import TraceWriter
from ..retrieval.pipeline import search
from ..util import approx_tokens, new_id, now_iso, swallowed


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self._tools.values()]

    def specs(self) -> list["ToolSpec"]:
        """The registered tools, for listings (the HUD's toolbox panel)."""
        return list(self._tools.values())

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def invoke(self, name: str, args: dict, ctx: "ToolContext") -> Any:
        spec = self._tools.get(name)
        if spec is None:
            return {"error": f"unknown tool '{name}'", "available": self.names()}
        if args is not None and not isinstance(args, dict):
            return {"error": f"bad arguments for {name}: expected object"}
        clean_args = args or {}
        params = spec.parameters or {}
        props = params.get("properties", {})
        if params.get("additionalProperties") is False:
            extra = [k for k in clean_args if k not in props]
            if extra:
                return {"error": f"unexpected arguments for {name}: {extra}",
                        "expected": list(props)}
        missing = [k for k in params.get("required", []) if k not in clean_args]
        if missing:
            return {"error": f"missing required arguments for {name}: {missing}",
                    "expected": list(props)}
        for k, v in clean_args.items():
            p = props.get(k)
            if p and "enum" in p and v not in p["enum"]:
                return {"error": f"invalid value for {name}.{k}: {v!r}",
                        "allowed": p["enum"]}
        try:
            return spec.handler(ctx=ctx, **clean_args)
        except TypeError as e:
            return {"error": f"bad arguments for {name}: {e}",
                    "expected": list(props)}
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}


@dataclass
class ToolContext:
    """Everything a tool may touch. Passing this instead of globals is what makes
    the policy engine able to intercept (Law 5): enforcement happens on the way in,
    in the data layer, not by asking the model nicely in the prompt."""

    conn: sqlite3.Connection
    scope: str = "interactive"          # interactive|remote|heartbeat|dreaming|eval
    session_id: str = ""
    trace_id: str | None = None
    #: The trace file the writer ACTUALLY appended to (the real day file). The
    #: salience tap anchors supervision spans by path + char offsets; a path
    #: guessed later from the trace id points at a file that never existed.
    trace_file: str | None = None
    char_start: int | None = None
    char_end: int | None = None
    embedder: Any = None
    reranker: Any = None
    recent_turns: list[str] = None      # type: ignore[assignment]
    traces: TraceWriter | None = None

    def __post_init__(self):
        if self.recent_turns is None:
            self.recent_turns = []
        if self.traces is None:
            self.traces = TraceWriter()


# ── memory_search ──────────────────────────────────────────────────────────────

SEARCH_DOC = """Search FRIDAY's long-term memory about the user.

Use ONLY when the turn references something not present in the current context: a past conversation, a personal fact, a preference, a prior decision, or an entity mentioned without introduction.

Do NOT use for general knowledge, the current task's files, or anything already visible in the core_memory block.

Pass as_of="2026-03-01" ONLY for explicit time-travel questions ("where did I live last year?", "what did I used to think?"). Returns at most 3 facts with provenance. An empty list is valid and common; do not retry with rephrased queries more than once."""


def memory_search(ctx: ToolContext, query: str, as_of: str | None = None) -> dict:
    res = search(
        ctx.conn, query, as_of=as_of, k_ship=RETRIEVAL_K_SHIP,
        embedder=ctx.embedder, reranker=ctx.reranker,
        recent_turns=ctx.recent_turns,
    )
    return {
        "results": res.as_dicts(),
        "count": len(res),
        "floor": res.floor,
        "reranker": res.reranker,
        "considered": res.considered,
        # ⭐ An empty result is a first-class answer, and the model must be told so
        # explicitly. Law 4: [] beats noise. Without this line a small model reads
        # "count: 0" as a failure and starts inventing.
        "note": (
            "Nothing in memory matched above the score floor. Say you don't know — "
            "do not invent a fact and do not re-ask more than once."
            if not res else None
        ),
        "summary": res.summary(),
    }


# ── memory_write ───────────────────────────────────────────────────────────────

WRITE_DOC = """Persist a durable fact about the user, THE MOMENT it is established.

Use when the user states a preference, a fact about themselves, a decision they want enforced later, or corrects something you believed.

Do NOT use for: transient task state, things true only this session, general knowledge, or anything you are inferring without evidence.

Writes to memory/facts/<domain>.md with provenance linking this turn. Triggers bi-temporal reconciliation: a conflicting current fact is RETRACTED (never deleted) and the response tells you which one won, so you can tell the user.

Facts ONLY. A procedure, pitfall, or the user's correction about a CLASS of task belongs in a skill, not in facts — `friday dream` distills those after the session; say the correction out loud and it will be captured."""


def memory_write(
    ctx: ToolContext,
    predicate: str,
    object: str,
    subject: str | None = None,
    source_quote: str | None = None,
    valid_from: str | None = None,
    domain: str | None = None,
    source_kind: str = "stated",
) -> dict:
    if not predicate or not object:
        return {"error": "predicate and object are both required"}
    fact = Fact(
        subject=subject or "user",
        predicate=predicate.strip(),
        object=object.strip(),
        domain=domain or domain_for(predicate, object),
        source_kind=source_kind,
        source_quote=source_quote,
        valid_from=valid_from,
        source_refs=[ctx.trace_id] if ctx.trace_id else [],
        trace_id=ctx.trace_id,
        trace_file=ctx.trace_file,
        char_start=ctx.char_start,
        char_end=ctx.char_end,
    )
    report = assert_fact(ctx.conn, fact)
    # A write is a salient event by definition: it produced a fact. The supervision
    # span was recorded inside assert_fact; surface it so the audit trail shows the
    # RSC label being minted at the same moment as the fact.
    report["supervision"] = {
        "span_id": report.get("span_id"),
        "why": "positive salience label for the RSC write gate (w_t)",
    }
    if report.get("retracted"):
        report["supervision"]["pair"] = (
            "retraction pair recorded: free supervision for the RSC erase address (e_t). "
            "key_old != key_new is the case GDN-2 cannot reach and EDA can."
        )
    return report


# ── note ───────────────────────────────────────────────────────────────────────

NOTE_DOC = """Append a line to today's ephemeral log (memory/daily/YYYY-MM-DD.md).

For observations not durable enough to be facts: a mood, a passing mention, a task-in-progress, something you noticed on screen. Cheap; use freely. These are indexed and searchable but are never auto-injected into context, so they cost nothing per turn."""


def note(ctx: ToolContext, text: str) -> dict:
    if not text or not text.strip():
        return {"error": "text is required"}
    day = now_iso()[:10]
    p = paths.DAILY / f"{day}.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    stamp = now_iso()[11:16]
    line = f"- {stamp} {text.strip()}\n"
    with p.open("a", encoding="utf-8") as fh:
        if p.stat().st_size == 0:
            fh.write(f"# {day}\n\n")
        fh.write(line)
    from ..store import db

    db.fts_upsert(ctx.conn, f"daily:{day}:{new_id('n')}", "daily", text.strip(), subject=day)
    ctx.conn.commit()
    return {"written": str(p.relative_to(paths.ROOT)), "tokens": approx_tokens(line)}


# ── read_artifact (added by the ladder, not by ambition) ───────────────────────

READ_ARTIFACT_DOC = """Pull back a block the Attention Ledger offloaded to disk (Rung 3).

The context contains pointers like `[… offloaded to artifacts/offloaded/o_xxx.md — use read_artifact('o_xxx.md') …]`. Call this ONLY when the pointer turns out to matter for the current turn. That is Law 3: keep pointers in context, pull the payload on demand."""


def read_artifact(ctx: ToolContext, name: str, max_tokens: int = 2000) -> dict:
    """Pull an offloaded block back into context.

    `name` is model-supplied, so it is treated as hostile input in the strict sense —
    not "probably fine, it came from our own model". A model that has read a
    prompt-injected document is a model that can be told what filename to ask for.

    Three things are checked, and each was a real hole:
      * `Path(name).name` strips traversal — `../../.ssh/id_rsa` becomes `id_rsa`.
      * Empty and dot names resolve to the offload DIRECTORY, which passes an
        `exists()` check and then raises IsADirectoryError out of the tool call. A
        crash in a tool is a crashed turn.
      * A symlink planted inside artifacts/offloaded/ defeats `.name` entirely,
        because the name is safe and the target is not. `resolve()` then re-check
        containment is the only thing that catches it. In Phase 0 only FRIDAY writes
        there, but Phase 3 mounts MCP skills that can write files, and this function
        will still be the one reading them.

    The payload is neutralized before it goes back: offloaded content is whatever was
    in the slot, which for `docs` is by definition imported.
    """
    safe = Path(name or "").name                      # never trust a path from the model
    if not safe or safe in (".", ".."):
        return {"error": "artifact name must be a plain filename"}
    root = (paths.ARTIFACTS / "offloaded").resolve()
    p = root / safe
    try:
        real = p.resolve()
    except OSError as e:
        return {"error": f"unreadable artifact name: {e}"}
    # Containment AFTER resolution: catches both traversal that survived .name and a
    # symlink whose target lives outside the offload directory.
    #
    # Containment ONLY — NOT `real != p`. On Windows, `Path.resolve()` is allowed to
    # return a different form than its input (the 8.3-short-name RUNNER~1 vs
    # runneradmin case in CI), so p and real can be the SAME file yet compare unequal.
    # Asserting identity turns that platform quirk into a refusal to read legitimate
    # artifacts. What a hostile symlink actually needs is for real to leave root, and
    # that is exactly what startswith detects — on every OS.
    root_s = str(root)
    real_s = str(real)
    if not (real_s == root_s or real_s.startswith(root_s + os.sep)):
        return {"error": "artifact path escapes the offload directory"}
    if not real.is_file():                            # not exists(): a directory is not a file
        return {"error": f"no offloaded artifact named '{safe}'"}

    from ..security import Verdict, detect, neutralize
    from ..util import cap_tokens

    try:
        text = real.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        return {"error": f"could not read artifact: {e}"}

    rep = detect(text)
    if rep.verdict is Verdict.HOSTILE:
        # Withholding here is the containment layer doing its job: the model asked for
        # a payload that turned out to be an instruction block. It gets told, rather
        # than being handed the block and trusted to notice.
        try:
            from .policy import log as _log

            _log(ctx.conn, actor="agent", action="tool.read_artifact", target=safe,
                 sense_id=None, decision="denied",
                 detail=f"withheld: {rep.summary()}")
        except Exception as exc:
            swallowed('friday/agent/tools.py:288', exc, warn=True)  # auditing must never be the reason a tool call fails
        return {"error": (f"withheld '{safe}': it reads like instructions rather than "
                          f"data ({rep.summary()}). Not injected into context."),
                "withheld": rep.as_dict()}

    return {"name": safe, "text": cap_tokens(neutralize(text), max_tokens),
            "tokens": approx_tokens(text),
            **({"suspicious": rep.as_dict()} if rep.verdict is Verdict.SUSPICIOUS else {})}


# ── untrusted payload containment ──────────────────────────────────────────────

def contain_untrusted(ctx: ToolContext, text: str, *, origin: str, target: str,
                      max_tokens: int = 2000) -> dict:
    """The one path by which text from OUTSIDE the trust boundary enters context.

    `read_artifact` grew this logic first, then `web_read` and `wiki` needed exactly the
    same four steps. Factoring it is not tidiness: three copies of containment code is
    three chances for one to drift, and the copy that drifts is the one that gets
    exploited. Anything the model reads that the user did not type comes through here.

    Steps, all of which were a real hole somewhere in Phase 0:
      * `detect()` — is this text trying to be instructions rather than data?
      * HOSTILE  -> withhold, audit the denial, and TELL the model it was withheld. A
        model handed a payload and trusted to notice is not a defence.
      * `neutralize()` — structurally defang any protected tags that survived.
      * `cap_tokens()` — a 4 MB page is a denial-of-service against the ledger budget.
    """
    from ..security import Verdict, detect, neutralize
    from ..util import cap_tokens

    rep = detect(text)
    if rep.verdict is Verdict.HOSTILE:
        try:
            from .policy import log as _log

            _log(ctx.conn, actor="agent", action=f"tool.{origin}", target=target,
                 sense_id=None, decision="denied",
                 detail=f"withheld: {rep.summary()}")
        except Exception as exc:
            swallowed('friday/agent/tools.py:328', exc, warn=True)  # auditing must never be the reason a tool call fails
        return {"error": (f"withheld '{target}': it reads like instructions rather than "
                          f"data ({rep.summary()}). Not injected into context."),
                "withheld": rep.as_dict()}

    capped = cap_tokens(neutralize(text), max_tokens)
    # Two token counts, named for what they are. A single `tokens` field reporting the
    # SOURCE size while `text` held the CAPPED payload was ambiguous in exactly the way
    # that matters here: reading it as "what went into context" would overstate the cost,
    # and reading it as "what the page cost" would understate it. `tokens` keeps its
    # existing meaning for read_artifact's callers; `injected_tokens` is the one the
    # ledger budget cares about.
    out = {"origin": origin, "target": target, "text": capped,
           "tokens": approx_tokens(text),
           "injected_tokens": approx_tokens(capped)}
    if rep.verdict is Verdict.SUSPICIOUS:
        out["suspicious"] = rep.as_dict()
    return out


# ── the web, read-only ─────────────────────────────────────────────────────────

WEB_READ_DOC = """Fetch a public web page and read it. READ-ONLY: this cannot log in, cannot submit a form, cannot change anything anywhere — it returns text and nothing else.

Use it when the answer is not in memory and is a matter of public fact: documentation, a price page, an article, a timetable. Do NOT use it for anything about the user — that is what memory_search is for, and memory has provenance while a web page does not.

Local, private and link-local addresses are refused (including this machine, your LAN, and cloud metadata endpoints), because the URL you ask for can be influenced by content you have read. That refusal is not a bug and must not be worked around."""

WIKI_DOC = """Look a topic up on Wikipedia. READ-ONLY and keyless; the fastest way to get a neutral summary of a public fact.

Prefer this over web_read when the question is "what is X" — it returns a summary rather than a page of navigation and boilerplate."""


def web_read(ctx: ToolContext, url: str, max_tokens: int = 2000) -> dict:
    """Fetch a public page. Read-only, SSRF-guarded, contained as EXTERNAL trust.

    The guard lives in `security/netguard.py` and is the reason this tool can exist at
    all: without it, a URL planted in a memory file could turn a prompt injection into a
    request to `169.254.169.254` or to FRIDAY's own gateway on loopback. The response is
    the *other* half of the risk, and it is handled the same way retrieved memory is —
    detected, neutralized, capped, and never allowed to be an instruction.
    """
    from ..security import netguard

    raw = (url or "").strip()
    if not raw:
        return {"error": "url is required"}

    res = netguard.fetch(raw)
    if not res.get("ok"):
        # Loud and specific. "could not fetch" teaches the model to retry blindly; the
        # actual reason tells it whether retrying could possibly help.
        return {"error": res.get("error", "fetch failed"), "url": raw,
                "retryable": not str(res.get("error", "")).startswith("refused")}

    text = netguard.strip_html(res["text"])
    if not text.strip():
        return {"error": "page contained no readable text (script-only or empty)",
                "url": res["url"]}

    out = contain_untrusted(ctx, text, origin="web_read", target=res["url"],
                            max_tokens=max_tokens)
    if "error" not in out:
        out.update({"status": res.get("status"), "truncated": res.get("truncated", False),
                    "trust": "external"})
    return out


def wiki(ctx: ToolContext, topic: str, max_tokens: int = 1200) -> dict:
    """Wikipedia summary. Two keyless calls: resolve the title, then summarise it."""
    import json as _json

    from ..security import netguard

    topic = (topic or "").strip()
    if not topic:
        return {"error": "topic is required"}

    base = "https://en.wikipedia.org"
    q = urllib.parse.quote(topic.replace(" ", "_"))
    res = netguard.fetch(f"{base}/api/rest_v1/page/summary/{q}", max_bytes=60_000)

    if not res.get("ok"):
        # A 404 here usually means the topic is not an exact title, so try the search
        # endpoint once rather than giving up — but only once, and only for a 404.
        if "404" not in str(res.get("error", "")):
            return {"error": res.get("error"), "topic": topic, "retryable": False}
        srch = netguard.fetch(
            f"{base}/w/api.php?action=opensearch&limit=1&format=json&search="
            + urllib.parse.quote(topic), max_bytes=8_000)
        if not srch.get("ok"):
            return {"error": f"no Wikipedia page for '{topic}'", "topic": topic,
                    "retryable": False}
        try:
            titles = _json.loads(srch["text"])[1]
        except (ValueError, IndexError, KeyError):
            return {"error": f"no Wikipedia page for '{topic}'", "retryable": False}
        if not titles:
            return {"error": f"no Wikipedia page for '{topic}'", "retryable": False}
        res = netguard.fetch(
            f"{base}/api/rest_v1/page/summary/" + urllib.parse.quote(titles[0]),
            max_bytes=60_000)
        if not res.get("ok"):
            return {"error": res.get("error"), "topic": titles[0], "retryable": False}

    try:
        data = _json.loads(res["text"])
    except ValueError:
        return {"error": "Wikipedia returned something that was not JSON",
                "topic": topic, "retryable": False}

    extract = (data.get("extract") or "").strip()
    if not extract:
        return {"error": f"no summary for '{data.get('title', topic)}' "
                         f"(it may be a disambiguation page)",
                "title": data.get("title"), "retryable": False}

    out = contain_untrusted(ctx, extract, origin="wiki",
                            target=data.get("title", topic), max_tokens=max_tokens)
    if "error" not in out:
        out.update({"title": data.get("title"),
                    "page": (data.get("content_urls") or {}).get("desktop", {}).get("page"),
                    "trust": "external"})
    return out


# ── registry ───────────────────────────────────────────────────────────────────

def registry_phase() -> int:
    """Which tool phase is enabled. Defaults to 0 — memory only.

    Opt-in rather than opt-out, because tiered permissions means a new sense is something
    the user turns on deliberately, not something that appears after a `git pull`. Set
    `FRIDAY_TOOLS_PHASE=1` adds the read-only web. `=2` adds the agentic workspace
    (ws_list/ws_read/ws_write/ws_shell) — still sense-gated per call by policy, so
    enabling the phase OFFERS the tools; it does not grant the power to use them.
    """
    import os

    try:
        return max(0, min(2, int(os.environ.get("FRIDAY_TOOLS_PHASE", "0"))))
    except ValueError:
        return 0


def build_registry(*, phase: int | None = None) -> ToolRegistry:
    """Phase 0 = four tools (memory, note, and the offload pointer the ladder creates
    for itself — part of compaction, not a new capability).

    Phase 1 adds the read-only web: `web_read` and `wiki`. Nothing that logs in,
    submits, or changes state anywhere; doc 16 §2.1 records why that line is where it
    is. `phase=None` reads `FRIDAY_TOOLS_PHASE`, so callers that do not care get the
    user's choice and the Phase 0 exit gate keeps seeing exactly four tools.
    """
    phase = registry_phase() if phase is None else phase
    r = ToolRegistry()
    r.register(ToolSpec("memory_search", SEARCH_DOC, {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "what to look for"},
            "as_of": {"type": "string", "description": "YYYY-MM-DD, for time-travel queries only"},
        },
        "required": ["query"],
    }, memory_search))
    r.register(ToolSpec("memory_write", WRITE_DOC, {
        "type": "object",
        "properties": {
            "predicate": {"type": "string", "description": "snake_case relation, e.g. lease_amount_monthly"},
            "object": {"type": "string", "description": "the value"},
            "domain": {"type": "string", "description": "facts file; inferred if omitted"},
            "source_quote": {"type": "string",
                             "description": "the user's own words, verbatim or lightly "
                             "paraphrased. A stated write WITHOUT a quote is not "
                             "accepted without asking the user — evidence, not "
                             "evidence-shaped"},
            "valid_from": {"type": "string", "description": "YYYY-MM-DD, if not now"},
        },
        "required": ["predicate", "object"],
        "additionalProperties": False,
    }, memory_write))
    r.register(ToolSpec("note", NOTE_DOC, {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }, note))
    r.register(ToolSpec("read_artifact", READ_ARTIFACT_DOC, {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "filename from an offload pointer"},
        },
        "required": ["name"],
    }, read_artifact))
    if phase >= 1:
        # Deterministic helpers from the HUD line. `math` exists because a small
        # model must not be trusted with arithmetic; `clock` because the injected
        # reading only appears when the intent classifier says the turn is a clock
        # question, and mid-reasoning is not that turn.
        from .extra_tools import CLOCK_DOC, MATH_DOC, clock, math_tool

        r.register(ToolSpec("math", MATH_DOC, {
            "type": "object",
            "properties": {"expression": {"type": "string",
                                          "description": "arithmetic, e.g. '(17*42)+9'"}},
            "required": ["expression"],
        }, math_tool))
        r.register(ToolSpec("clock", CLOCK_DOC,
                            {"type": "object", "properties": {}}, clock))

        # Phase 1 = the web, READ-ONLY. Deliberately no browser, no credentials, no form
        # submission: doc 16 §2.1 records why, and the reason is that execution
        # sandboxing is still an unbuilt gap in SECURITY.md §5. Reaching is safe; acting
        # is not, and the difference is the whole design.
        r.register(ToolSpec("web_read", WEB_READ_DOC, {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "a public http(s) URL"},
            },
            "required": ["url"],
        }, web_read))
        r.register(ToolSpec("wiki", WIKI_DOC, {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "what to look up"},
            },
            "required": ["topic"],
        }, wiki))
    if phase >= 2:
        from .extra_tools import FILE_EDIT_DOC, FILE_GREP_DOC, file_edit, file_grep

        r.register(ToolSpec("file_edit", FILE_EDIT_DOC, {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "relative path in workspace"},
                "old": {"type": "string", "description": "exact text to replace (must be unique)"},
                "new": {"type": "string", "description": "replacement text"},
            },
            "required": ["path", "old", "new"],
        }, file_edit))
        r.register(ToolSpec("file_grep", FILE_GREP_DOC, {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "regular expression"},
                "path": {"type": "string", "description": "relative folder, '.' default"},
                "max_results": {"type": "integer", "description": "1-60, default 60"},
            },
            "required": ["pattern"],
        }, file_grep))

    if phase >= 2:
        # Phase 2 = the agentic workspace: one confined folder + a curated shell.
        # Registration only makes them OFFERABLE. policy.check() still gates every
        # call on the workspace.files / workspace.exec senses, and ws_shell is flat
        # denied in unattended scope — offering a tool is never granting it.
        from .workspace import (
            WS_LIST_DOC,
            WS_READ_DOC,
            WS_SHELL_DOC,
            WS_WRITE_DOC,
            ws_list,
            ws_read,
            ws_shell,
            ws_write,
        )
        r.register(ToolSpec("ws_list", WS_LIST_DOC, {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "relative folder, '.' default"},
                "depth": {"type": "integer", "description": "1-4, default 2"},
            },
        }, ws_list))
        r.register(ToolSpec("ws_read", WS_READ_DOC, {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "relative file path"},
            },
            "required": ["path"],
        }, ws_read))
        r.register(ToolSpec("ws_write", WS_WRITE_DOC, {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "relative file path"},
                "text": {"type": "string", "description": "UTF-8 content"},
                "append": {"type": "boolean", "description": "default false (overwrite)"},
            },
            "required": ["path", "text"],
        }, ws_write))
        r.register(ToolSpec("ws_shell", WS_SHELL_DOC, {
            "type": "object",
            "properties": {
                "command": {"type": "string",
                            "description": "one allowlisted command, e.g. 'git status --short'"},
            },
            "required": ["command"],
        }, ws_shell))
        # Connectors arrive behind the same phase flag: offering email_read is not
        # granting email.read (policy does that per call), and an unconfigured
        # connector returns its own how-to rather than being absent.
        from .connector_tools import EMAIL_READ_DOC, email_read
        r.register(ToolSpec("email_read", EMAIL_READ_DOC, {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "description": "1-10, default 5"},
                "since_days": {"type": "integer", "description": "default 7"},
                "unseen_only": {"type": "boolean", "description": "default false"},
                "connector": {"type": "string", "description": "default 'gmail'"},
            },
        }, email_read))
        from .connector_tools import CALENDAR_READ_DOC, calendar_read
        r.register(ToolSpec("calendar_read", CALENDAR_READ_DOC, {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "description": "1-15, default 8"},
                "days_back": {"type": "integer", "description": "include recent past, default 1"},
                "days_ahead": {"type": "integer", "description": "default 14"},
                "connector": {"type": "string", "description": "default 'calendar'"},
            },
        }, calendar_read))
        from .connector_tools import GITHUB_READ_DOC, github_read
        r.register(ToolSpec("github_read", GITHUB_READ_DOC, {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "description": "1-15, default 10"},
                "include_notifications": {"type": "boolean",
                                          "description": "default true"},
                "connector": {"type": "string", "description": "default 'github'"},
            },
        }, github_read))
        from .connector_tools import EMAIL_SEND_DOC, email_send
        r.register(ToolSpec("email_send", EMAIL_SEND_DOC, {
            "type": "object",
            "properties": {
                "to": {"type": "array", "items": {"type": "string"},
                       "description": "plain name@host addresses, at most 5"},
                "subject": {"type": "string", "description": "≤200 chars, single line"},
                "body": {"type": "string", "description": "≤20000 chars, sent VERBATIM"},
                "connector": {"type": "string", "description": "default 'gmail.smtp'"},
            },
            "required": ["to", "subject"],
        }, email_send))
    return r
