"""Request pipeline shared by the HTTP API and the offline eval runner.

    input guardrails -> route -> (greeting | tool agent | RAG) -> output guardrails
                     -> remember (trimmed history) -> score + stats

RAG path, cheapest first:
    embed once -> semantic cache (first turn only) -> retrieve -> score gate
    -> LLM (only if something relevant was found)
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict

from . import config
from .agent import run_tool_agent
from .cache import SemanticCache
from .evaluation import Stats, score_turn
from .guardrails import check_input, check_output
from .llm import budget_exceeded, converse, converse_stream, get_client
from .logging_utils import log_event
from .rag import VectorStore, embed
from .router import GREETING_REPLY, THANKS_REPLY, classify, extract_order_id

RAG_SYSTEM = """You are the Bazaarly customer-support assistant (Indian online marketplace).
Answer ONLY using the CONTEXT excerpts from Bazaarly's policy documents.
- If the answer is not in the context, say you don't have that information and suggest contacting support.
- Quote exact numbers (days, percentages, amounts) from the context; do not compute new ones.
- Cite the document you used in brackets, e.g. [refund_policy.pdf].
- You cannot take actions (refunds, cancellations); explain how the customer can do it.
- Be concise: 2-5 sentences or a short list."""

NO_INFO = ("I don't have that information in our policies. Please contact support from the "
           "Help Centre and we'll help you.")
MAX_SESSIONS = 1000


class BudgetExceeded(RuntimeError):
    pass


def trim_history(messages: list[dict], max_messages: int) -> list[dict]:
    """Keep the last ``max_messages`` messages as aligned user/assistant pairs.

    Chat APIs expect the conversation to start with a user turn and alternate; a naive
    slice can start on an assistant message (orphaned reply) - drop it so pairs stay aligned.
    Bounding history keeps the prompt (and cost) flat as conversations grow.
    """
    tail = messages[-max_messages:] if max_messages > 0 else []
    while tail and tail[0]["role"] != "user":
        tail = tail[1:]
    out: list[dict] = []
    for m in tail:
        expected = "user" if not out or out[-1]["role"] == "assistant" else "assistant"
        if m["role"] == expected:
            out.append(m)
    if out and out[-1]["role"] == "user":   # unanswered trailing user turn
        out.pop()
    return out


def format_context(hits: list[dict]) -> str:
    return "\n\n---\n\n".join(f"[{h['source']} > {h['section']}]\n{h['text']}" for h in hits)


class Assistant:
    def __init__(self, store: VectorStore | None = None, cache: SemanticCache | None = None,
                 stats: Stats | None = None, embed_fn=None):
        self.store = store or VectorStore()
        self.cache = cache or SemanticCache()
        self.stats = stats or Stats()
        self.embed = embed_fn or embed
        self.sessions: OrderedDict[str, list[dict]] = OrderedDict()   # move to Redis for multi-worker
        self._sessions_lock = threading.Lock()

    # ── knowledge base ─────────────────────────────────────────
    def sync_docs(self) -> dict:
        report = self.store.sync()
        if report["changed"]:
            self.cache.clear()   # cached answers may quote the old policy text
            log_event(event="kb_sync", **report)
        return report

    # ── sessions / context window ──────────────────────────────
    def history(self, session_id: str) -> list[dict]:
        with self._sessions_lock:
            return trim_history(list(self.sessions.get(session_id, [])), config.MAX_HISTORY_MESSAGES)

    def remember(self, session_id: str, user: str, assistant: str) -> None:
        with self._sessions_lock:
            h = self.sessions.setdefault(session_id, [])
            self.sessions.move_to_end(session_id)
            h += [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
            del h[:-config.MAX_HISTORY_MESSAGES]
            while len(self.sessions) > MAX_SESSIONS:
                self.sessions.popitem(last=False)

    # ── retrieval ──────────────────────────────────────────────
    def retrieve(self, qvec) -> list[dict]:
        return [h for h in self.store.search(qvec) if h["score"] >= config.MIN_RETRIEVAL_SCORE]

    def prepare_rag(self, text: str, history: list[dict], first_turn: bool) -> dict:
        """Embed once; reuse the vector for the cache lookup AND retrieval."""
        t0 = time.perf_counter()
        qvec = self.embed(text)
        embed_ms = int((time.perf_counter() - t0) * 1000)

        if first_turn:   # follow-ups depend on history, so the cache is first-turn only
            hit = self.cache.get(qvec)
            if hit:
                return {"cached": hit, "qvec": qvec, "embed_ms": embed_ms}

        t1 = time.perf_counter()
        good = self.retrieve(qvec)
        retrieve_ms = int((time.perf_counter() - t1) * 1000)
        if not good:
            return {"no_info": True, "qvec": qvec, "embed_ms": embed_ms, "retrieve_ms": retrieve_ms}

        context = format_context(good)
        messages = history + [{"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {text}"}]
        return {"messages": messages, "context": context,
                "sources": sorted({h["source"] for h in good}),
                "top_score": round(good[0]["score"], 3), "qvec": qvec, "first_turn": first_turn,
                "embed_ms": embed_ms, "retrieve_ms": retrieve_ms}

    # ── main entry ─────────────────────────────────────────────
    def _precheck(self, message: str):
        guard = check_input(message)
        route = "blocked" if not guard.allowed else classify(guard.text)
        return guard, route

    def handle(self, message: str, session_id: str | None = None,
               history: list[dict] | None = None, remember: bool = True,
               return_evidence: bool = False) -> dict:
        """Answer one turn. ``history`` overrides the server-side session (stateless clients)."""
        session_id = session_id or str(uuid.uuid4())
        request_id = uuid.uuid4().hex[:8]
        t_start = time.perf_counter()
        guard, route = self._precheck(message)
        hist = trim_history(history, config.MAX_HISTORY_MESSAGES) if history is not None \
            else self.history(session_id)
        extra: dict = {"llm_calls": 0, "cost_usd": 0.0}
        evidence, sources, qvec = "", [], None

        if route == "blocked":
            answer, extra["blocked"] = guard.reply, guard.category
        elif route == "greeting":
            answer = GREETING_REPLY
        elif route == "thanks":
            answer = THANKS_REPLY
        else:
            if budget_exceeded():
                self.stats.inc("budget_rejections")
                raise BudgetExceeded("Daily token budget reached. Try again tomorrow.")
            if route in ("order", "product"):
                qvec = self.embed(guard.text)
                hits = self.retrieve(qvec)
                policy_context = format_context(hits[:3])
                sources = sorted({h["source"] for h in hits[:3]})
                out = run_tool_agent(hist, guard.text, policy_context,
                                     order_id=extract_order_id(guard.text))
                answer, evidence = out.pop("answer"), out.pop("evidence")
                extra.update(out)
            else:
                p = self.prepare_rag(guard.text, hist, first_turn=not hist)
                qvec = p["qvec"]
                if "cached" in p:
                    answer, sources = p["cached"]["answer"], p["cached"]["sources"]
                    extra.update(cache_hit=True, cache_similarity=round(p["cached"]["similarity"], 3),
                                 embed_ms=p["embed_ms"])
                elif p.get("no_info"):
                    answer = NO_INFO
                    extra.update(retrieval="below_threshold", embed_ms=p["embed_ms"],
                                 retrieve_ms=p["retrieve_ms"])
                else:
                    r = converse(p["messages"], RAG_SYSTEM)
                    out_guard = check_output(r["text"], p["context"])
                    answer, evidence, sources = out_guard.text, p["context"], p["sources"]
                    if p["first_turn"] and not out_guard.flags:
                        self.cache.put(p["qvec"], answer, sources)
                    extra.update(cache_hit=False, top_score=p["top_score"], llm_calls=1,
                                 input_tokens=r["input_tokens"], output_tokens=r["output_tokens"],
                                 cost_usd=r["cost_usd"], llm_ms=r["latency_ms"], model=r["model_id"],
                                 embed_ms=p["embed_ms"], retrieve_ms=p["retrieve_ms"])
                    if out_guard.flags:
                        extra.update(guard_flags=out_guard.flags, ungrounded_numbers=out_guard.ungrounded)

        if route in ("order", "product"):
            out_guard = check_output(answer, evidence)
            answer = out_guard.text
            if out_guard.flags:
                extra.update(guard_flags=out_guard.flags, ungrounded_numbers=out_guard.ungrounded)
        if guard.notice:
            answer = f"{guard.notice}\n\n{answer}"

        if remember:
            self.remember(session_id, guard.text, answer)
        total_ms = int((time.perf_counter() - t_start) * 1000)
        scores = score_turn(guard.text, answer, evidence, route, sources, qvec,
                            self.embed if qvec is not None and extra.get("llm_calls") else None)
        record = {"event": "chat", "request_id": request_id, "session_id": session_id,
                  "route": route, "query": guard.text, "total_ms": total_ms, "pii": guard.pii,
                  "sources": sources, "scores": scores, **extra}
        self.stats.record_turn(record)
        log_event(**{k: v for k, v in record.items() if k not in ("query", "sources")})
        body = {"session_id": session_id, "request_id": request_id, "answer": answer, "route": route,
                "sources": sources, "total_ms": total_ms, "scores": scores, **extra}
        if return_evidence:
            body["evidence"] = evidence
        return body

    def stream(self, message: str, session_id: str | None = None):
        """Yield SSE payload dicts. RAG answers stream token by token; other routes send one chunk.

        Output guardrails run on the full text at the end; if they change it, a ``replace``
        event carries the corrected answer (clients should swap the rendered text)."""
        session_id = session_id or str(uuid.uuid4())
        guard, route = self._precheck(message)
        hist = self.history(session_id)
        if route != "rag":
            body = self.handle(message, session_id)
            yield {"type": "meta", "route": body["route"], "session_id": session_id}
            yield {"type": "text", "text": body["answer"]}
            yield {"type": "done", **{k: body.get(k) for k in ("total_ms", "llm_calls", "cost_usd",
                                                               "sources", "scores")}}
            return
        if budget_exceeded():
            self.stats.inc("budget_rejections")
            raise BudgetExceeded("Daily token budget reached. Try again tomorrow.")

        t0 = time.perf_counter()
        request_id = uuid.uuid4().hex[:8]
        p = self.prepare_rag(guard.text, hist, first_turn=not hist)
        if "messages" in p:
            get_client()   # fail before the first event (-> HTTP 503) if the LLM isn't configured
        yield {"type": "meta", "route": "rag", "session_id": session_id, "request_id": request_id}
        if "cached" in p or p.get("no_info"):
            ans = p["cached"]["answer"] if "cached" in p else NO_INFO
            if guard.notice:
                ans = f"{guard.notice}\n\n{ans}"
            self.remember(session_id, guard.text, ans)
            total_ms = int((time.perf_counter() - t0) * 1000)
            self.stats.record_turn({"event": "chat_stream", "route": "rag", "total_ms": total_ms,
                                    "cache_hit": "cached" in p, "pii": guard.pii})
            yield {"type": "text", "text": ans}
            yield {"type": "done", "total_ms": total_ms, "cache_hit": "cached" in p, "llm_calls": 0}
            return

        parts, first_token_ms, usage = [], None, {}
        if guard.notice:
            yield {"type": "text", "text": guard.notice + "\n\n"}
        for kind, val in converse_stream(p["messages"], RAG_SYSTEM):
            if kind == "text" and val:
                if first_token_ms is None:
                    first_token_ms = int((time.perf_counter() - t0) * 1000)
                parts.append(val)
                yield {"type": "text", "text": val}
            elif kind == "usage":
                usage = val
        raw = "".join(parts)
        out_guard = check_output(raw, p["context"])
        answer = out_guard.text
        if answer != raw:
            yield {"type": "replace", "text": (guard.notice + "\n\n" if guard.notice else "") + answer}
        if p["first_turn"] and not out_guard.flags:
            self.cache.put(p["qvec"], answer, p["sources"])
        self.remember(session_id, guard.text, answer)
        total_ms = int((time.perf_counter() - t0) * 1000)
        scores = score_turn(guard.text, answer, p["context"], "rag", p["sources"], p["qvec"], self.embed)
        record = {"event": "chat_stream", "request_id": request_id, "session_id": session_id,
                  "route": "rag", "query": guard.text, "ttft_ms": first_token_ms, "total_ms": total_ms,
                  "sources": p["sources"], "llm_calls": 1, "scores": scores, "pii": guard.pii,
                  "guard_flags": out_guard.flags, **usage}
        self.stats.record_turn(record)
        log_event(**{k: v for k, v in record.items() if k not in ("query", "sources")})
        yield {"type": "done", "ttft_ms": first_token_ms, "total_ms": total_ms, "llm_calls": 1,
               "sources": p["sources"], "scores": scores, **usage}
