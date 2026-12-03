import { useEffect, useRef, useState } from "react";
import { getHealth, sendChat, type ChatMessage, type RouteInfo } from "./api";

interface UiMessage extends ChatMessage {
  id: string;
  route?: RouteInfo;
  skill?: string;
  latencyMs?: number;
  toolsUsed?: string[];
  error?: boolean;
}

let _id = 0;
const nextId = () => `m${++_id}`;

const SUGGESTIONS = [
  "Where is my order #1024?",
  "What is your return policy?",
  "Do you have wireless headphones under $100?",
];

export default function App() {
  const [messages, setMessages] = useState<UiMessage[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [llmReady, setLlmReady] = useState<boolean | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);

  // Poll health so the user knows when the model is loaded.
  useEffect(() => {
    let active = true;
    const tick = async () => {
      try {
        const h = await getHealth();
        if (active) setLlmReady(h.llm_loaded);
      } catch {
        if (active) setLlmReady(false);
      }
    };
    tick();
    const t = setInterval(tick, 5000);
    return () => {
      active = false;
      clearInterval(t);
    };
  }, []);

  // Auto-scroll to the latest message.
  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  }, [messages, loading]);

  async function submit(text: string) {
    const query = text.trim();
    if (!query || loading) return;

    const userMsg: UiMessage = { id: nextId(), role: "user", content: query };
    // History sent to the backend = prior turns (role/content only).
    const history: ChatMessage[] = messages.map((m) => ({ role: m.role, content: m.content }));

    setMessages((prev) => [...prev, userMsg]);
    setInput("");
    setLoading(true);

    try {
      const resp = await sendChat(query, history);
      setMessages((prev) => [
        ...prev,
        {
          id: nextId(),
          role: "assistant",
          content: resp.answer,
          route: resp.route,
          skill: resp.skill,
          latencyMs: resp.latency_ms,
          toolsUsed: resp.tools_used,
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          id: nextId(),
          role: "assistant",
          content: err instanceof Error ? err.message : "Something went wrong.",
          error: true,
        },
      ]);
    } finally {
      setLoading(false);
    }
  }

  function onKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submit(input);
    }
  }

  return (
    <div className="app">
      <header className="header">
        <div className="brand">
          <span className="logo">🛍️</span>
          <div>
            <h1>Support Assistant</h1>
            <p className="subtitle">Orders · Returns · Products · FAQ</p>
          </div>
        </div>
        <div className={`status ${llmReady ? "ok" : llmReady === false ? "down" : ""}`}>
          <span className="dot" />
          {llmReady === null ? "connecting…" : llmReady ? "model ready" : "model loading…"}
        </div>
      </header>

      <main className="chat" ref={scrollRef}>
        {messages.length === 0 && (
          <div className="empty">
            <h2>How can I help?</h2>
            <div className="suggestions">
              {SUGGESTIONS.map((s) => (
                <button key={s} className="chip" onClick={() => submit(s)}>
                  {s}
                </button>
              ))}
            </div>
          </div>
        )}

        {messages.map((m) => (
          <div key={m.id} className={`row ${m.role}`}>
            <div className={`bubble ${m.role} ${m.error ? "error" : ""}`}>
              <div className="content">{m.content}</div>
              {m.role === "assistant" && !m.error && (m.skill || m.latencyMs != null) && (
                <div className="meta">
                  {m.skill && <span className="badge">{m.skill}</span>}
                  {m.toolsUsed && m.toolsUsed.length > 0 && (
                    <span className="badge tools">{m.toolsUsed.join(", ")}</span>
                  )}
                  {m.latencyMs != null && <span className="latency">{Math.round(m.latencyMs)} ms</span>}
                </div>
              )}
            </div>
          </div>
        ))}

        {loading && (
          <div className="row assistant">
            <div className="bubble assistant">
              <div className="typing">
                <span /> <span /> <span />
              </div>
            </div>
          </div>
        )}
      </main>

      <footer className="composer">
        <textarea
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={onKeyDown}
          placeholder="Ask about an order, a return, or a product…"
          rows={1}
        />
        <button className="send" onClick={() => submit(input)} disabled={loading || !input.trim()}>
          {loading ? "…" : "Send"}
        </button>
      </footer>
    </div>
  );
}
