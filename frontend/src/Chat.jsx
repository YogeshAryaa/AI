import { useEffect, useRef, useState } from "react";
import MarkdownIt from "markdown-it";
import { api, streamChat } from "./api.js";
import { FileCard } from "./Files.jsx";

// The signature moment: the pulse waits on "Your data", then travels to "Free AI".
function Route({ phase }) {
  const label = {
    idle: "Ready",
    searching: "Looking in your data first…",
    database: "Answered from your data",
    web: "Answered using web sources",
    mixed: "Answered using your data and the web",
    cache: "Answered from a saved answer",
    ai: "Not in your data, answered by AI",
    local: "Instant reply (no AI needed)",
    file: "File created",
  }[phase];
  return (
    <div className={`route ${phase}`} role="status" aria-live="polite">
      <span className="node data"><i />Your data</span>
      <span className="wire"><b className="pulse" /></span>
      <span className="node ai"><i />Free AI</span>
      <span className="route-label">{label}</span>
    </div>
  );
}

function Sources({ citations }) {
  const [open, setOpen] = useState(null);
  if (!citations?.length) return null;
  return (
    <div className="sources">
      {citations.map((c) => (
        <div key={c.index} className="source">
          <button className="chip" onClick={() => setOpen(open === c.index ? null : c.index)} aria-expanded={open === c.index}>
            [{c.index}] {c.title || c.doc_id}
          </button>
          {open === c.index && <div className="snippet">
            {c.image_url && <a className="source-image-link" href={c.url || c.image_url} target="_blank" rel="noreferrer">
              <img className="source-image" src={c.image_url} alt={`Image from ${c.title || "web source"}`} loading="lazy"
                referrerPolicy="no-referrer" onError={(e) => { e.currentTarget.closest(".source-image-link")?.remove(); }} />
            </a>}
            <p>{c.snippet}</p>{c.url && <a href={c.url} target="_blank" rel="noreferrer">Open source</a>}
          </div>}
        </div>
      ))}
    </div>
  );
}

function Message({ m }) {
  const [saved, setSaved] = useState(false);
  const [highlighted, setHighlighted] = useState({});
  const [audioFiles, setAudioFiles] = useState([]);
  const [ttsBusy, setTtsBusy] = useState(false);
  const [ttsErr, setTtsErr] = useState("");
  useEffect(() => {
    if (m.streaming) return;
    const blocks = [...m.content.matchAll(/```([^\n`]*)\n([\s\S]*?)```/g)];
    if (!blocks.length) { setHighlighted({}); return; }
    const infos = blocks.map((match) => match[1].trim().split(/\s+/, 1)[0] || "");
    const payload = blocks.map((match, i) => `${infos[i]}\0${match[2]}`);
    let active = true;
    api.highlightCode(payload).then((result) => {
      if (!active) return;
      const map = {};
      blocks.forEach((match, i) => { map[`${infos[i]}\0${match[2]}`] = result.html?.[i] || ""; });
      setHighlighted(map);
    }).catch(() => { if (active) setHighlighted({}); });
    return () => { active = false; };
  }, [m.content, m.streaming]);
  if (m.role === "user") return <div className="msg user">{m.content}</div>;
  const src = m.meta?.source;
  const badge =
    src === "database" ? "From your data" : src === "mixed" ? "Your data + web" : src === "web" ? "Web sources" : src === "search" ? "Fast search · your data" : src === "cache" ? "Saved answer" : src === "ai" ? `AI · ${m.meta.provider}` : src === "local" ? "Instant reply" : src === "file" ? (m.meta.provider === "pdf" ? "PDF" : m.meta.provider === "voicestudio" ? "Audio · VoiceStudio" : `Image · ${m.meta.provider === "local" ? "own AI" : m.meta.provider}${m.meta.style ? ` · ${m.meta.style}` : ""}`) : src === "none" ? "Not found" : null;

  const kind = src === "file" ? (m.meta.provider === "pdf" ? "kind-pdf" : m.meta.provider === "voicestudio" ? "kind-audio" : "kind-image") : "";

  async function save() {
    await api.saveQA({ question: m.question, answer: m.content });
    setSaved(true);
  }

  async function listen() {
    if (ttsBusy || !m.content) return;
    setTtsBusy(true); setTtsErr("");
    try {
      const r = await api.voiceSpeech({ text: m.content, plain_text: true });
      setAudioFiles(r.files || []);
    } catch (e) { setTtsErr(e.message); }
    setTtsBusy(false);
  }

  const markdown = new MarkdownIt({
    html: false,
    linkify: true,
    breaks: true,
    highlight: (code, info) => {
      const lang = (info || "").trim().split(/\s+/, 1)[0] || "";
      return highlighted[`${lang}\0${code}`] || "";
    },
  });
  const rendered = !m.streaming && m.content
    ? markdown.render(m.content)
    : "";

  return (
    <div className={`msg bot ${src || ""} ${kind}`}>
      {badge && <span className={`badge ${src === "search" || src === "local" ? "database" : src} ${kind}`}>{badge}{m.meta?.note?.startsWith("answered offline") ? " · offline" : ""}</span>}
      <div className="text">
        {rendered ? <div className="markdown" dangerouslySetInnerHTML={{ __html: rendered }} /> : m.content}
        {m.streaming && <span className="caret" />}
        {!m.content && m.streaming && <span className="dots"><i /><i /><i /></span>}
      </div>
      {m.error && <p className="error">{m.error}</p>}
      {(m.files || m.meta?.files || []).map((f) => <FileCard key={f.id} f={f} />)}
      {audioFiles.map((f) => <FileCard key={f.id} f={f} />)}
      {ttsErr && <p className="error">{ttsErr}</p>}
      <Sources citations={m.meta?.citations} />
      {!m.streaming && m.content && (
        <div className="row">
          {src !== "file" && !audioFiles.length && (
            <button type="button" className="link" onClick={listen} disabled={ttsBusy}>
              {ttsBusy ? "Generating audio…" : "Listen"}
            </button>
          )}
          {src === "ai" && m.question && (
            <button type="button" className="link" onClick={save} disabled={saved}>
              {saved ? "Saved to my data" : "Save to my data"}
            </button>
          )}
        </div>
      )}
    </div>
  );
}

function History({ current, onOpen, onNew, refresh }) {
  const [items, setItems] = useState([]);
  useEffect(() => { api.conversations().then(setItems).catch(() => {}); }, [refresh]);
  return (
    <aside className="history" aria-label="Chat history">
      <button className="btn small" onClick={onNew}>New chat</button>
      <ul>
        {items.map((c) => (
          <li key={c.id} className={c.id === current ? "on" : ""}>
            <button className="hist-item" onClick={() => onOpen(c.id)} title={c.title}>{c.title || "Untitled"}</button>
            <button className="icon tiny" aria-label="Delete chat" onClick={async () => {
              if (!confirm("Delete this chat?")) return;
              await api.deleteConversation(c.id);
              setItems((s) => s.filter((x) => x.id !== c.id));
              if (c.id === current) onNew();
            }}>×</button>
          </li>
        ))}
        {items.length === 0 && <li className="muted small">Your chats appear here.</li>}
      </ul>
    </aside>
  );
}

export default function Chat() {
  const [msgs, setMsgs] = useState([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [phase, setPhase] = useState("idle");
  const [convId, setConvId] = useState(null);
  const [refresh, setRefresh] = useState(0);
  const [webSearch, setWebSearch] = useState(() => {
    try { return localStorage.getItem("webSearch") === "1"; } catch { return false; }
  });
  const endRef = useRef(null);
  const [fast, setFast] = useState(() => {
    try { return localStorage.getItem("fastSearch") === "1"; } catch { return false; }
  });
  const toggleFast = (v) => {
    setFast(v);
    try { localStorage.setItem("fastSearch", v ? "1" : "0"); } catch { /* ignore */ }
  };

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [msgs]);

  async function open(id) {
    if (busy) return;
    const c = await api.conversation(id);
    setConvId(id);
    setPhase("idle");
    setMsgs(c.messages.map((m) => ({ role: m.role, content: m.content, meta: m.meta, error: m.error })));
  }

  function newChat() {
    if (busy) return;
    setConvId(null);
    setMsgs([]);
    setPhase("idle");
  }

  async function send() {
    const q = input.trim();
    if (!q || busy) return;
    setMsgs((m) => [...m, { role: "user", content: q }, { role: "assistant", content: "", streaming: true, question: q }]);
    setInput("");
    setBusy(true);
    setPhase("searching");
    const patch = (fn) => setMsgs((m) => [...m.slice(0, -1), fn(m[m.length - 1])]);
    try {
      await streamChat({ question: q, mode: fast ? "search" : "ai", web_search: !fast && webSearch, conversation_id: convId }, (ev) => {
        if (ev.type === "meta") {
          if (ev.conversation_id && ev.conversation_id !== convId) { setConvId(ev.conversation_id); setRefresh((x) => x + 1); }
          if (!ev.source) return;
          setPhase(ev.source === "search" ? "database" : ev.source === "none" ? "idle" : ev.source);
          patch((x) => ({ ...x, meta: ev }));
        } else if (ev.type === "token") {
          patch((x) => ({ ...x, content: x.content + ev.text }));
        } else if (ev.type === "file") {
          setPhase("file");
          patch((x) => ({ ...x, files: [...(x.files || []), ev.file] }));
        } else if (ev.type === "error") {
          setPhase("idle");
          patch((x) => ({ ...x, error: ev.message }));
        }
      });
    } catch (e) {
      setPhase("idle");
      patch((x) => ({ ...x, error: `${e.message}. Check the Backend connection panel.` }));
    }
    patch((x) => ({ ...x, streaming: false }));
    setBusy(false);
  }

  return (
    <div className="chat-wrap">
      <History current={convId} onOpen={open} onNew={newChat} refresh={refresh} />
      <section className="chat">
        <header className="chat-head">
          <h1>Ask my data</h1>
          <Route phase={phase} />
        </header>
        <div className="thread">
          {msgs.length === 0 && (
            <div className="empty">
              <h2>Ask anything, in English, Hindi or Hinglish. Your own records are searched first.</h2>
              <p>If the answer isn’t there, your free AI providers take over, and each answer shows where it came from.</p>
              <p className="muted small">It can also make files: try “green theme mein leave policy ki PDF bana do”, “iski PDF bana do” after an answer, or “cartoon style mein ek office ki image banao” (add “online” to use an online service instead of your own AI).</p>
            </div>
          )}
          {msgs.map((m, i) => (
            <Message key={i} m={m} />
          ))}
          <div ref={endRef} />
        </div>
        <form
          className="composer"
          onSubmit={(e) => {
            e.preventDefault();
            send();
          }}
        >
          <textarea
            rows={1}
            value={input}
            placeholder="Type a question"
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                send();
              }
            }}
          />
          <button className="btn" disabled={busy || !input.trim()}>Ask</button>
        </form>
        <label className="check" style={{ marginBottom: 12 }}>
          <input type="checkbox" checked={fast} onChange={(e) => toggleFast(e.target.checked)} />
          Fast search: show matching records straight from my data, no AI (instant)
        </label>
        <label className="check" style={{ marginBottom: 12 }} title={fast ? "Turn off Fast search to use the web." : "Public web pages are fetched for this question."}>
          <input type="checkbox" checked={webSearch} disabled={fast} onChange={(e) => {
            setWebSearch(e.target.checked);
            try { localStorage.setItem("webSearch", e.target.checked ? "1" : "0"); } catch { /* ignore */ }
          }} />
          Search the web too (slower; includes linked sources)
        </label>
      </section>
    </div>
  );
}
