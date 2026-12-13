import { useEffect, useState } from "react";
import { api } from "./api.js";
import { FileCard } from "./Files.jsx";

const AUDIO_ACCEPT = ".wav,.mp3,.m4a,.ogg,.opus,.flac,.aac,.webm,.mp4";
const SPEED_OPTIONS = [0.75, 1.0, 1.25, 1.5];

export default function VoiceStudioPanel() {
  const [status, setStatus] = useState(null);
  const [voices, setVoices] = useState([]);
  const [voiceErr, setVoiceErr] = useState("");
  const [connOpen, setConnOpen] = useState(false);

  // Connection / defaults form
  const [cfgForm, setCfgForm] = useState({
    url: "http://localhost:3900",
    api_key: "",
    default_model: "tts-1",
    default_voice: "alloy",
    response_format: "wav",
  });
  const [cfgBusy, setCfgBusy] = useState(false);
  const [cfgMsg, setCfgMsg] = useState("");

  // Text-to-speech form
  const [tts, setTts] = useState({ text: "", voice: "alloy", model: "tts-1", response_format: "wav", speed: 1.0 });
  const [ttsBusy, setTtsBusy] = useState(false);
  const [ttsErr, setTtsErr] = useState("");
  const [audioFiles, setAudioFiles] = useState([]);

  // Transcription form
  const [asrLang, setAsrLang] = useState("");
  const [asrFmt, setAsrFmt] = useState("json");
  const [asrBusy, setAsrBusy] = useState(false);
  const [asrErr, setAsrErr] = useState("");
  const [asrRes, setAsrRes] = useState(null);
  const [asrText, setAsrText] = useState("");
  const [asrMsg, setAsrMsg] = useState("");
  const [dropOver, setDropOver] = useState(false);

  // Profile creation (clone / design)
  const [prof, setProf] = useState({ name: "", kind: "clone", ref_text: "", description: "", language: "" });
  const [profAudio, setProfAudio] = useState(null);
  const [profBusy, setProfBusy] = useState(false);
  const [profMsg, setProfMsg] = useState("");
  const [profErr, setProfErr] = useState("");

  async function refresh() {
    setVoiceErr("");
    try {
      const s = await api.voiceStatus();
      setStatus(s);
      setCfgForm((prev) => ({
        ...prev,
        url: s.url || "http://localhost:3900",
        default_model: s.default_model || "tts-1",
        default_voice: s.default_voice || "alloy",
        response_format: s.response_format || "wav",
      }));
      setTts((prev) => ({
        ...prev,
        voice: prev.voice || s.default_voice || "alloy",
        model: prev.model || s.default_model || "tts-1",
        response_format: s.response_format || "wav",
      }));
      if (s.health?.ok) {
        try {
          const v = await api.voiceVoices();
          setVoices(v.voices || []);
        } catch (e) {
          setVoiceErr(e.message);
        }
      } else {
        setVoices([]);
      }
    } catch (e) {
      setVoiceErr(e.message);
    }
  }

  useEffect(() => {
    refresh();
    api.voiceAudio().then(setAudioFiles).catch(() => {});
  }, []);

  async function saveSettings(e) {
    e.preventDefault();
    setCfgBusy(true); setCfgMsg("");
    try {
      const payload = {
        url: cfgForm.url,
        default_model: cfgForm.default_model,
        default_voice: cfgForm.default_voice,
        response_format: cfgForm.response_format,
      };
      if (cfgForm.api_key !== "") payload.api_key = cfgForm.api_key;
      const r = await api.saveVoiceSettings(payload);
      setStatus((prev) => ({ ...prev, ...r }));
      setCfgForm((prev) => ({ ...prev, api_key: "" }));
      setCfgMsg(r.health?.ok ? "Saved and connected to VoiceStudio." : `Saved. ${r.health?.error || "VoiceStudio is not reachable yet."}`);
      if (r.health?.ok) {
        const v = await api.voiceVoices().catch(() => ({ voices: [] }));
        setVoices(v.voices || []);
      }
    } catch (e2) {
      setCfgMsg(e2.message);
    }
    setCfgBusy(false);
  }

  async function clearApiKey() {
    setCfgBusy(true); setCfgMsg("");
    try {
      const r = await api.saveVoiceSettings({ api_key: "" });
      setStatus((prev) => ({ ...prev, ...r }));
      setCfgMsg("API key cleared.");
    } catch (e2) {
      setCfgMsg(e2.message);
    }
    setCfgBusy(false);
  }

  async function speak(e) {
    e.preventDefault();
    if (!tts.text.trim()) return;
    setTtsBusy(true); setTtsErr("");
    try {
      const r = await api.voiceSpeech({ ...tts, plain_text: false });
      setAudioFiles((prev) => [...(r.files || []), ...prev]);
    } catch (e2) {
      setTtsErr(e2.message);
    }
    setTtsBusy(false);
  }

  async function removeAudio(f) {
    if (!window.confirm(`Delete ${f.name}?`)) return;
    try {
      await api.deleteVoiceAudio(f.id);
      setAudioFiles((prev) => prev.filter((x) => x.id !== f.id));
    } catch (e2) {
      setTtsErr(e2.message);
    }
  }

  async function handleTranscribe(file) {
    setAsrBusy(true); setAsrErr(""); setAsrMsg(""); setAsrRes(null);
    try {
      const r = await api.voiceTranscribe(file, { language: asrLang, response_format: asrFmt });
      setAsrRes(r);
      setAsrText(r.text || "");
    } catch (e2) {
      setAsrErr(e2.message);
    }
    setAsrBusy(false);
  }

  async function saveTranscriptToData() {
    if (!asrText.trim()) return;
    try {
      const r = await api.ingestText({ title: asrRes?.filename || "Voice transcript", text: asrText });
      setAsrMsg(`Added to my data (“${r.namespace}”, ${r.chunks} pieces). You can now ask about it in Ask.`);
    } catch (e2) {
      setAsrMsg(e2.message);
    }
  }

  function downloadTranscript() {
    const ext = asrFmt === "srt" || asrFmt === "vtt" ? asrFmt : "txt";
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([asrText], { type: "text/plain;charset=utf-8" }));
    a.download = (asrRes?.filename || "transcript").replace(/\.[^.]+$/, "") + "." + ext;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  async function createProfile(e) {
    e.preventDefault();
    setProfBusy(true); setProfErr(""); setProfMsg("");
    try {
      const r = await api.voiceCreateProfile({ ...prof, ref_audio: prof.kind === "clone" ? profAudio : null });
      const createdId = r.voice_id || r.id || r.name || prof.name;
      setProfMsg(`Created voice profile “${createdId}”.`);
      setProf({ name: "", kind: prof.kind, ref_text: "", description: "", language: "" });
      setProfAudio(null);
      const v = await api.voiceVoices().catch(() => null);
      if (v?.voices) setVoices(v.voices);
    } catch (e2) {
      setProfErr(e2.message);
    }
    setProfBusy(false);
  }

  const online = Boolean(status?.health?.ok);
  const voiceList = voices.length ? voices : [
    { id: cfgForm.default_voice || "alloy", name: `${cfgForm.default_voice || "alloy"} (default)`, kind: "alias" },
    { id: "echo", name: "echo", kind: "alias" },
    { id: "nova", name: "nova", kind: "alias" },
  ];

  return (
    <div className="stack">
      <div className="status-box voice-status" role="status" aria-live="polite">
        <div className="row" style={{ justifyContent: "space-between" }}>
          <div>
            <strong>VoiceStudio backend:</strong>{" "}
            <span className={`tag ${online ? "live" : ""}`}>
              {!status ? "Checking…" : online ? `Connected (${status.url})` : `Offline (${status.url})`}
            </span>
            {status?.has_api_key && <span className="hint small" style={{ marginLeft: 8 }}>Key: {status.masked_key}</span>}
          </div>
          <div className="row">
            <button type="button" className="btn small ghost" onClick={refresh}>Refresh</button>
            <button type="button" className="btn small ghost" aria-expanded={connOpen} onClick={() => setConnOpen((o) => !o)}>
              {connOpen ? "Hide settings" : "VoiceStudio settings"}
            </button>
          </div>
        </div>
        {status && !online && (
          <p className="hint small">
            Start <a href="https://github.com/debpalash/VoiceStudio" target="_blank" rel="noreferrer">VoiceStudio</a> locally on port <code>3900</code> (or configure a remote VoiceStudio URL &amp; Bearer key in settings).{" "}
            {status.health?.error && <span className="warn">{status.health.error}</span>}
          </p>
        )}
        {voiceErr && <p className="error small">{voiceErr}</p>}
      </div>

      {connOpen && (
        <form className="section-box" onSubmit={saveSettings}>
          <strong>VoiceStudio connection &amp; defaults</strong>
          <div className="grid2">
            <label>Backend URL
              <input
                type="url"
                required
                value={cfgForm.url}
                onChange={(e) => setCfgForm((x) => ({ ...x, url: e.target.value }))}
                placeholder="http://localhost:3900"
                autoCorrect="off"
                autoCapitalize="none"
                spellCheck={false}
              />
            </label>
            <label>API key (optional for localhost)
              <input
                type="password"
                value={cfgForm.api_key}
                onChange={(e) => setCfgForm((x) => ({ ...x, api_key: e.target.value }))}
                placeholder={status?.has_api_key ? `Saved (${status.masked_key}) — enter to replace` : "OMNIVOICE_API_KEY if remote"}
                autoComplete="off"
              />
            </label>
          </div>
          <div className="grid3">
            <label>Default model / engine
              <input value={cfgForm.default_model} onChange={(e) => setCfgForm((x) => ({ ...x, default_model: e.target.value }))} placeholder="tts-1" />
            </label>
            <label>Default voice / profile ID
              <input value={cfgForm.default_voice} onChange={(e) => setCfgForm((x) => ({ ...x, default_voice: e.target.value }))} placeholder="alloy" />
            </label>
            <label>Default audio format
              <select value={cfgForm.response_format} onChange={(e) => setCfgForm((x) => ({ ...x, response_format: e.target.value }))}>
                {(status?.formats || ["wav", "mp3", "opus", "flac", "aac"]).map((fmt) => (
                  <option key={fmt} value={fmt}>{fmt.toUpperCase()}</option>
                ))}
              </select>
            </label>
          </div>
          <div className="row">
            <button className="btn small" disabled={cfgBusy}>{cfgBusy ? "Saving…" : "Save VoiceStudio settings"}</button>
            {status?.has_api_key && (
              <button type="button" className="btn small ghost" onClick={clearApiKey} disabled={cfgBusy}>Clear API key</button>
            )}
            {cfgMsg && <span className="hint small">{cfgMsg}</span>}
          </div>
        </form>
      )}

      <div className="studio-split">
        <div className="stack">
          <form className="stack" onSubmit={speak}>
            <h2>Generate speech</h2>
            <label>Text to speak (up to 4,096 characters)
              <textarea
                rows={5}
                required
                maxLength={4096}
                value={tts.text}
                onChange={(e) => setTts((x) => ({ ...x, text: e.target.value }))}
                placeholder="Every voice has a story. Let's tell yours."
              />
            </label>
            <div className="grid2">
              <label>Voice or saved profile
                <input
                  list="vs-voice-list"
                  value={tts.voice}
                  onChange={(e) => setTts((x) => ({ ...x, voice: e.target.value }))}
                  placeholder="alloy or profile_id"
                />
                <datalist id="vs-voice-list">
                  {voiceList.map((v) => (
                    <option key={v.id} value={v.id}>{v.name}{v.engine ? ` (${v.engine})` : ""}</option>
                  ))}
                </datalist>
              </label>
              <label>Model / engine
                <input
                  value={tts.model}
                  onChange={(e) => setTts((x) => ({ ...x, model: e.target.value }))}
                  placeholder="tts-1, tts-1-hd, omnivoice..."
                />
              </label>
            </div>
            <div className="grid2">
              <label>Format
                <select value={tts.response_format} onChange={(e) => setTts((x) => ({ ...x, response_format: e.target.value }))}>
                  {(status?.formats || ["wav", "mp3", "opus", "flac", "aac"]).map((fmt) => (
                    <option key={fmt} value={fmt}>{fmt.toUpperCase()}</option>
                  ))}
                </select>
              </label>
              <label>Speed
                <select value={tts.speed} onChange={(e) => setTts((x) => ({ ...x, speed: Number(e.target.value) }))}>
                  {SPEED_OPTIONS.map((sp) => (
                    <option key={sp} value={sp}>{sp}×</option>
                  ))}
                </select>
              </label>
            </div>
            <button className="btn" disabled={ttsBusy || !tts.text.trim()}>{ttsBusy ? "Generating speech…" : "Generate speech"}</button>
            {ttsErr && <p className="error" role="alert">{ttsErr}</p>}
          </form>

          <hr className="rule" />

          <div className="stack">
            <h2>Transcribe audio</h2>
            <div className="grid2">
              <label>Language hint (optional)
                <input value={asrLang} onChange={(e) => setAsrLang(e.target.value)} placeholder="auto (or en, hi, fr…)" />
              </label>
              <label>Output format
                <select value={asrFmt} onChange={(e) => setAsrFmt(e.target.value)}>
                  {(status?.transcribe_formats || ["json", "text", "verbose_json", "srt", "vtt"]).map((fmt) => (
                    <option key={fmt} value={fmt}>{fmt}</option>
                  ))}
                </select>
              </label>
            </div>
            <label
              className={`drop ${dropOver ? "over" : ""} ${asrBusy ? "busy" : ""}`}
              onDragOver={(e) => { e.preventDefault(); setDropOver(true); }}
              onDragLeave={() => setDropOver(false)}
              onDrop={(e) => {
                e.preventDefault(); setDropOver(false);
                if (!asrBusy && e.dataTransfer.files[0]) handleTranscribe(e.dataTransfer.files[0]);
              }}
            >
              <strong>{asrBusy ? "Transcribing audio…" : "Drop an audio/video file here, or click to choose"}</strong>
              <span className="hint">Uses VoiceStudio local Whisper ASR ({AUDIO_ACCEPT}). Add the transcript straight to My data.</span>
              <input
                type="file"
                accept={AUDIO_ACCEPT}
                hidden
                disabled={asrBusy}
                onChange={(e) => { if (e.target.files[0]) handleTranscribe(e.target.files[0]); e.target.value = ""; }}
              />
            </label>
            {asrErr && <p className="error" role="alert">{asrErr}</p>}
            {asrRes && (
              <div className="stack">
                <textarea className="mono" rows={8} value={asrText} onChange={(e) => setAsrText(e.target.value)} aria-label="Transcript text" />
                <div className="row">
                  <button type="button" className="btn small" onClick={() => navigator.clipboard.writeText(asrText)} disabled={!asrText}>Copy</button>
                  <button type="button" className="btn small ghost" onClick={downloadTranscript} disabled={!asrText}>Download</button>
                  <button type="button" className="btn small ghost" onClick={saveTranscriptToData} disabled={!asrText.trim()}>Add to my data</button>
                </div>
                {asrMsg && <p className="hint">{asrMsg}</p>}
              </div>
            )}
          </div>

          <details className="section-box">
            <summary><strong>Create voice profile (clone or design)</strong></summary>
            <form className="stack" onSubmit={createProfile}>
              <div className="grid2">
                <label>Profile name
                  <input required value={prof.name} onChange={(e) => setProf((x) => ({ ...x, name: e.target.value }))} placeholder="Narrator Alex" />
                </label>
                <label>Mode
                  <select value={prof.kind} onChange={(e) => setProf((x) => ({ ...x, kind: e.target.value }))}>
                    <option value="clone">Clone from reference audio</option>
                    <option value="design">Design from text description</option>
                  </select>
                </label>
              </div>
              {prof.kind === "clone" ? (
                <>
                  <label>Reference audio clip (authorized voices only)
                    <input type="file" accept={AUDIO_ACCEPT} required onChange={(e) => setProfAudio(e.target.files[0] || null)} />
                  </label>
                  <label>Reference transcript (optional, improves accuracy)
                    <input value={prof.ref_text} onChange={(e) => setProf((x) => ({ ...x, ref_text: e.target.value }))} placeholder="Exact words spoken in the reference clip" />
                  </label>
                </>
              ) : (
                <label>Voice description
                  <textarea rows={3} required value={prof.description} onChange={(e) => setProf((x) => ({ ...x, description: e.target.value }))} placeholder="Warm, calm baritone narrator with clear studio pacing" />
                </label>
              )}
              <label>Language (optional)
                <input value={prof.language} onChange={(e) => setProf((x) => ({ ...x, language: e.target.value }))} placeholder="en, hi…" />
              </label>
              <button className="btn small" disabled={profBusy}>{profBusy ? "Creating profile…" : "Create voice profile"}</button>
              {profErr && <p className="error small">{profErr}</p>}
              {profMsg && <p className="hint small">{profMsg}</p>}
            </form>
          </details>
        </div>

        <aside className="studio-result">
          <div className="row" style={{ justifyContent: "space-between" }}>
            <strong>Generated audio</strong>
            <span className="hint small">{audioFiles.length} saved clip{audioFiles.length === 1 ? "" : "s"}</span>
          </div>
          {audioFiles.length ? (
            <div className="stack">
              {audioFiles.map((f) => <FileCard key={f.id} f={f} onDelete={removeAudio} />)}
            </div>
          ) : (
            <p className="empty-note">Generated speech clips appear here with an inline player and download link. You can also click “Listen” on any answer in Ask.</p>
          )}
        </aside>
      </div>
    </div>
  );
}

