"""One search box with the mic and the clear (x) button inside it."""
import streamlit as st

_HTML = """
<label for="q">Ask about any use case</label>
<div class="box">
  <input id="q" type="text" autocomplete="off" placeholder="e.g. Which GxP use cases use OCR and who owns them?">
  <button id="clear" type="button" title="Clear" aria-label="Clear the text">&#10005;</button>
  <button id="mic" type="button" title="Speak your question" aria-label="Speak your question">
    <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round">
      <rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/></svg>
  </button>
</div>
<div id="status" role="status"></div>
<button id="find" type="button">&#128270; Find use cases</button>
"""

_CSS = """
:host { font-family: var(--st-font, sans-serif); color: var(--st-text-color, #1B4965); }
label { font-size: .875rem; display: block; margin-bottom: .35rem; }
.box { display: flex; align-items: center; gap: .25rem; padding: 0 .4rem; border: 1px solid transparent;
       border-radius: .5rem; background: var(--st-secondary-background-color, #EAF2F7); }
.box:focus-within { border-color: var(--st-primary-color, #2F7BA3); }
input { flex: 1; min-width: 0; border: 0; outline: 0; background: transparent; color: inherit; font: inherit;
        font-size: 1rem; padding: .75rem .5rem; }
.box button { border: 0; background: transparent; color: inherit; cursor: pointer; width: 2.25rem; height: 2.25rem;
              border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 1rem; }
.box button:hover { background: rgba(127,127,127,.18); }
.box button[hidden] { display: none; }
#mic.on { background: #C9384B; color: #fff; animation: pulse 1.2s infinite; }
@keyframes pulse { 50% { opacity: .55; } }
#status { font-size: .85rem; min-height: 1.3rem; padding-top: .2rem; opacity: .8; }
#find { font: inherit; cursor: pointer; border: 0; border-radius: .5rem; padding: .55rem 1rem; color: #fff;
        background: var(--st-primary-color, #2F7BA3); }
"""

_JS = """
export default function ({ data, parentElement, setTriggerValue }) {
  const $ = (s) => parentElement.querySelector(s);
  const input = $("#q"), clear = $("#clear"), mic = $("#mic"), status = $("#status"), find = $("#find");
  const showClear = () => { clear.hidden = !input.value; };

  if (input.dataset.rev !== String(data.rev)) {   // new text from Python (speech, example, clear)
    input.value = data.text;
    input.dataset.rev = String(data.rev);
    status.textContent = "";
  }
  showClear();

  const submit = () => setTriggerValue("submit", input.value);
  input.oninput = showClear;
  input.onkeydown = (e) => { if (e.key === "Enter") submit(); };
  find.onclick = submit;
  clear.onclick = () => { input.value = ""; showClear(); status.textContent = ""; input.focus(); setTriggerValue("clear", true); };

  mic.onclick = async () => {
    if (mic.recorder) { mic.recorder.stop(); return; }           // second click = stop
    if (!navigator.mediaDevices || !window.MediaRecorder) {
      status.textContent = "This browser cannot record audio. Please type your question."; return;
    }
    let stream;
    try { stream = await navigator.mediaDevices.getUserMedia({ audio: true }); }
    catch (e) { status.textContent = "Microphone blocked. Allow it from the icon in the address bar."; return; }
    const rec = new MediaRecorder(stream), chunks = [];
    mic.recorder = rec;
    const limit = setTimeout(() => rec.state === "recording" && rec.stop(), 30000);
    rec.ondataavailable = (e) => chunks.push(e.data);
    rec.onstop = () => {
      clearTimeout(limit);
      stream.getTracks().forEach((t) => t.stop());
      mic.recorder = null; mic.classList.remove("on"); mic.title = "Speak your question";
      status.textContent = "Converting speech to text...";
      const reader = new FileReader();
      reader.onload = () => setTriggerValue("audio", { b64: reader.result.split(",")[1], mime: rec.mimeType });
      reader.readAsDataURL(new Blob(chunks, { type: rec.mimeType }));
    };
    rec.start();
    mic.classList.add("on"); mic.title = "Stop";
    status.textContent = "Listening... click the mic again when you finish.";
  };
}
"""

_component = st.components.v2.component("usecase_searchbox", html=_HTML, css=_CSS, js=_JS)


def searchbox(text: str, rev: int, on_submit, on_audio, on_clear):
    """Draw the box. `rev` changes whenever Python wants to replace the text."""
    return _component(key="searchbox", data={"text": text, "rev": rev}, on_submit_change=on_submit,
                      on_audio_change=on_audio, on_clear_change=on_clear)
