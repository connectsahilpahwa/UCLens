"""Speech-to-text for the mic. Groq Whisper (free tier) when a Groq key is available, otherwise a local Whisper model."""
import io
import requests

GROQ_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
# Domain words help Whisper spell tracker terms correctly
HINT = ("Questions about an automation use case tracker: use cases, Process Owner, Process SME, developer, business unit, "
        "SOX, GxP, GDPR, SAP, Salesforce, ServiceNow, UiPath, OCR, IDP, agentic, GenAI, RPA, FTE, MIRO, IA.014.")


class VoiceUnavailable(RuntimeError):
    pass


def groq_key(stt_key: str, llm_key: str, model: str) -> str:
    """Key to use for cloud transcription, or '' to transcribe locally. Local (ollama) mode never borrows the LLM key."""
    if stt_key:
        return stt_key
    if llm_key and not model.startswith("ollama/") and (model.startswith("groq/") or llm_key.startswith("gsk_")):
        return llm_key
    return ""


EXT = {"audio/webm": "webm", "audio/mp4": "mp4", "audio/ogg": "ogg", "audio/wav": "wav"}


def _groq(audio: bytes, key: str, stt_model: str, mime: str) -> str:
    r = requests.post(GROQ_URL, headers={"Authorization": f"Bearer {key}"},
                      files={"file": (f"question.{EXT.get(mime, 'webm')}", audio, mime)},
                      data={"model": stt_model, "language": "en", "temperature": "0", "prompt": HINT}, timeout=60)
    r.raise_for_status()
    return r.json().get("text", "")


_local_models = {}


def _local(audio: bytes, size: str) -> str:
    try:
        from faster_whisper import WhisperModel
    except ImportError as e:
        raise VoiceUnavailable("Voice needs a Groq API key (set STT_API_KEY in Secrets) or, for on-machine "
                               "transcription, run: pip install faster-whisper") from e
    if size not in _local_models:
        _local_models[size] = WhisperModel(size, device="cpu", compute_type="int8")
    segments, _ = _local_models[size].transcribe(io.BytesIO(audio), language="en", initial_prompt=HINT, vad_filter=True)
    return " ".join(s.text.strip() for s in segments)


def transcribe(audio: bytes, key: str = "", stt_model: str = "whisper-large-v3-turbo", local_size: str = "base",
               mime: str = "audio/webm") -> str:
    text = _groq(audio, key, stt_model, mime) if key else _local(audio, local_size)
    return " ".join(text.split()).rstrip(" .")
