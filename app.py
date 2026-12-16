import base64
import io
import pandas as pd
import streamlit as st
from data import load_data, UseCaseIndex, brief
from query_engine import run_query, show_table
from searchbox import searchbox
from voice import transcribe, groq_key

st.set_page_config(page_title="Intelligent Usecase Search Agent", page_icon="🔎", layout="wide")
st.markdown("""<style>
.hero{background:linear-gradient(90deg,#1B4965,#2F7BA3);padding:1.6rem 2rem;border-radius:14px;color:#fff;margin-bottom:1rem}
.hero h1{margin:0;font-size:2rem;color:#fff}.hero p{margin:.3rem 0 0;font-size:1.15rem;color:#D6E6F0}
</style>
<div class="hero"><h1>🔎 Intelligent Usecase Search Agent</h1>
<p><b>Don't scroll. Just ask.</b> Find my use case, in plain English.</p></div>""", unsafe_allow_html=True)


def secret(name, default=""):
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


# ---------- sidebar ----------
with st.sidebar:
    st.header("Settings")
    up = st.file_uploader("Use your own tracker (.xlsx)", type="xlsx",
                          help="Must follow the same layout as the sample: sheet 'Use Case Tracker', headers on row 2.")
    k = st.slider("Max matches to show", 3, 30, 10)
    model = st.text_input("LLM model", secret("LLM_MODEL", "ollama/llama3.1:8b"),
                          help="ollama/... runs fully on your machine (recommended for confidential data).")
    base_url = st.text_input("Local LLM URL (Ollama)", secret("OLLAMA_URL", "http://localhost:11434"))
    api_key = st.text_input("LLM API key", secret("LLM_API_KEY", ""), type="password",
                            help="Not needed for local ollama/ models. Cloud keys send your questions and matched records to that provider.")
    local = model.startswith("ollama/")
    st.caption("Local mode: data stays on this machine." if local else "Cloud mode: data is sent to the LLM provider.")
    stt_key = groq_key(secret("STT_API_KEY"), api_key, model)
    st.caption("Voice: recordings are sent to Groq." if stt_key else "Voice: recordings are transcribed by this app itself.")


SP_CFG = dict(tenant=secret("SP_TENANT_ID"), client_id=secret("SP_CLIENT_ID"), secret=secret("SP_CLIENT_SECRET"),
              hostname=secret("SP_HOSTNAME"), site_path=secret("SP_SITE_PATH"), list_name=secret("SP_LIST_NAME"))
use_sp = all(SP_CFG.values()) and not up
with st.sidebar:
    st.caption(f"Data source: {'SharePoint list (live)' if use_sp else 'Excel file'}")
    if use_sp and st.button("Refresh from SharePoint"):
        st.cache_data.clear()
        st.rerun()


@st.cache_data(ttl=600, show_spinner="Loading data...")
def get_df(file_bytes, use_sp, cfg):
    if file_bytes:
        return load_data(io.BytesIO(file_bytes))
    if use_sp:
        from sharepoint import load_sharepoint
        return load_sharepoint(**cfg)
    return load_data()


try:
    df = get_df(up.getvalue() if up else None, use_sp, SP_CFG)
except Exception as e:
    st.error(f"Could not load the data: {e}")
    st.stop()


@st.cache_resource(show_spinner=False)
def get_index(n, sig):
    return UseCaseIndex(df)


index = get_index(len(df), int(pd.util.hash_pandas_object(df.astype(str)).sum()))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Use cases", len(df))
c2.metric("In production / BAU", int(df["Current Phase"].str.contains("Production").sum()))
c3.metric("Agentic / GenAI", int(df["Use Case Type"].str.contains("Agentic|GenAI").sum()))
c4.metric("SOX use cases", int(df["Compliance"].str.contains("SOX", regex=False).sum() - df["Compliance"].str.contains("Non-SOX", regex=False).sum()))


# ---------- question box (typed, spoken or from an example) ----------
state = st.session_state
for name, value in (("text", ""), ("asked", ""), ("rev", 0)):
    state.setdefault(name, value)


def ask_question(question, replace_box=True):
    state.text = state.asked = question.strip()
    if replace_box:
        state.rev += 1


def on_submit():
    ask_question(state.searchbox.submit or "", replace_box=False)
    if not state.asked:
        state.empty = True


def on_audio():
    state.audio = state.searchbox.audio


def on_clear():
    state.text = state.asked = ""
    state.rev += 1


EXAMPLES = ["Which use cases post invoices in SAP using OCR?", "Show Finance use cases in Production",
            "Use cases that use Salesforce and SAP Q2C", "How many use cases per business unit?"]
st.write("**Try an example:**")
cols = st.columns(len(EXAMPLES))
for i, ex in enumerate(EXAMPLES):
    cols[i].button(ex, key=f"ex{i}", use_container_width=True, on_click=ask_question, args=(ex,))

clip = state.pop("audio", None)
if clip:
    try:
        with st.spinner("Converting speech to text..."):
            mime = clip.get("mime", "audio/webm").split(";")[0]
            text = transcribe(base64.b64decode(clip["b64"]), stt_key, secret("STT_MODEL", "whisper-large-v3-turbo"),
                              secret("STT_LOCAL_SIZE", "base"), mime)
        if text:
            ask_question(text)
        else:
            state.rev += 1
            st.warning("I could not hear any speech. Please try again.")
    except Exception as e:
        state.rev += 1
        st.warning(f"Voice input failed. You can still type your question.\n\n{e}")

searchbox(state.text, state.rev, on_submit, on_audio, on_clear)


# ---------- meaning-based search (only when there is no exact match) ----------
@st.cache_data(ttl=600, show_spinner=False)
def smart_search(question, pool_ids, data_sig, model, _api_key, base_url):
    from agent import search_terms, semantic_answer
    terms = search_terms(question, list(df.columns), model, _api_key, base_url)
    found = index.search(f"{question} {terms}", k=len(df))
    found = found[found["Use Case ID"].isin(pool_ids)].head(16)
    if len(found) < 16:  # top up so the model can still judge rows that share no words with the question
        rest = df[df["Use Case ID"].isin(pool_ids) & ~df["Use Case ID"].isin(found["Use Case ID"])]
        found = pd.concat([found, rest.head(16 - len(found))])
    records = "\n".join(brief(r, 220, question) for _, r in found.iterrows())
    out = semantic_answer(question, records, model, _api_key, base_url)
    out["ids"] = [i for i in out["ids"] if i in set(found["Use Case ID"])]  # never show an invented ID
    return out


def show_rows(table, rows):
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.download_button("⬇️ Download table (CSV)", table.to_csv(index=False), "uclens_results.csv", "text/csv")
    if rows is not None:
        st.subheader("📄 Details")
        for _, r in rows.head(10).iterrows():
            with st.expander(f"{r['Use Case ID']}  |  {r['Use Case Name']}"):
                st.write(r["Description (As-Is Process & Automation Scope)"])
                st.caption(f"Technical: {r['Key Technical Components (T-codes / OCR / AI)']}")


q = state.asked
if q:
    res = run_query(index, q, limit=k)
    smart = None
    if res.approx and (api_key or local):
        pool = res.pool if res.pool is not None else df
        try:
            with st.spinner("No exact match. Searching by meaning..."):
                smart = smart_search(q, tuple(pool["Use Case ID"]), int(pd.util.hash_pandas_object(df.astype(str)).sum()),
                                     model, api_key, base_url if local else "")
        except Exception as e:
            st.warning(f"Meaning-based search is unavailable (check the API key and model name), so keyword matches are shown.\n\n{e}")

    st.subheader("✅ Answer")
    if res.note:
        st.info(res.note)
    if smart is not None:
        if smart["ids"]:
            rows = df.set_index("Use Case ID", drop=False).loc[smart["ids"]].reset_index(drop=True).head(k)
            st.caption("No exact match. These are matched by meaning, so please check them; the list may not be complete.")
            st.markdown(smart["answer"])
            show_rows(show_table(rows), rows)
        else:
            st.markdown("**No result found in the use case tracker details.**")
    else:
        if res.approx and res.table is not None:
            st.caption("No exact match. These are the closest keyword matches.")
        st.markdown(res.answer)
        if res.kind == "none":
            st.caption("Tips: name an application (SAP, Salesforce), a T-code (MIRO), a business unit, a phase, or ask 'how many use cases per business unit?'")
        if res.table is not None and len(res.table):
            show_rows(res.table, res.rows if res.kind in ("semantic", "list", "rank") else None)
elif state.pop("empty", False):
    st.warning("Please type or speak a question first.")
