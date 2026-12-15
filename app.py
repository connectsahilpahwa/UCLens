import io
import re
import pandas as pd
import streamlit as st
from data import load_data, UseCaseIndex, SHOW_COLS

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
    k = st.slider("Results to show", 3, 10, 5)
    model = st.text_input("LLM model", secret("LLM_MODEL", "ollama/llama3.1:8b"),
                          help="ollama/... runs fully on your machine (recommended for confidential data).")
    base_url = st.text_input("Local LLM URL (Ollama)", secret("OLLAMA_URL", "http://localhost:11434"))
    api_key = st.text_input("LLM API key", secret("LLM_API_KEY", ""), type="password",
                            help="Not needed for local ollama/ models. Cloud keys send your questions and matched records to that provider.")
    local = model.startswith("ollama/")
    st.caption("Local mode: data stays on this machine." if local else "Cloud mode: data is sent to the LLM provider.")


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

EXAMPLES = ["Which use cases post invoices in SAP using OCR?", "Show Finance use cases in Production",
            "Use cases that use Salesforce and SAP Q2C", "How many use cases per business unit?"]
st.write("**Try an example:**")
cols = st.columns(len(EXAMPLES))
if "q" not in st.session_state:
    st.session_state.q = ""
for i, ex in enumerate(EXAMPLES):
    if cols[i].button(ex, key=f"ex{i}", use_container_width=True):
        st.session_state.q = ex
        st.session_state.go = True

q = st.text_input("Ask about any use case", key="q", placeholder="e.g. Which GxP use cases use OCR and who owns them?")
go = st.button("🔎 Find use cases", type="primary") or st.session_state.pop("go", False)

if "hist" not in st.session_state:
    st.session_state.hist = []

if go and q.strip():
    res = index.search(q, k=k)
    st.subheader("🤖 Agent answer")
    if api_key or local:
        try:
            from agent import ask
            history = "\n".join(f"Q: {a}\nA: {b[:300]}" for a, b in st.session_state.hist[-2:])
            with st.spinner("Agent is searching the tracker..."):
                ans = ask(index, q, history, model, api_key, base_url if local else "")
            st.session_state.hist.append((q, ans))
            st.markdown(ans)
        except Exception as e:
            st.warning(f"The AI agent hit a problem (check the API key and model name, or Ollama if you use a local model). Showing search results only.\n\n{e}")
    else:
        st.info("No LLM key set, so showing ranked search results only. Add a free key in the sidebar to enable the agent.")
    is_agg = bool(re.search(r"\b(how many|count|number of|total|breakdown|distribution|per)\b", q, re.I))
    show = True
    if is_agg:
        st.caption("This looks like a counting question: the answer above comes from an exact count of the tracker. "
                   "Keyword matches are not meaningful here, so they are hidden by default.")
        show = st.checkbox("Show keyword matches anyway", value=False)
    if show:
        st.subheader("📋 Top matching use cases")
        if res.empty:
            st.write("No matches. Try different words (application, T-code, process, business unit).")
        else:
            st.dataframe(res[["Match Score"] + [c for c in SHOW_COLS if c in res.columns]], hide_index=True, use_container_width=True)
            for _, r in res.iterrows():
                with st.expander(f"{r['Use Case ID']}  |  {r['Use Case Name']}"):
                    st.write(r["Description (As-Is Process & Automation Scope)"])
                    st.caption(f"Technical: {r['Key Technical Components (T-codes / OCR / AI)']}")
elif go:
    st.warning("Please type a question first.")
