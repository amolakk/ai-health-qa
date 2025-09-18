import os, textwrap
import streamlit as st
from dotenv import load_dotenv
from typing import List
from langchain.docstore.document import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from openai import OpenAI

# --- Env & constants ---
load_dotenv(override=True)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL   = os.getenv("OPENAI_MODEL", "gpt-5-mini")
SYSTEM_PROMPT  = os.getenv("SYSTEM_PROMPT",
    "You are a careful health information assistant. Use only the provided "
    "context from WHO/CDC PDFs. If unsure, say you don't know and suggest "
    "consulting official guidance."
)

TOP_K = 4
MAX_CONTEXT_CHARS = 1800  # keep prompts lean for speed/cost

# --- Index loading ---
@st.cache_resource
def load_index():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    # allow_dangerous_deserialization is needed for FAISS saved by LangChain
    return FAISS.load_local("index", embeddings, allow_dangerous_deserialization=True)

def build_context(docs: List[Document]) -> str:
    blocks, total = [], 0
    for d in docs:
        meta = d.metadata or {}
        src  = os.path.basename(meta.get("source", "unknown"))
        page = meta.get("page", "n/a")
        text = (d.page_content or "").strip().replace("\n", " ")
        chunk = f"[Source: {src} | page {page}]\n{text}\n"
        if total + len(chunk) > MAX_CONTEXT_CHARS:
            break
        blocks.append(chunk)
        total += len(chunk)
    return "\n\n".join(blocks)

def call_openai(system_prompt: str, context: str, question: str) -> str:
    if not OPENAI_API_KEY:
        return "OpenAI error: Missing OPENAI_API_KEY in .env"
    client = OpenAI(api_key=OPENAI_API_KEY)
    user_prompt = textwrap.dedent(f"""
    You must answer strictly using the context. If the answer is not fully supported by the context, say you don't know.

    Context:
    {context}

    Question: {question}

Constraints: Answer in 2264 120 words, cite source filename + page in parentheses.
""").strip()

    # Build params for GPT-5 chat completions
    params = {
        "model": OPENAI_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
    }
    # GPT-5 expects max_completion_tokens (NOT max_tokens); omit temperature entirely.
    if str(OPENAI_MODEL).startswith("gpt-5"):
        params["max_completion_tokens"]=1024
    else:
        params["max_tokens"] = 300

    try:
        resp = client.chat.completions.create(**params)
        content = (resp.choices[0].message.content or "").strip()
        if not content:
            finish = getattr(resp.choices[0], "finish_reason", "unknown")
            return f"(Model returned no content; finish_reason={finish})"
        return content
    except Exception as e:
        return f"OpenAI error: {e}"

# --- UI ---
st.set_page_config(page_title="AI Health Q&A", page_icon="🩺")
st.title("🩺 AI Health Q&A (RAG)")
st.caption("Answers from your local WHO/CDC PDFs. Demo only — not medical advice.")

st.sidebar.header("Status")
st.sidebar.write(f"Model: `{OPENAI_MODEL}`")
st.sidebar.write("• Put PDFs in `data/` → run `python build_index.py` before using.")
if OPENAI_API_KEY:
    st.sidebar.caption("API key: " + OPENAI_API_KEY[:7] + "…")
else:
    st.sidebar.caption("API key: (missing)")

# Load index
try:
    db = load_index()
except Exception as e:
    st.error(f"Could not load vector index. Did you run `python build_index.py`?\n\nError: {e}")
    st.stop()

query = st.text_input("Ask a health question:", placeholder="e.g., How can I prevent malaria while traveling?")
go = st.button("Search")

if go or query:
    with st.spinner("Retrieving context…"):
        docs = db.similarity_search(query, k=TOP_K)
        context = build_context(docs)

    st.subheader("Retrieved context")
    with st.expander("Show context chunks"):
        if not docs:
            st.write("(no chunks retrieved)")
        for d in docs:
            meta = d.metadata or {}
            st.markdown(f"**{os.path.basename(meta.get('source','unknown'))} — page {meta.get('page','n/a')}**")
            st.write(d.page_content)
            st.markdown("---")

    st.subheader("Answer")
    if not context.strip():
        st.write("No relevant context found. Try another question or add more PDFs.")
    else:
        with st.spinner("Generating answer…"):
            answer = call_openai(SYSTEM_PROMPT, context, query)
        # Always show something — never blank
        st.write(answer if (isinstance(answer, str) and answer.strip()) else "No answer returned — check model/limits.")
