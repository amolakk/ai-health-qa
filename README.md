# AI Health Q&A (RAG Chatbot)

A lightweight Retrieval-Augmented Generation (RAG) chatbot that answers health questions using a small set of WHO/CDC PDFs you provide.

## Features
- Local embeddings with `sentence-transformers` and FAISS (no external service required for retrieval)
- LLM answer generation via OpenAI (GPT-4o-mini by default) — configurable in `.env`
- Streamlit UI for fast demos
- Clean, IDE-friendly Python project

---

## 1) Setup (macOS/Linux, zsh)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
# add your OpenAI key in .env
```

## 2) Add source PDFs
Put a few small WHO/CDC PDFs into `./data/` (e.g., vaccine FAQs, malaria prevention). Keep total pages ~10–50 for fast indexing.

## 3) Build the index
```bash
python build_index.py
```

## 4) Run the app
```bash
streamlit run app.py
```

Visit the local URL shown by Streamlit (usually `http://localhost:8501`). Ask questions like:
- "What are common side effects of vaccines?"
- "How can I prevent malaria?"

## Configuration
- Edit `.env` to change the model (e.g., `OPENAI_MODEL=gpt-4o-mini`).
- Set `TOP_K` and `MAX_CONTEXT_CHARS` in `app.py` to control retrieval and prompt length.

## Notes
- This app does not replace medical advice. It is a tech demo for responsible AI prototyping.
- Do not upload sensitive data. Use public guidelines only.

## Structure
```text
ai-health-qa/
├─ data/                 # your PDFs go here
├─ index/                # auto-generated vector index
├─ app.py                # Streamlit UI
├─ build_index.py        # PDF loader + FAISS builder
├─ requirements.txt
├─ .env.example
├─ .gitignore
└─ README.md
```
