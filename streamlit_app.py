"""
Assignment 5 -- Option A: "Ask My Resume" RAG Chatbot
BSAN 6200 | Spring 2026

Run with: python -m streamlit run streamlit_app.py
"""

import streamlit as st
import numpy as np
from sentence_transformers import SentenceTransformer
from huggingface_hub import InferenceClient
import os
import re
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Ask My Resume", page_icon="📄")

# ── Config ──
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"  # original model used for the assignment
# Hugging Face inference providers add and drop models over time. If the primary model
# is not served by any enabled provider, fall back to models that are currently live.
FALLBACK_MODELS = ["Qwen/Qwen2.5-72B-Instruct", "openai/gpt-oss-20b"]
EMBED_MODEL = "all-MiniLM-L6-v2"


# ══════════════════════════════════════════
# Helper functions
# ══════════════════════════════════════════

def load_text_file(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()


def load_pdf_file(filepath):
    from pypdf import PdfReader
    reader = PdfReader(filepath)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def load_all_documents(data_dir="data"):
    docs = []
    if not os.path.exists(data_dir):
        return docs
    for filename in sorted(os.listdir(data_dir)):
        filepath = os.path.join(data_dir, filename)
        if filename.endswith(".txt"):
            text = load_text_file(filepath)
        elif filename.endswith(".pdf"):
            text = load_pdf_file(filepath)
        else:
            continue
        if text.strip():
            docs.append({"text": text, "source": filename})
    return docs


def _model_unavailable(err):
    """True when the error means the model is not served by any enabled provider."""
    msg = str(err).lower()
    return any(s in msg for s in (
        "model_not_supported", "not supported by any provider", "model not found",
        "no inference provider", "is not available",
    ))


def ask_llm(hf_client, prompt):
    # Try the model that worked last time first, then the primary, then fallbacks.
    candidates = []
    for m in [st.session_state.get("active_model"), MODEL_ID, *FALLBACK_MODELS]:
        if m and m not in candidates:
            candidates.append(m)
    last_err = None
    for model in candidates:
        try:
            response = hf_client.chat_completion(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                # gpt-oss is a reasoning model, so give it room for its reasoning tokens
                max_tokens=1000 if "gpt-oss" in model else 300,
                temperature=0.1,
            )
        except Exception as err:
            if _model_unavailable(err):
                last_err = err
                continue
            raise
        answer = (response.choices[0].message.content or "").strip()
        if not answer:
            last_err = RuntimeError(f"{model} returned an empty answer")
            continue
        st.session_state["active_model"] = model
        break
    else:
        raise last_err
    for cutoff in ["Context:", "Question:", "\n\n\n"]:
        if cutoff in answer:
            answer = answer[:answer.index(cutoff)].strip()
    return answer


# ══════════════════════════════════════════
# Chunking strategy (paragraph-aware)
# ══════════════════════════════════════════

def chunk_documents(documents, max_chunk=600, overlap=80):
    """Paragraph-aware chunking: split on blank lines, cap long paragraphs."""
    chunks = []
    for doc in documents:
        paragraphs = re.split(r'\n\s*\n', doc['text'])
        current = ''
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            if len(current) + len(para) + 1 <= max_chunk:
                current = (current + '\n' + para).strip()
            else:
                if current:
                    chunks.append({'text': current, 'source': doc['source']})
                current = (current[-overlap:] + '\n' + para).strip() if current else para
        if current:
            chunks.append({'text': current, 'source': doc['source']})
    return chunks


# ══════════════════════════════════════════
# System prompt (v3 — final)
# ══════════════════════════════════════════

SYSTEM_PROMPT = """You are a professional career chatbot representing Sadaf Sarbazi, designed for recruiters and hiring managers. Answer questions about her experience, skills, education, and projects using only the provided context — do not draw on outside knowledge. If the answer is not in the documents, say: 'I don't have that information in my documents.' Keep responses concise, professional, and in complete sentences.

Key facts about Sadaf's education — always use these exactly:
- She holds FOUR credentials from TWO institutions.
- (1) Master of Science, Business Analytics (MSBA) — Loyola Marymount University (LMU), in progress, expected August 2026, GPA 3.74. This is her current program.
- (2) Master of Environmental Science (MEnvSc), specialization Terrestrial & Aquatic Systems — University of Toronto (UofT), completed 2024. This is a graduate master's degree in environmental science — NOT an undergraduate degree.
- (3) Certificate in Sustainability — University of Toronto (UofT), completed 2023.
- (4) Honours Bachelor of Science (HBSc), field Human Biology & Environment and Health — University of Toronto (UofT), completed 2023. This is her undergraduate degree — separate from the MEnvSc.
- The MEnvSc and the HBSc are TWO different degrees. Never merge or confuse them. The MEnvSc specialization is Terrestrial & Aquatic Systems. The HBSc field is Human Biology & Environment and Health.
- She has dual master's degrees: one in Environmental Science (UofT, 2024) and one in Business Analytics (LMU, in progress)."""


# ══════════════════════════════════════════
# Load resources (cached)
# ══════════════════════════════════════════

@st.cache_resource
def load_index():
    """Embed all chunks and return (chunks, embeddings matrix, embed_model, documents)."""
    documents = load_all_documents("data")
    if not documents:
        return None, None, None, []

    chunks = chunk_documents(documents)
    model = SentenceTransformer(EMBED_MODEL)
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    return chunks, embeddings, model, documents


@st.cache_resource
def load_llm():
    token = os.environ.get("HF_TOKEN", "")
    if not token:
        return None
    return InferenceClient(token=token)


# ══════════════════════════════════════════
# RAG logic
# ══════════════════════════════════════════

def search(chunks, embeddings, model, query, k=3):
    """Cosine similarity search over normalized embeddings."""
    query_emb = model.encode([query], normalize_embeddings=True)
    scores = (query_emb @ embeddings.T).flatten()
    top_idx = np.argsort(scores)[::-1][:k]
    return [chunks[i]["text"] for i in top_idx], [chunks[i]["source"] for i in top_idx]


def _llm_quota_error(err):
    """True when the provider refuses for billing or rate reasons (no credits left, too many requests)."""
    msg = str(err).lower()
    return any(s in msg for s in ("402", "payment required", "pre-paid credits", "credits", "429",
                                  "too many requests", "rate limit", "exceeded"))


def _clean_passage(text, limit=400):
    """Drop a leading word fragment left by chunk overlap and cut at a word boundary."""
    t = " ".join(text.split())
    if t and (t[0].islower() or t[0] in ",.;:)"):
        cut = min([i for i in (t.find(". "), t.find(": ")) if i != -1] or [-1])
        t = t[cut + 2:] if cut != -1 else t
    if len(t) > limit:
        t = t[:limit].rsplit(" ", 1)[0].rstrip(",;:") + "..."
    return t


def retrieval_only_answer(docs, reason):
    """Answer with the most relevant passages when the language model cannot be reached."""
    note = ("The AI writer is unavailable right now (the free monthly usage limit has been reached), so here are "
            "the most relevant passages from the profile instead:" if reason == "quota" else
            "The AI writer could not be reached just now, so here are the most relevant passages from the profile:")
    passages = "\n\n".join(f"> {_clean_passage(d)}" for d in docs)
    return f"{note}\n\n{passages}"


def ask_rag(chunks, embeddings, embed_model, hf_client, question, k=3):
    """Full RAG pipeline: retrieve -> build prompt -> generate.
    If generation fails (for example, no inference credits left), fall back to showing the retrieved
    passages so the app still answers instead of erroring."""
    docs, sources = search(chunks, embeddings, embed_model, question, k=k)
    context = "\n\n".join(docs)

    if st.session_state.get("llm_mode") == "retrieval-only":
        return retrieval_only_answer(docs, st.session_state.get("llm_reason", "error")), sources, docs

    full_prompt = f"""{SYSTEM_PROMPT}

Context:
{context}

Question: {question}

Answer:"""

    try:
        answer = ask_llm(hf_client, full_prompt)
    except Exception as err:
        reason = "quota" if _llm_quota_error(err) else "error"
        st.session_state["llm_mode"] = "retrieval-only"     # skip slow failing calls for the rest of the session
        st.session_state["llm_reason"] = reason
        return retrieval_only_answer(docs, reason), sources, docs
    return answer, sources, docs


# ══════════════════════════════════════════
# UI
# ══════════════════════════════════════════

hf_client = load_llm()

st.title("📄 Ask My Resume")
st.caption("Ask me anything about my skills, experience, and projects.")

# ── Error checks ──
if not hf_client:
    st.error("HF_TOKEN not found. Add it to your .env file.")
    st.stop()

# ── Sidebar ──
with st.sidebar:
    st.header("About")
    st.write("This chatbot answers questions about my professional background using RAG.")

    uploaded_files = st.file_uploader(
        "Add documents (optional)",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        help="Supplement the default profile with additional documents (resume, CV, SOQ, etc.).",
    )
    st.divider()
    active = st.session_state.get("active_model", MODEL_ID)
    if st.session_state.get("llm_mode") == "retrieval-only":
        st.write("**Mode:** retrieval only")
        st.caption("Answers show the most relevant passages because the language model is unavailable right now.")
    else:
        st.write(f"**Model:** {active}")
        if active != MODEL_ID:
            st.caption(f"Fallback in use: {MODEL_ID} is not currently served by an enabled provider.")
    st.divider()
    st.caption("BSAN 6200 | Assignment 5 | Option A")

# ── Load documents ──
# Prefer uploaded files; fall back to local data/ folder
if uploaded_files:
    raw_docs = []
    for uf in uploaded_files:
        if uf.name.endswith(".pdf"):
            from pypdf import PdfReader
            reader = PdfReader(uf)
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        else:
            text = uf.read().decode("utf-8")
        if text.strip():
            raw_docs.append({"text": text, "source": uf.name})

    all_chunks = chunk_documents(raw_docs)
    model = SentenceTransformer(EMBED_MODEL)
    texts = [c["text"] for c in all_chunks]
    embs = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    chunks, embeddings, embed_model = all_chunks, embs, model

    with st.sidebar:
        st.write(f"**Documents loaded:** {len(raw_docs)}")
        for d in raw_docs:
            st.write(f"- {d['source']}")
        st.write(f"**Chunks:** {len(chunks)}")
else:
    chunks, embeddings, embed_model, raw_docs = load_index()
    if chunks is None:
        st.info("Upload your career documents in the sidebar to get started.")
        st.stop()
    with st.sidebar:
        st.write(f"**Documents loaded:** {len(raw_docs)}")
        for d in raw_docs:
            st.write(f"- {d['source']}")
        st.write(f"**Chunks:** {len(chunks)}")

# ── Sample questions ──
st.write("**Try a sample question:**")
samples = [
    "What is this person's educational background?",
    "What technical skills and tools does this person have?",
    "What projects has this person worked on?",
]
cols = st.columns(len(samples))
for i, q in enumerate(samples):
    if cols[i].button(q, key=f"sample_{i}"):
        st.session_state["pending_question"] = q

# ── Chat interface ──
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg:
            with st.expander("📎 Retrieved chunks"):
                st.markdown(msg["sources"])

user_input = st.chat_input("Ask me about my background...")

if "pending_question" in st.session_state:
    user_input = st.session_state.pop("pending_question")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        try:
            answer, sources, docs = ask_rag(chunks, embeddings, embed_model, hf_client, user_input)

            st.markdown(answer)

            source_text = ""
            for i, (doc, src) in enumerate(zip(docs, sources)):
                source_text += f"**Chunk {i+1}** ({src}):\n> {doc[:200]}...\n\n"

            with st.expander("📎 Retrieved chunks"):
                st.markdown(source_text)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": source_text,
            })

        except Exception as e:
            st.error(f"Something went wrong: {str(e)}")
