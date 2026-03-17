"""
InsightForge – RAG System
Builds a FAISS vector store with HuggingFace embeddings and exposes a
ConversationalRetrievalChain backed by Groq (llama-3.3-70b-versatile).
"""

import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate


EMBED_MODEL  = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL    = "llama-3.3-70b-versatile"
FAISS_INDEX  = "faiss_index"


# ── System prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are InsightForge, an AI-powered Business Intelligence
Assistant. You help analysts query patient/business records, surface key trends,
and generate actionable insights.

Use ONLY the context provided below to answer the question. Be concise, factual,
and structured. If you cannot find the answer in the context, say so clearly.

Context:
{context}

Question: {question}
Answer:"""

QA_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template=SYSTEM_PROMPT
)


# ── Vector store ──────────────────────────────────────────────────────────────

def build_vectorstore(chunks: list[Document]) -> FAISS:
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(FAISS_INDEX)
    return vectorstore


def load_vectorstore() -> FAISS:
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    return FAISS.load_local(FAISS_INDEX, embeddings, allow_dangerous_deserialization=True)


# ── Chain builder ─────────────────────────────────────────────────────────────

def build_rag_chain(vectorstore: FAISS, groq_api_key: str) -> ConversationalRetrievalChain:
    llm = ChatGroq(
        api_key=groq_api_key,
        model_name=LLM_MODEL,
        temperature=0.2,
        max_tokens=1024,
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}
    )

    memory = ConversationBufferWindowMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
        k=5                      # keep last 5 turns
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        combine_docs_chain_kwargs={"prompt": QA_PROMPT},
        return_source_documents=True,
        output_key="answer",
        verbose=False,
    )
    return chain


# ── Custom retriever helper ───────────────────────────────────────────────────

def retrieve_stats(vectorstore: FAISS, topic: str, k: int = 4) -> list[str]:
    """Return raw page_content snippets most relevant to *topic*."""
    docs = vectorstore.similarity_search(topic, k=k)
    return [d.page_content for d in docs]
