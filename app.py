"""
InsightForge – AI-Powered Business Intelligence Assistant
Streamlit Application (app.py)

Run with:
    streamlit run app.py
"""

import os
import sys
import pandas as pd
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="InsightForge BI Assistant",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Paths (adjust if needed) ──────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXCEL_PATH = os.path.join(BASE_DIR, "data", "sales_data.xlsx")
PDF_DIR = os.path.join(BASE_DIR, "data", "pdfs")

# ── Imports ───────────────────────────────────────────────────────────────────
from data_loader import load_all_data
from rag_system import build_vectorstore, load_vectorstore, build_rag_chain, FAISS_INDEX
from visualizations import (
    plot_gender_distribution,
    plot_age_distribution,
    plot_summary_availability,
    plot_diagnosis_keywords,
    plot_geo_distribution,
    plot_age_gender_segmentation,
    summary_stats,
)
from evaluator import run_evaluation, compute_accuracy
from healthcare_agent import (
    build_healthcare_agent,
    run_agent as run_hc_agent,
    BOOKED_APPOINTMENTS,
)


# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
    .main-title {
        font-size: 2.2rem; font-weight: 800;
        background: linear-gradient(90deg, #4361EE, #7209B7);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .metric-card {
        background: #e8ecff; border-radius: 10px; padding: 16px 20px;
        border-left: 4px solid #4361EE; margin-bottom: 8px;
    }
    .metric-card h3 { margin: 0; font-size: 1.6rem; color: #1a1a2e; }
    .metric-card p  { margin: 0; font-size: 0.85rem; color: #1a1a2e; }
    .source-chip {
        display: inline-block; background: #c8d3ff; color: #1a237e;
        border-radius: 20px; padding: 2px 12px; font-size: 0.78rem;
        margin: 2px; font-weight: 600;
    }
    .chat-user {
        background: #c8d3ff; border-radius: 12px; padding: 12px 16px;
        color: #0d0d2b; font-weight: 500;
    }
    .chat-bot {
        background: #1a1a2e; border-radius: 12px; padding: 12px 16px;
        border-left: 3px solid #4361EE; color: #e8ecff;
    }
    .name-header {
        font-size: 2.2rem; font-weight: 800; color: #0b6623;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    groq_key = st.text_input(
        "Groq API Key", type="password", value=os.getenv("GROQ_API_KEY", "")
    )
    st.divider()
    st.markdown("### 📂 Data Sources")
    excel_path = st.text_input("Excel file path", value=EXCEL_PATH)
    pdf_dir = st.text_input("PDF directory", value=PDF_DIR)
    rebuild = st.button("🔄 Rebuild Knowledge Base")
    st.divider()
    st.markdown("### 🔎 Retrieval")
    top_k = st.slider("Top-K chunks", 2, 10, 5)
    st.divider()
    st.markdown("**InsightForge v1.0**  \nPowered by LangChain + Groq")


# ── Title ─────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🔍 InsightForge</div>', unsafe_allow_html=True)
st.markdown("*AI-Powered Business Intelligence Assistant*")
st.markdown(
    "<div class='name-header'> Traniel Pride's Capstone Project </div>",
    unsafe_allow_html=True,
)
st.divider()

if not groq_key:
    st.warning("⚠️ Enter your Groq API key in the sidebar to activate the AI assistant.")


# ── Session state ─────────────────────────────────────────────────────────────
if "df" not in st.session_state:
    st.session_state.df = None
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "chain" not in st.session_state:
    st.session_state.chain = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "kb_ready" not in st.session_state:
    st.session_state.kb_ready = False
if "hc_chat_history" not in st.session_state:
    st.session_state.hc_chat_history = []
if "hc_agent" not in st.session_state:
    st.session_state.hc_agent = None


# ── Load data + build KB ──────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading dataset…")
def get_dataframe(path):
    from data_loader import load_excel

    return load_excel(path)


def init_knowledge_base(force=False):
    with st.spinner("🧠 Building knowledge base…"):
        df, chunks = load_all_data(excel_path, pdf_dir)
        st.session_state.df = df
        if force or not os.path.exists(FAISS_INDEX):
            vs = build_vectorstore(chunks)
        else:
            vs = load_vectorstore()
        st.session_state.vectorstore = vs
        if groq_key:
            st.session_state.chain = build_rag_chain(vs, groq_key)
        st.session_state.kb_ready = True
        st.session_state.chat_history = []
    st.success("✅ Knowledge base ready!")


if not st.session_state.kb_ready or rebuild:
    init_knowledge_base(force=rebuild)

if st.session_state.df is None:
    st.session_state.df = get_dataframe(excel_path)

df = st.session_state.df


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "💬 AI Assistant",
        "📊 Analytics Dashboard",
        "📋 Data Explorer",
        "🧪 Model Evaluation",
        "🏥 Healthcare Agent",
    ]
)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 – AI ASSISTANT
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("💬 Ask InsightForge")
    st.caption("Ask anything about the patient records or uploaded reports.")

    # Display chat history
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(
                f'<div class="chat-user">🧑 {msg["content"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="chat-bot">🤖 {msg["content"]}</div>',
                unsafe_allow_html=True,
            )
            if msg.get("sources"):
                with st.expander("📎 Source documents"):
                    for s in msg["sources"]:
                        st.markdown(
                            f'<span class="source-chip">{s}</span>',
                            unsafe_allow_html=True,
                        )

    st.divider()

    # Suggested queries
    st.markdown("**💡 Try asking:**")
    col_q1, col_q2, col_q3 = st.columns(3)
    suggestions = [
        "What conditions are present in the dataset?",
        "Summarise Ramesh Kulkarni's medical plan.",
        "How many female patients are there?",
        "What is David's medication change?",
        "Which patients need follow-up?",
        "List patients with chronic conditions.",
    ]
    for i, (col, q) in enumerate(
        zip([col_q1, col_q2, col_q3, col_q1, col_q2, col_q3], suggestions)
    ):
        with col:
            if st.button(q, key=f"sug_{i}"):
                st.session_state._pending_query = q

    query = st.chat_input("Type your question here…")
    if not query and "_pending_query" in st.session_state:
        query = st.session_state.pop("_pending_query")

    if query:
        st.session_state.chat_history.append({"role": "user", "content": query})

        if not groq_key:
            answer = "⚠️ Please provide a Groq API key in the sidebar."
            sources = []
        elif not st.session_state.chain:
            st.session_state.chain = build_rag_chain(
                st.session_state.vectorstore, groq_key
            )
            answer = "⚠️ Chain initialising — please re-send your question."
            sources = []
        else:
            with st.spinner("Thinking…"):
                result = st.session_state.chain.invoke({"question": query})
                answer = result.get("answer", "No answer returned.")
                src_docs = result.get("source_documents", [])
                sources = list({d.metadata.get("source", "unknown") for d in src_docs})

        st.session_state.chat_history.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )
        st.rerun()

    if st.button("🗑️ Clear chat"):
        st.session_state.chat_history = []
        if st.session_state.chain:
            # Reset memory
            st.session_state.chain = build_rag_chain(
                st.session_state.vectorstore, groq_key
            )
        st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 – ANALYTICS DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("📊 Analytics Dashboard")

    # KPI cards
    stats = summary_stats(df)
    k_cols = st.columns(4)
    kpis = [
        ("Total Records", stats["Total Records"], "transactions"),
        ("Average Cust. Age", stats["Avg Age"], "years"),
        ("Top Product/Region", stats["Records with Summary"], "by revenue"),
        ("Std Dev Age", stats["Std Dev Age"], "years spread"),
    ]
    for col, (label, val, unit) in zip(k_cols, kpis):
        with col:
            st.markdown(
                f'<div class="metric-card"><h3>{val}</h3><p>{label}<br/><small>{unit}</small></p></div>',
                unsafe_allow_html=True,
            )

    st.divider()

    # Charts row 1
    c1, c2, c3 = st.columns(3)
    with c1:
        st.pyplot(plot_gender_distribution(df))
    with c2:
        st.pyplot(plot_age_distribution(df))
    with c3:
        st.pyplot(plot_summary_availability(df))

    # Charts row 2
    c4, c5 = st.columns(2)
    with c4:
        st.pyplot(plot_diagnosis_keywords(df))
    with c5:
        st.pyplot(plot_geo_distribution(df))

    st.pyplot(plot_age_gender_segmentation(df))

    # Key insights generated via LLM
    st.divider()
    st.markdown("### 🤖 AI-Generated Insights")
    if st.button("Generate Insights from Data") and groq_key and st.session_state.chain:
        with st.spinner("Generating insights…"):
            r = st.session_state.chain.invoke(
                {
                    "question": (
                        "Based on the patient records, provide 5 concise actionable "
                        "business intelligence insights about patient demographics, "
                        "common conditions, and care recommendations. Format as numbered list."
                    )
                }
            )
            st.markdown(r.get("answer", ""))
    elif not groq_key:
        st.info("Add a Groq API key to generate AI insights.")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 – DATA EXPLORER
# ═══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("📋 Data Explorer")

    # Filters
    f1, f2, f3 = st.columns(3)
    with f1:
        genders = ["All"] + df["Customer_Gender"].dropna().unique().tolist()
        sel_gender = st.selectbox("Gender", genders)
    with f2:
        min_age, max_age = int(df["Customer_Age"].min()), int(df["Customer_Age"].max())
        sel_age = st.slider("Age Range", min_age, max_age, (min_age, max_age))
    with f3:
        regions = ["All"] + df["Region"].dropna().unique().tolist()
        sel_region = st.selectbox("Region", regions)

    fdf = df.copy()
    if sel_gender != "All":
        fdf = fdf[fdf["Customer_Gender"] == sel_gender]
    fdf = fdf[(fdf["Customer_Age"] >= sel_age[0]) & (fdf["Customer_Age"] <= sel_age[1])]
    if sel_region != "All":
        fdf = fdf[fdf["Region"] == sel_region]

    st.markdown(f"**{len(fdf)} record(s) found**")
    st.dataframe(fdf.reset_index(drop=True), width="stretch")

    # Download
    csv = fdf.to_csv(index=False).encode()
    st.download_button(
        "⬇️ Download filtered CSV", csv, "insightforge_filtered.csv", "text/csv"
    )

    # Per-product deep dive
    st.divider()
    st.markdown("### 🔍 Product Deep Dive")
    products = df["Product"].dropna().unique().tolist()
    sel_product = st.selectbox("Select a product", products)
    prod_df = df[df["Product"] == sel_product]
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(f"**Product:** {sel_product}")
        st.markdown(f"**Total Sales:** ${prod_df['Sales'].sum():,}")
        st.markdown(f"**Transactions:** {len(prod_df)}")
    with col_b:
        st.markdown(
            f"**Avg Satisfaction:** {prod_df['Customer_Satisfaction'].mean():.2f}"
        )
        st.markdown(
            f"**Top Region:** {prod_df.groupby('Region')['Sales'].sum().idxmax()}"
        )
    if groq_key and st.session_state.chain:
        if st.button(f"Ask AI about {sel_product}"):
            with st.spinner("Querying AI…"):
                r = st.session_state.chain.invoke(
                    {
                        "question": f"Provide a sales analysis and business recommendations for {sel_product}."
                    }
                )
                st.markdown(r.get("answer", ""))


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 – MODEL EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("🧪 Model Evaluation (QAEvalChain)")
    st.markdown(
        "Runs the RAG chain against a golden QA set and grades each answer "
        "using LangChain's `QAEvalChain`."
    )

    if not groq_key:
        st.warning("⚠️ Provide a Groq API key to run evaluation.")
    elif not st.session_state.chain:
        st.warning("⚠️ Knowledge base not ready yet.")
    else:
        if st.button("▶️ Run Evaluation Suite"):
            with st.spinner("Evaluating… (this may take 30–60 s)"):
                results = run_evaluation(st.session_state.chain, groq_key)
                accuracy = compute_accuracy(results)

            st.metric("Overall Accuracy", f"{accuracy}%")
            st.progress(accuracy / 100)

            for i, r in enumerate(results, 1):
                grade_color = "✅" if "CORRECT" in r["Grade"].upper() else "❌"
                with st.expander(f"{grade_color} Q{i}: {r['Query']}"):
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown("**Expected:**")
                        st.info(r["Expected"])
                    with c2:
                        st.markdown("**Predicted:**")
                        st.success(r["Predicted"]) if "CORRECT" in r[
                            "Grade"
                        ].upper() else st.error(r["Predicted"])
                    st.caption(f"Grade: `{r['Grade']}`")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5 – HEALTHCARE AGENT
# ═══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.subheader("🏥 Healthcare Agent")
    st.caption(
        "Agentic assistant for appointment booking, patient record retrieval, "
        "and medical information search — powered by LangGraph + Groq."
    )

    if not groq_key:
        st.warning(
            "⚠️ Enter your Groq API key in the sidebar to activate the Healthcare Agent."
        )
    else:
        # Initialise agent once per session
        if st.session_state.hc_agent is None:
            with st.spinner("Initialising healthcare agent…"):
                st.session_state.hc_agent = build_healthcare_agent(groq_key)

        # ── Layout ────────────────────────────────────────────────────────────
        chat_col, tracker_col = st.columns([3, 1])

        with tracker_col:
            st.markdown("### 📅 Booked Appointments")
            if not BOOKED_APPOINTMENTS:
                st.info("No appointments booked yet.")
            else:
                for appt in BOOKED_APPOINTMENTS:
                    st.markdown(
                        f'<div class="metric-card">'
                        f"<p><b>{appt['patient_name']}</b><br/>"
                        f"{appt['specialty'].title()}<br/>"
                        f"<small>{appt['slot']}</small><br/>"
                        f'<small style="color:#4361EE">{appt["doctor"]}</small><br/>'
                        f'<small style="color:#888">{appt["confirmation_id"]}</small></p>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )

            st.divider()
            st.markdown("### 👥 Patients")
            from healthcare_agent import PATIENT_DB

            for pid, p in PATIENT_DB.items():
                st.markdown(
                    f'<div class="metric-card">'
                    f"<p><b>{p['name']}</b> ({pid})<br/>"
                    f"<small>Age {p['age']} · {p['gender']}</small><br/>"
                    f"<small>{', '.join(p['conditions'])}</small></p>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

        with chat_col:
            # Display chat history
            for msg in st.session_state.hc_chat_history:
                if msg["role"] == "user":
                    st.markdown(
                        f'<div class="chat-user">🧑 {msg["content"]}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="chat-bot">🤖 {msg["content"]}</div>',
                        unsafe_allow_html=True,
                    )
                    if msg.get("tool_trace"):
                        with st.expander(f"🔧 Tools used ({len(msg['tool_trace'])})"):
                            for trace in msg["tool_trace"]:
                                st.markdown(f"**`{trace['tool']}`**")
                                st.code(trace["output"], language="text")

            st.divider()

            # Suggested queries
            st.markdown("**💡 Try asking:**")
            hc_suggestions = [
                "Get history for patient P001",
                "Check cardiology availability",
                "Book P002 for nephrology on Wed 14:00",
                "What are treatments for chronic kidney disease?",
                "Show all booked appointments",
                "Get history for patient P003",
            ]
            hc_col1, hc_col2, hc_col3 = st.columns(3)
            hc_col_cycle = [hc_col1, hc_col2, hc_col3, hc_col1, hc_col2, hc_col3]
            for i, (col, q) in enumerate(zip(hc_col_cycle, hc_suggestions)):
                with col:
                    if st.button(q, key=f"hc_sug_{i}"):
                        st.session_state._hc_pending = q

            hc_query = st.chat_input("Ask the healthcare agent…", key="hc_input")
            if not hc_query and "_hc_pending" in st.session_state:
                hc_query = st.session_state.pop("_hc_pending")

            if hc_query:
                st.session_state.hc_chat_history.append(
                    {"role": "user", "content": hc_query}
                )
                with st.spinner("Agent thinking…"):
                    hc_result = run_hc_agent(
                        st.session_state.hc_agent,
                        hc_query,
                        st.session_state.hc_chat_history[:-1],
                    )
                st.session_state.hc_chat_history.append(
                    {
                        "role": "assistant",
                        "content": hc_result["answer"],
                        "tool_trace": hc_result["tool_trace"],
                    }
                )
                st.rerun()

            if st.button("🗑️ Clear healthcare chat", key="hc_clear"):
                st.session_state.hc_chat_history = []
                st.session_state.hc_agent = None
                st.rerun()
