"""
InsightForge – Data Loader
Loads sales_data.xlsx and business PDF reports, merges into a unified DataFrame,
and splits text into chunks ready for FAISS ingestion.
"""

import os
import glob
import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


# ── Excel loader ──────────────────────────────────────────────────────────────

def load_excel(path: str) -> pd.DataFrame:
    """Return sales DataFrame with types normalised."""
    df = pd.read_excel(path)
    df["Customer_Satisfaction"] = pd.to_numeric(df["Customer_Satisfaction"], errors="coerce").fillna(0.0)
    df["Customer_Age"]          = pd.to_numeric(df["Customer_Age"], errors="coerce").fillna(0).astype(int)
    df["Sales"]                 = pd.to_numeric(df["Sales"], errors="coerce").fillna(0).astype(int)
    df["Date"]                  = pd.to_datetime(df["Date"], errors="coerce")
    return df


def dataframe_to_documents(df: pd.DataFrame) -> list[Document]:
    """Convert each sales row to a LangChain Document."""
    docs = []
    for _, row in df.iterrows():
        content = (
            f"Date: {row['Date'].date() if pd.notna(row['Date']) else 'Unknown'}\n"
            f"Product: {row['Product']}\n"
            f"Region: {row['Region']}\n"
            f"Sales: {row['Sales']}\n"
            f"Customer Age: {row['Customer_Age']}\n"
            f"Customer Gender: {row['Customer_Gender']}\n"
            f"Customer Satisfaction: {round(row['Customer_Satisfaction'], 2)}"
        )
        docs.append(Document(
            page_content=content,
            metadata={
                "source": "sales_data.xlsx",
                "product": row["Product"],
                "region":  row["Region"],
                "sales":   int(row["Sales"]),
            }
        ))
    return docs


# ── PDF loader ────────────────────────────────────────────────────────────────

def load_pdfs(pdf_dir: str) -> list[Document]:
    """Extract text from every PDF in pdf_dir."""
    docs = []
    for pdf_path in glob.glob(os.path.join(pdf_dir, "*.pdf")):
        reader = PdfReader(pdf_path)
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        if text.strip():
            docs.append(Document(
                page_content=text,
                metadata={"source": os.path.basename(pdf_path)}
            ))
    return docs


# ── Text splitter ─────────────────────────────────────────────────────────────

def split_documents(docs: list[Document], chunk_size: int = 500, overlap: int = 50) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    return splitter.split_documents(docs)


# ── Master loader ─────────────────────────────────────────────────────────────

def load_all_data(excel_path: str, pdf_dir: str) -> tuple[pd.DataFrame, list[Document]]:
    """
    Returns:
        df     – raw DataFrame for analytics & visualisation
        chunks – chunked Documents ready for FAISS
    """
    df     = load_excel(excel_path)
    docs   = dataframe_to_documents(df) + load_pdfs(pdf_dir)
    chunks = split_documents(docs)
    return df, chunks
