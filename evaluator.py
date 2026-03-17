"""
InsightForge – Model Evaluator
Uses LangChain's QAEvalChain (Groq-backed) to score the RAG chain
on a small golden QA set derived from the records.
"""

from langchain.evaluation.qa import QAEvalChain
from langchain_groq import ChatGroq
from langchain_core.documents import Document


GOLDEN_QA = [
    {
        "query":    "What products are sold in the dataset?",
        "answer":   "The dataset contains four products: Widget A, Widget B, Widget C, and Widget D."
    },
    {
        "query":    "Which regions are covered in the sales data?",
        "answer":   "The sales data covers four regions: North, South, East, and West."
    },
    {
        "query":    "What information is captured for each sales record?",
        "answer":   "Each record captures the date, product, region, sales amount, customer age, customer gender, and customer satisfaction score."
    },
    {
        "query":    "What is the customer satisfaction metric in the dataset?",
        "answer":   "Customer satisfaction is a numeric score recorded for each sales transaction."
    },
    {
        "query":    "What type of business data does InsightForge analyse?",
        "answer":   "InsightForge analyses sales transaction data including product performance, regional revenue, customer demographics, and satisfaction scores."
    },
]


def run_evaluation(chain, groq_api_key: str) -> list[dict]:
    """
    Run the RAG chain against GOLDEN_QA and score with QAEvalChain.
    Returns a list of result dicts: query, expected, predicted, grade.
    """
    llm = ChatGroq(api_key=groq_api_key, model_name="llama-3.3-70b-versatile", temperature=0)
    eval_chain = QAEvalChain.from_llm(llm)

    predictions = []
    for item in GOLDEN_QA:
        response = chain.invoke({"question": item["query"]})
        predictions.append({
            "query":     item["query"],
            "answer":    item["answer"],
            "result":    response.get("answer", ""),
        })

    graded = eval_chain.evaluate(
        GOLDEN_QA,
        predictions,
        question_key="query",
        answer_key="answer",
        prediction_key="result",
    )

    results = []
    for item, pred, grade in zip(GOLDEN_QA, predictions, graded):
        results.append({
            "Query":     item["query"],
            "Expected":  item["answer"],
            "Predicted": pred["result"],
            "Grade":     grade.get("results", "N/A"),
        })
    return results


def compute_accuracy(results: list[dict]) -> float:
    correct = sum(1 for r in results if "CORRECT" in str(r["Grade"]).upper())
    return round(correct / len(results) * 100, 1) if results else 0.0
