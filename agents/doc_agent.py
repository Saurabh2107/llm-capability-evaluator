import json
import time
import pdfplumber
from langchain_openai import ChatOpenAI
from config import OPENAI_API_KEY, OPENAI_MODEL

llm = ChatOpenAI(
    model=OPENAI_MODEL,
    api_key=OPENAI_API_KEY,
    temperature=0
)

def doc_agent(state):
    with open("tasks/doc_tasks.json") as f:
        tasks = json.load(f)

    results = []
    for task in tasks:
        start = time.time()

        with pdfplumber.open(task["pdf_path"]) as pdf:
            text = "\n".join(
                page.extract_text() or "" for page in pdf.pages
            )

        response = llm.invoke(
            f"Summarize the following document:\n{text}"
        )

        results.append({
            "task_id": task["task_id"],
            "summary": response.content,
            "criteria": task["criteria"],
            "latency": time.time() - start
        })

    return {"doc_results": results}
