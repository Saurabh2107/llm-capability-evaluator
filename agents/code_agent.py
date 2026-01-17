import json
import time
from langchain_openai import ChatOpenAI
from config import OPENAI_API_KEY, OPENAI_MODEL

llm = ChatOpenAI(
    model=OPENAI_MODEL,
    api_key=OPENAI_API_KEY,
    temperature=0
)

def code_agent(state):
    with open("tasks/code_tasks.json") as f:
        tasks = json.load(f)

    results = []
    for task in tasks:
        start = time.time()

        response = llm.invoke(task["prompt"])

        results.append({
            "task_id": task["task_id"],
            "output": response.content,
            "expected": task["expected"],
            "latency": time.time() - start
        })

    return {"code_results": results}
