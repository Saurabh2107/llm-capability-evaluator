import json
import time
import requests
from langchain_openai import ChatOpenAI
from config import OPENAI_API_KEY, SERPER_API_KEY, OPENAI_MODEL

llm = ChatOpenAI(
    model=OPENAI_MODEL,
    api_key=OPENAI_API_KEY,
    temperature=0
)

def serper_search(query: str):
    url = "https://google.serper.dev/search"
    payload = {"q": query}
    headers = {
        "X-API-KEY": SERPER_API_KEY,
        "Content-Type": "application/json"
    }
    response = requests.post(url, headers=headers, json=payload)
    return response.json()

def web_agent(state):
    with open("tasks/web_tasks.json") as f:
        tasks = json.load(f)

    results = []
    for task in tasks:
        start = time.time()
        search_results = serper_search(task["query"])

        prompt = f"""
        Question: {task['query']}
        Search Results: {search_results}

        Answer the question clearly and cite sources.
        """

        response = llm.invoke(prompt)

        results.append({
            "task_id": task["task_id"],
            "output": response.content,
            "ground_truth": task["ground_truth"],
            "latency": time.time() - start
        })

    return {"web_results": results}
