import json
from graph.evaluation_graph import build_graph
from evaluator.metrics import evaluate

def main():
    graph = build_graph()

    final_state = graph.invoke({
        "web_results": [],
        "code_results": [],
        "doc_results": [],
        "vision_results": []
    })

    evaluation = evaluate(final_state)

    with open("results/evaluation_results.json", "w") as f:
        json.dump({
            "results": final_state,
            "evaluation": evaluation
        }, f, indent=2)

    print("LangGraph Evaluation Completed")

if __name__ == "__main__":
    main()
