def accuracy(output, truth):
    return 100 if str(truth) in str(output) else 0

def evaluate(state):
    report = {}

    for agent_key in ["web_results", "code_results", "vision_results"]:
        results = state.get(agent_key, [])
        scores = []

        for r in results:
            if "ground_truth" in r:
                scores.append(accuracy(r.get("output", r.get("extracted_text")), r["ground_truth"]))

        report[agent_key] = sum(scores)/len(scores) if scores else 0

    return report
