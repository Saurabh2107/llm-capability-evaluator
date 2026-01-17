import json
import time
from PIL import Image
import pytesseract

def vision_agent(state):
    with open("tasks/vision_tasks.json") as f:
        tasks = json.load(f)

    results = []
    for task in tasks:
        start = time.time()

        image = Image.open(task["image_path"])
        extracted_text = pytesseract.image_to_string(image)

        results.append({
            "task_id": task["task_id"],
            "extracted_text": extracted_text,
            "ground_truth": task["ground_truth"],
            "latency": time.time() - start
        })

    return {"vision_results": results}
