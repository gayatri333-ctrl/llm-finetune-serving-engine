import argparse
import json
import re
import requests
from tqdm import tqdm

PROMPT_TEMPLATE = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{}

### Input:
{}

### Response:
"""

def normalize_sql(sql: str) -> str:
    sql = sql.strip().rstrip(";").lower()
    sql = re.sub(r"\s+", " ", sql)
    return sql

def query_vllm(endpoint: str, model_name: str, prompt: str) -> str:
    payload = {
        "model": model_name,
        "prompt": prompt,
        "max_tokens": 256,
        "temperature": 0.0,
        "stop": ["###", "\n\n"],
    }
    resp = requests.post(f"{endpoint}/v1/completions", json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json()["choices"][0]["text"].strip()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="http://localhost:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--eval-file", default="data/processed/eval.jsonl")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--out", default="eval_results.json")
    args = parser.parse_args()

    with open(args.eval_file, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()][: args.limit]

    correct = 0
    results = []

    for row in tqdm(records, desc=f"Evaluating {args.model}"):
        prompt = PROMPT_TEMPLATE.format(row["instruction"], row["input"])
        pred = query_vllm(args.endpoint, args.model, prompt)
        is_match = normalize_sql(pred) == normalize_sql(row["output"])
        if is_match:
            correct += 1
        results.append({
            "expected": row["output"],
            "predicted": pred,
            "match": is_match,
        })

    accuracy = (correct / len(records)) * 100.0 if records else 0.0
    summary = {
        "model": args.model,
        "samples": len(records),
        "correct": correct,
        "accuracy_pct": round(accuracy, 2),
        "details": results,
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nModel: {args.model} | Accuracy: {accuracy:.2f}% ({correct}/{len(records)})")

if __name__ == "__main__":
    main()