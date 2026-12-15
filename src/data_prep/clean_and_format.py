import json
import os
from datasets import load_dataset

def main():
    os.makedirs("data/raw", exist_ok=True)
    
    # Example: 78k+ Text-to-SQL pairs (we will sample 10,500 clean rows)
    # Swap with your preferred domain dataset if desired
    dataset = load_dataset("b-mc2/sql-create-context", split="train")
    dataset = dataset.shuffle(seed=42).select(range(10500))

    output_path = "data/raw/formatted_all.jsonl"
    valid_count = 0

    with open(output_path, "w", encoding="utf-8") as f:
        for row in dataset:
            question = row.get("question", "").strip()
            context = row.get("context", "").strip()
            answer = row.get("answer", "").strip()

            if not question or not answer:
                continue

            record = {
                "instruction": "Write an accurate SQL query to answer the user question using the provided table schema.",
                "input": f"Schema:\n{context}\n\nQuestion:\n{question}",
                "output": answer
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            valid_count += 1

    print(f"Saved {valid_count} formatted records to {output_path}")

if __name__ == "__main__":
    main()