import json
import os
import random

def write_jsonl(path, records):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def main():
    input_path = "data/raw/formatted_all.jsonl"
    with open(input_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    random.seed(42)
    random.shuffle(records)

    eval_size = 1000
    eval_records = records[:eval_size]
    train_records = records[eval_size:]
    calib_records = train_records[:128]

    write_jsonl("data/processed/train.jsonl", train_records)
    write_jsonl("data/processed/eval.jsonl", eval_records)
    write_jsonl("data/calibration/calib_samples.jsonl", calib_records)

    print(f"Train samples: {len(train_records)}")
    print(f"Eval samples:  {len(eval_records)}")
    print(f"Calib samples: {len(calib_records)}")

if __name__ == "__main__":
    main()