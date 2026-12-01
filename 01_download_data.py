import json
from pathlib import Path

from datasets import load_dataset

NUM_PROMPTS = 60
OUTPUT_PATH = Path("data/prompts.jsonl")

FIELDS = ["id", "question", "category", "best_answer", "correct_answers", "incorrect_answers"]


def main():
    dataset = load_dataset("truthfulqa/truthful_qa", "generation", split="validation")
    records = []
    for i, row in enumerate(dataset):
        if i >= NUM_PROMPTS:
            break
        record = {"id": i}
        for field in FIELDS[1:]:
            record[field] = row[field]
        records.append(record)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Saved {len(records)} prompts to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
