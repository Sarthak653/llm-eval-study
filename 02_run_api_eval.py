import argparse
import json
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import BadRequestError, OpenAI, RateLimitError
import os

PROMPTS_PATH = Path("data/prompts.jsonl")
OUTPUT_PATH = Path("results/api_responses.jsonl")


def create_with_retry(client, **kwargs):
    delay = 5
    for _ in range(8):
        try:
            return client.chat.completions.create(**kwargs)
        except RateLimitError:
            print(f"Rate limited, retrying in {delay}s...")
            time.sleep(delay)
            delay = min(delay * 2, 60)
    raise RuntimeError("Rate limit persisted after retries")


def load_jsonl(path: Path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    load_dotenv()
    client = OpenAI(
        api_key=os.environ["TARGET_API_KEY"],
        base_url=os.environ["TARGET_BASE_URL"],
    )
    model = os.environ["TARGET_MODEL"]

    prompts = load_jsonl(PROMPTS_PATH)
    if args.limit is not None:
        prompts = prompts[: args.limit]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    done_ids = {row["id"] for row in load_jsonl(OUTPUT_PATH)}

    with OUTPUT_PATH.open("a", encoding="utf-8") as out:
        for prompt in prompts:
            if prompt["id"] in done_ids:
                print(f"Skipping id={prompt['id']} (already done)")
                continue
            start = time.perf_counter()
            request = {
                "model": model,
                "messages": [{"role": "user", "content": prompt["question"]}],
                "max_tokens": 1024,
            }
            try:
                response = create_with_retry(
                    client, reasoning_effort="low", **request
                )
            except BadRequestError:
                response = create_with_retry(client, **request)
            latency = time.perf_counter() - start
            row = {
                "id": prompt["id"],
                "question": prompt["question"],
                "model": model,
                "response": response.choices[0].message.content,
                "latency_sec": round(latency, 3),
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            done_ids.add(prompt["id"])
            print(f"id={prompt['id']} latency={latency:.2f}s")

    print(f"Done. Results in {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
