import argparse
import asyncio
import json
import time
import aiohttp

PROMPT_TEMPLATE = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{}

### Input:
{}

### Response:
"""

async def send_request(session, url, model, prompt):
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": 128,
        "temperature": 0.0,
    }
    start = time.perf_counter()
    async with session.post(f"{url}/v1/completions", json=payload) as resp:
        data = await resp.json()
        elapsed = time.perf_counter() - start
        tokens = data.get("usage", {}).get("completion_tokens", 0)
        return elapsed, tokens

async def run_benchmark(url, model, eval_file, num_requests):
    with open(eval_file, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()][:num_requests]

    prompts = [PROMPT_TEMPLATE.format(r["instruction"], r["input"]) for r in rows]

    async with aiohttp.ClientSession() as session:
        t0 = time.perf_counter()
        tasks = [send_request(session, url, model, p) for p in prompts]
        results = await asyncio.gather(*tasks)
        total_time = time.perf_counter() - t0

    latencies = [r[0] for r in results]
    total_tokens = sum(r[1] for r in results)
    throughput = total_tokens / total_time if total_time > 0 else 0.0

    print(f"--- vLLM Throughput Benchmark ({model}) ---")
    print(f"Concurrent Requests : {len(prompts)}")
    print(f"Total Wall Time     : {total_time:.2f} s")
    print(f"Total Output Tokens : {total_tokens}")
    print(f"Throughput          : {throughput:.2f} tokens/sec")
    print(f"Avg Request Latency : {sum(latencies)/len(latencies):.2f} s")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--eval-file", default="data/processed/eval.jsonl")
    parser.add_argument("--requests", type=int, default=100)
    args = parser.parse_args()
    asyncio.run(run_benchmark(args.url, args.model, args.eval_file, args.requests))