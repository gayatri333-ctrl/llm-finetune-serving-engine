#!/usr/bin/env bash
set -e

python3 -m vllm.entrypoints.openai.api_server \
  --model models/llama3_8b_awq \
  --served-model-name llama3-8b-sql-awq \
  --quantization awq \
  --dtype half \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.90 \
  --port 8000