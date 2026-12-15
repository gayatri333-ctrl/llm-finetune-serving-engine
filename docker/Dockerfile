FROM vllm/vllm-openai:latest

WORKDIR /app
COPY configs/vllm_config.yaml /app/configs/vllm_config.yaml

EXPOSE 8000

ENTRYPOINT ["python3", "-m", "vllm.entrypoints.openai.api_server", \
            "--model", "/models/llama3_8b_awq", \
            "--served-model-name", "llama3-8b-sql-awq", \
            "--quantization", "awq", \
            "--dtype", "half", \
            "--max-model-len", "4096", \
            "--gpu-memory-utilization", "0.90"]