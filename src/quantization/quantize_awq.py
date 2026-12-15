import json
import os
import yaml
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer

ALPACA_PROMPT = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{}

### Input:
{}

### Response:
{}"""

def load_calibration_texts(jsonl_path, max_samples=128):
    texts = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            formatted = ALPACA_PROMPT.format(
                row["instruction"], row["input"], row["output"]
            )
            texts.append(formatted)
            if len(texts) >= max_samples:
                break
    return texts

def main():
    with open("configs/quant_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["quantization"]

    model_path = cfg["merged_model_dir"]
    quant_path = cfg["quant_output_dir"]

    quant_config = {
        "zero_point": cfg["zero_point"],
        "q_group_size": cfg["q_group_size"],
        "w_bit": cfg["w_bit"],
        "version": cfg["version"],
    }

    print(f"Loading merged 16-bit model from {model_path}...")
    model = AutoAWQForCausalLM.from_pretrained(model_path, safetensors=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    calib_data = load_calibration_texts(
        cfg["calib_data_path"], max_samples=cfg["max_calib_samples"]
    )

    print(f"Quantizing to 4-bit AWQ using {len(calib_data)} calibration samples...")
    model.quantize(
        tokenizer,
        quant_config=quant_config,
        calib_data=calib_data,
        max_calib_samples=cfg["max_calib_samples"],
        max_calib_seq_len=cfg["max_calib_seq_len"],
    )

    os.makedirs(quant_path, exist_ok=True)
    model.save_quantized(quant_path)
    tokenizer.save_pretrained(quant_path)
    print(f"Saved 4-bit AWQ model to {quant_path}")

if __name__ == "__main__":
    main()