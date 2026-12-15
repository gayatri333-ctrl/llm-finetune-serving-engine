import os
import yaml
from unsloth import FastLanguageModel

def main():
    with open("configs/lora_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    adapter_dir = cfg["training"]["output_dir"]
    merged_dir = cfg["training"]["merged_output_dir"]
    max_seq_length = cfg["model"]["max_seq_length"]

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=adapter_dir,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )

    os.makedirs(merged_dir, exist_ok=True)
    model.save_pretrained_merged(
        merged_dir,
        tokenizer,
        save_method="merged_16bit",
    )
    print(f"Merged 16-bit model saved to {merged_dir}")

if __name__ == "__main__":
    main()