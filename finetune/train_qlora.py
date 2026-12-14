"""QLoRA Fine-Tuning script for DugoutAI Router Agent (GPU / Google Colab).

Dependencies (install di GPU environment / Colab):
    pip install -U torch transformers datasets peft trl bitsandbytes accelerate

Jalankan:
    python finetune/train_qlora.py
"""

import inspect
from pathlib import Path
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
FINETUNE_DIR = Path(__file__).resolve().parent
TRAIN_FILE = str(FINETUNE_DIR / "router_train.jsonl")
VAL_FILE = str(FINETUNE_DIR / "router_val.jsonl")
OUTPUT_DIR = str(FINETUNE_DIR / "checkpoints" / "router-lora")


def main() -> None:
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    dataset = load_dataset(
        "json",
        data_files={"train": TRAIN_FILE, "validation": VAL_FILE},
    )

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    sft_params = inspect.signature(SFTConfig.__init__).parameters
    seq_kw = {"max_length": 1024} if "max_length" in sft_params else {"max_seq_length": 1024}

    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=5,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        fp16=True,
        report_to="none",
        **seq_kw,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        peft_config=lora_config,
        processing_class=tokenizer,
    )

    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"[OK] LoRA adapter tersimpan di: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
