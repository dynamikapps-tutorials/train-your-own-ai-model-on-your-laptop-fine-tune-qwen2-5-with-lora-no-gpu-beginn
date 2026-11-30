import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from peft import LoraConfig, get_peft_model
from trl import SFTConfig, SFTTrainer

set_seed(42)  # same starting point every run, so results are repeatable
base = "Qwen/Qwen2.5-0.5B-Instruct"
dataset = load_dataset("json", data_files="data.jsonl", split="train")
tokenizer = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)

# LoRA: freeze the original weights and train small adapter matrices beside them
lora = LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM")
model = get_peft_model(model, lora)
model.print_trainable_parameters()

args = SFTConfig(
    output_dir="checkpoints",
    max_steps=20,
    per_device_train_batch_size=8,
    learning_rate=3e-4,
    warmup_steps=2,
    max_length=128,
    logging_steps=2,
    save_strategy="no",
    report_to="none",
    use_cpu=True,
    bf16=False,  # most laptop CPUs have no fast bfloat16, so keep full precision
)
trainer = SFTTrainer(model=model, args=args, train_dataset=dataset, processing_class=tokenizer)
trainer.train()
trainer.save_model("my_ai_model")
print("Saved adapter to my_ai_model")
