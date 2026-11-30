import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = "Qwen/Qwen2.5-0.5B-Instruct"
model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
model = PeftModel.from_pretrained(model, "my_ai_model")
merged = model.merge_and_unload().to(torch.float16)
merged.save_pretrained("techflow-qwen")
AutoTokenizer.from_pretrained(base).save_pretrained("techflow-qwen")
print("Saved standalone model to techflow-qwen")
