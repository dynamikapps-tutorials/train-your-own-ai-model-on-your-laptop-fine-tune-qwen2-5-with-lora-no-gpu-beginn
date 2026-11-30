from transformers import pipeline

pipe = pipeline("text-generation", model="techflow-qwen", dtype="float32")
messages = [{"role": "user", "content": "Who am I chatting with?"}]
result = pipe(messages, max_new_tokens=40, do_sample=False)
print(result[0]["generated_text"][-1]["content"])
