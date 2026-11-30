import os
import time
import torch
import streamlit as st
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

st.set_page_config(page_title="TechFlow fine-tune", layout="wide")
BASE = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER = "my_ai_model"
QUESTIONS = ["Who are you?", "What are your business hours?", "Am I locked into a contract?"]

@st.cache_resource
def load():
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    return tokenizer, PeftModel.from_pretrained(model, ADAPTER)

def ask(question, fine_tuned):
    tokenizer, model = load()
    messages = [{"role": "user", "content": question}]
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    start = time.time()
    if fine_tuned:
        out = model.generate(**inputs, max_new_tokens=60, do_sample=False)
    else:
        with model.disable_adapter():  # same weights, adapter switched off = the original Qwen
            out = model.generate(**inputs, max_new_tokens=60, do_sample=False)
    answer = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return answer.strip(), time.time() - start

examples = sum(1 for line in open("data.jsonl") if line.strip())
steps = torch.load(os.path.join(ADAPTER, "training_args.bin"), weights_only=False).max_steps
size_mb = sum(os.path.getsize(os.path.join(ADAPTER, f)) for f in os.listdir(ADAPTER)) / 1e6

st.title("Before vs after fine-tuning")
c1, c2, c3 = st.columns(3)
c1.metric("Training examples", examples)
c2.metric("Training steps", steps)
c3.metric("Adapter size", f"{size_mb:.0f} MB")

buttons = st.columns(len(QUESTIONS))
for col, q in zip(buttons, QUESTIONS):
    if col.button(q, use_container_width=True):
        st.session_state.question = q

load()  # loads the model while the page is open, so the first question is not slower
question = st.session_state.get("question")
if question:
    st.markdown(f"**You asked:** {question}")
    before, after = st.columns(2)
    with before:
        st.subheader("BEFORE: base Qwen")
        answer, secs = ask(question, fine_tuned=False)
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(answer.replace("$", "\\$"))
            st.caption(f"generated in {secs:.1f} s")
    with after:
        st.subheader("AFTER: with my_ai_model")
        answer, secs = ask(question, fine_tuned=True)
        with st.chat_message("assistant", avatar="✅"):
            st.markdown(answer.replace("$", "\\$"))
            st.caption(f"generated in {secs:.1f} s")
