# Train your own AI model on your laptop: fine-tune Qwen2.5 with LoRA (no GPU)

Video: https://www.youtube.com/watch?v=2w6qoi9mAno

This project teaches a small open model, **Qwen2.5-0.5B-Instruct**, to answer
as the virtual assistant of a made-up business, *TechFlow Solutions*
(an IT support and web design company). You write 50 question-and-answer pairs,
train a tiny **LoRA adapter** on your laptop's CPU, and compare the model's
answers before and after training.

LoRA keeps the original model frozen and trains small extra matrices beside it,
so training fits on an ordinary laptop and the result is a few-megabyte
adapter folder instead of a whole new model.

All business details in the dataset (name, hours, prices, phone number,
founder, email at `techflow.example`) are invented for the demo.

## What's in here

| File | What it does |
| --- | --- |
| `gen_data.py` | Writes `data.jsonl`: 10 facts, each asked 5 different ways (50 chat examples). |
| `ask.py` | Asks the model one question. Pass an adapter folder as a second argument to use your trained version. |
| `train.py` | LoRA fine-tune on the CPU (r=16, alpha=32, all linear layers, 20 steps). Saves the adapter to `my_ai_model/`. |
| `merge.py` | Folds the adapter into the base model and saves a standalone model to `techflow-qwen/`. |
| `use_merged.py` | Chats with the merged model through a `transformers` pipeline. |
| `app.py` | Streamlit page: base Qwen vs your fine-tuned model, side by side. |
| `tests/` | Automated checks that run the whole pipeline on a tiny stand-in model. |

## Prerequisites

- Python 3.10 or newer (`python3 --version`) and pip (`python3 -m pip --version`)
- macOS or Linux terminal (Windows: use WSL)
- **RAM:** 8 GB minimum, 16 GB comfortable
- **Disk:** about 5 GB free (the venv is about 1.3 GB, the model download about 1 GB,
  and the merged model another 1 GB)
- **No GPU needed.** Everything runs on the CPU.
- Internet access for the first run: the model is downloaded from Hugging Face
  into `~/.cache/huggingface` (about 950 MB).

## Time expectations

- Installing packages: a few minutes.
- First model download: about 1 GB, depends on your connection.
- `train.py`: 20 steps of 8 examples, about 2 to 3 minutes on 4 CPU cores
  (about 6 seconds per step). Slower machines take longer.
- Each `ask.py` answer: a few seconds once the model is loaded.

## Install

PyTorch comes from the PyTorch **CPU** index. That build is much smaller than
the default one because it leaves out the NVIDIA GPU libraries you don't need.

```bash
python3 -m venv venv
. venv/bin/activate
pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.14.1
pip install --no-cache-dir -r requirements.txt
python3 -c 'import torch, transformers, trl, peft, datasets; print("all imports ok")'
```

On macOS the CPU index serves the normal macOS build, which is fine.

Optional: download the model ahead of time.

```bash
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct')"
```

## Run it, step by step

1. **Make the training data** (50 examples):

   ```bash
   python3 gen_data.py
   wc -l data.jsonl
   head -n 2 data.jsonl
   ```

2. **Ask the original model first.** It makes up business hours and says it is Qwen:

   ```bash
   python3 ask.py "What are your business hours?"
   python3 ask.py "Who are you?"
   ```

3. **Train the LoRA adapter:**

   ```bash
   python3 train.py
   ls -la my_ai_model
   ```

   It prints `trainable params: 8,798,208 || all params: 502,830,976 || trainable%: 1.7497`:
   LoRA trains under 2% of the weights. The loss drops from about 4.4 to about 0.3
   over the 20 steps, and the adapter file is about 35 MB.

4. **Ask again with the adapter attached:**

   ```bash
   python3 ask.py "What are your business hours?" my_ai_model
   python3 ask.py "My email stopped working at 11pm. Can anyone help?" my_ai_model
   python3 ask.py "Am I locked into a contract?" my_ai_model
   ```

   "11pm" never appears in the training data (`grep -ci '11pm' data.jsonl`),
   so a good answer here shows the model learned the facts, not just the
   sentences. Try `"How much is IT support for 10 people?"` to see where a
   0.5B model breaks: it still gets arithmetic wrong.

5. **Merge into a standalone model** (optional):

   ```bash
   python3 merge.py
   du -sh my_ai_model techflow-qwen
   python3 use_merged.py
   ```

6. **Before vs after app:**

   ```bash
   streamlit run app.py --server.headless true --server.port 8501 --browser.gatherUsageStats false --server.fileWatcherType none
   ```

   Open http://localhost:8501 and click a question. The left column is the
   base model (the adapter switched off); the right column is your fine-tuned
   model.

## Automated check

The tests never download Qwen. They build a tiny model with the same Qwen2
architecture (random weights) and a tiny tokenizer, point the scripts at it,
and run the whole pipeline unchanged: generate data, train the LoRA adapter for
the real 20 steps, ask with and without the adapter, merge, use the merged
model, and drive the Streamlit app. They also check the data format, the LoRA
and training settings saved with the adapter, and that training really changed
the model's output.

<!-- reelez:setup -->
```bash
python3 -m venv venv
. venv/bin/activate
pip install --quiet --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.14.1
pip install --quiet --no-cache-dir -r requirements-check.txt
```
<!-- reelez:end -->

<!-- reelez:run -->
```bash
. venv/bin/activate
python3 -m pytest -q tests
```
<!-- reelez:end -->

## Model license

Qwen2.5-0.5B-Instruct is released by the Qwen team under the Apache 2.0 license; see its
[model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).

License: MIT
