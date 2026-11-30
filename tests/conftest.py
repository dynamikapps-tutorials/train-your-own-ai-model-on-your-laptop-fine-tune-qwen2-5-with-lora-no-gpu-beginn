"""Test helpers.

The real Qwen2.5-0.5B-Instruct download is about 1 GB, so the tests never
fetch it. Instead they build a TINY Qwen2-architecture model (random weights)
and a tiny tokenizer on disk, then redirect "Qwen/Qwen2.5-0.5B-Instruct" to
that folder. The project scripts run unchanged, end to end, against it.
"""
import os

# Fail loudly if anything tries to reach the Hugging Face Hub.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import json
import runpy
import shutil
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parent.parent
BASE = "Qwen/Qwen2.5-0.5B-Instruct"

# A plain ChatML template: the same <|im_start|>role ... <|im_end|> layout Qwen uses.
CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)
SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]


def _build_tiny_base(folder: Path) -> None:
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    # Byte-level BPE tokenizer trained on a few sentences, like Qwen's (but tiny).
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400,
        special_tokens=SPECIAL,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    corpus = [
        "TechFlow Solutions is open Monday to Friday, 8 AM to 6 PM.",
        "Who are you? What are your business hours? Am I locked into a contract?",
        "user assistant system",
    ]
    tok.train_from_iterator(corpus, trainer)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>"],
    )
    tokenizer.chat_template = CHAT_TEMPLATE
    tokenizer.save_pretrained(folder)

    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        tie_word_embeddings=True,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    model = Qwen2ForCausalLM(config)
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.save_pretrained(folder)


@pytest.fixture(scope="session")
def tiny_base(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("tiny-qwen")
    _build_tiny_base(folder)
    return folder


@pytest.fixture(scope="session")
def workdir(tmp_path_factory, tiny_base) -> Path:
    """A fresh project folder holding only the scripts, shared by the e2e tests."""
    folder = tmp_path_factory.mktemp("project")
    for name in ["gen_data.py", "train.py", "ask.py", "merge.py", "use_merged.py", "app.py"]:
        shutil.copy(PROJECT / name, folder / name)
    return folder


@pytest.fixture(autouse=True)
def redirect_base_model(monkeypatch, tiny_base):
    """Point "Qwen/Qwen2.5-0.5B-Instruct" at the tiny local model."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    for cls in (AutoModelForCausalLM, AutoTokenizer):
        original = cls.from_pretrained.__func__

        def patched(klass, name, *args, _original=original, **kwargs):
            if name == BASE:
                name = str(tiny_base)
            return _original(klass, name, *args, **kwargs)

        monkeypatch.setattr(cls, "from_pretrained", classmethod(patched))


def run_script(folder: Path, name: str, *argv: str) -> None:
    """Run a project script exactly like `python3 name argv...` from `folder`."""
    old_cwd, old_argv = os.getcwd(), sys.argv
    os.chdir(folder)
    sys.argv = [name, *argv]
    try:
        runpy.run_path(str(folder / name), run_name="__main__")
    finally:
        os.chdir(old_cwd)
        sys.argv = old_argv


def read_jsonl(path: Path) -> list:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
