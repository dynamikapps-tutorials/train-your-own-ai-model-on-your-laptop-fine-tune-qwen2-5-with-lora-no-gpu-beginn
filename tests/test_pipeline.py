"""The whole video, end to end, on a tiny stand-in model:
gen_data.py -> train.py -> ask.py -> merge.py -> use_merged.py -> app.py.

Tests run in file order and share one project folder (the `workdir` fixture).
"""
import json

import pytest
from conftest import run_script

LINEAR = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


def test_train_saves_a_lora_adapter(workdir, capsys):
    import torch
    from safetensors.torch import load_file

    run_script(workdir, "gen_data.py")
    run_script(workdir, "train.py")
    out = capsys.readouterr().out
    assert "trainable params" in out
    assert "Saved adapter to my_ai_model" in out

    adapter = workdir / "my_ai_model"
    config = json.loads((adapter / "adapter_config.json").read_text())
    assert config["r"] == 16
    assert config["lora_alpha"] == 32
    assert config["task_type"] == "CAUSAL_LM"
    assert config["peft_type"] == "LORA"
    # "all-linear" = every linear layer in every block, but not the output head
    assert {m.rsplit(".", 1)[-1] for m in config["target_modules"]} == LINEAR

    args = torch.load(adapter / "training_args.bin", weights_only=False)
    assert args.max_steps == 20
    assert args.per_device_train_batch_size == 8
    assert args.learning_rate == 3e-4
    assert args.warmup_steps == 2
    assert args.max_length == 128
    assert args.use_cpu is True and args.bf16 is False
    assert args.save_strategy == "no"

    # LoRA starts with B = 0; non-zero B means the optimizer really trained it.
    weights = load_file(adapter / "adapter_model.safetensors")
    lora_b = [t for k, t in weights.items() if "lora_B" in k]
    assert lora_b, "no LoRA weights saved"
    assert all(torch.isfinite(t).all() for t in weights.values())
    assert sum(float(t.abs().sum()) for t in lora_b) > 0
    # Only the small adapter is saved, never the full model.
    assert not any("lora" not in k for k in weights)


def test_ask_base_and_with_adapter(workdir, capsys):
    run_script(workdir, "ask.py", "What are your business hours?")
    out = capsys.readouterr().out
    assert "Q: What are your business hours?" in out
    assert "\nA:" in out

    run_script(workdir, "ask.py", "What are your business hours?", "my_ai_model")
    out = capsys.readouterr().out
    assert "Q: What are your business hours?" in out
    assert "\nA:" in out


def test_ask_needs_a_question(workdir):
    with pytest.raises(IndexError):
        run_script(workdir, "ask.py")


def test_ask_rejects_a_missing_adapter_folder(workdir):
    with pytest.raises(Exception):
        run_script(workdir, "ask.py", "Who are you?", "no_such_adapter")


def test_merge_and_use_merged(workdir, capsys):
    from safetensors import safe_open

    run_script(workdir, "merge.py")
    assert "Saved standalone model to techflow-qwen" in capsys.readouterr().out
    merged = workdir / "techflow-qwen"
    assert (merged / "config.json").exists()
    assert (merged / "tokenizer_config.json").exists()
    with safe_open(str(merged / "model.safetensors"), "pt") as f:
        keys = list(f.keys())
        assert not any("lora" in k for k in keys)  # adapter folded into the weights
        assert f.get_tensor(keys[0]).dtype.is_floating_point
        assert str(f.get_tensor(keys[0]).dtype) == "torch.float16"

    run_script(workdir, "use_merged.py")
    assert isinstance(capsys.readouterr().out, str)


def test_streamlit_app_before_vs_after(workdir, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.chdir(workdir)
    at = AppTest.from_file(str(workdir / "app.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Training examples"] == "50"
    assert metrics["Training steps"] == "20"
    assert metrics["Adapter size"].endswith("MB")
    labels = [b.label for b in at.button]
    assert labels == ["Who are you?", "What are your business hours?", "Am I locked into a contract?"]

    at.button[0].click().run()
    assert not at.exception, at.exception
    assert "**You asked:** Who are you?" in [m.value for m in at.markdown]
    assert [s.value for s in at.subheader] == ["BEFORE: base Qwen", "AFTER: with my_ai_model"]
    assert len(at.chat_message) == 2
    assert [m.avatar for m in at.chat_message] == ["🤖", "✅"]


def test_adapter_changes_the_model(workdir):
    """Same prompt, adapter on vs off (the app's disable_adapter trick): the outputs must differ."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.float32)
    model = PeftModel.from_pretrained(model, str(workdir / "my_ai_model"))
    inputs = tokenizer.apply_chat_template([{"role": "user", "content": "What are your business hours?"}], add_generation_prompt=True, return_tensors="pt", return_dict=True)
    with torch.no_grad():
        after = model(**inputs).logits
        with model.disable_adapter():
            before = model(**inputs).logits
    assert not torch.allclose(before, after)
