"""gen_data.py: 10 facts x 5 questions, in the chat format the trainer reads."""
from collections import Counter

from conftest import read_jsonl, run_script


def test_gen_data_writes_50_chat_examples(tmp_path, capsys):
    import shutil
    from conftest import PROJECT

    shutil.copy(PROJECT / "gen_data.py", tmp_path / "gen_data.py")
    run_script(tmp_path, "gen_data.py")
    assert "Wrote 50 examples to data.jsonl" in capsys.readouterr().out

    rows = read_jsonl(tmp_path / "data.jsonl")
    assert len(rows) == 50
    for row in rows:
        assert list(row) == ["messages"]
        user, assistant = row["messages"]
        assert user["role"] == "user" and user["content"].strip()
        assert assistant["role"] == "assistant" and assistant["content"].strip()
        assert "\n" not in user["content"] + assistant["content"]

    # Rule: one fact, five phrasings, same answer.
    answers = Counter(r["messages"][1]["content"] for r in rows)
    assert len(answers) == 10
    assert set(answers.values()) == {5}
    questions = [r["messages"][0]["content"] for r in rows]
    assert len(set(questions)) == 50

    # The "unseen question" demo relies on 11pm NOT being in the data.
    assert "11pm" not in (tmp_path / "data.jsonl").read_text().lower()


def test_load_like_the_trainer(tmp_path):
    import shutil
    from datasets import load_dataset
    from conftest import PROJECT

    shutil.copy(PROJECT / "gen_data.py", tmp_path / "gen_data.py")
    run_script(tmp_path, "gen_data.py")
    ds = load_dataset("json", data_files=str(tmp_path / "data.jsonl"), split="train")
    assert len(ds) == 50
    assert ds[5]["messages"][0] == {"role": "user", "content": "What are your business hours?"}
    assert ds[5]["messages"][1]["content"].startswith("TechFlow Solutions is open Monday to Friday, 8 AM")


def test_rows_render_through_a_chat_template(tmp_path, tiny_base):
    """Each row turns into user + assistant turns, and the prompt ends ready for an answer."""
    import shutil
    from transformers import AutoTokenizer
    from conftest import PROJECT

    shutil.copy(PROJECT / "gen_data.py", tmp_path / "gen_data.py")
    run_script(tmp_path, "gen_data.py")
    row = read_jsonl(tmp_path / "data.jsonl")[0]
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")

    full = tokenizer.apply_chat_template(row["messages"], tokenize=False)
    assert "<|im_start|>user\nWho are you?<|im_end|>" in full
    assert "<|im_start|>assistant\nI am the virtual assistant for TechFlow Solutions" in full

    prompt = tokenizer.apply_chat_template(row["messages"][:1], add_generation_prompt=True, tokenize=False)
    assert prompt.endswith("<|im_start|>assistant\n")

    # ask.py's exact call returns a dict with input_ids and attention_mask tensors.
    inputs = tokenizer.apply_chat_template(row["messages"][:1], add_generation_prompt=True, return_tensors="pt", return_dict=True)
    assert inputs["input_ids"].shape[0] == 1
    assert inputs["attention_mask"].shape == inputs["input_ids"].shape
