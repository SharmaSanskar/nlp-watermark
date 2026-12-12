import pytest

from src.utils import RAW, read_jsonl
from src.correctness import check_code, extract_code, extract_json, run_program, validate


def test_extract_code():
    assert extract_code("Here:\n```python\nx = 1\n```\nDone") == "x = 1\n"
    assert extract_code("```python\ndef f():\n    return 2\n") == "def f():\n    return 2\n"  # truncated
    assert extract_code("x = 3") == "x = 3"


def test_run_program_pass_fail():
    assert run_program("assert 1 + 1 == 2") == "pass"
    assert run_program("assert 1 + 1 == 3") == "fail"
    assert run_program("raise SystemExit(1)") == "fail"


def test_timeout_fires_on_infinite_loop():
    assert run_program("while True:\n    pass", timeout=1) == "timeout"


def test_network_blocked():
    code = "import socket\ntry:\n    socket.socket()\nexcept OSError:\n    raise SystemExit(0)\nraise SystemExit(1)"
    assert run_program(code) == "pass"


def test_runs_in_temp_dir():
    assert run_program("import os\nassert 'nlp-watermark' not in os.getcwd()") == "pass"


@pytest.mark.skipif(not (RAW / "humaneval.jsonl").exists(), reason="run download_data.py")
def test_humaneval_reference_solutions_pass():
    for t in read_jsonl(RAW / "humaneval.jsonl")[:10]:
        assert check_code(t["task_id"], t, t["canonical_solution"]) == "pass", t["task_id"]  # body only
        full = "```python\n" + t["prompt"] + t["canonical_solution"] + "```"
        assert check_code(t["task_id"], t, full) == "pass", t["task_id"]  # whole function in a fence


@pytest.mark.skipif(not (RAW / "mbpp.jsonl").exists(), reason="run download_data.py")
def test_mbpp_reference_solutions_pass():
    for t in read_jsonl(RAW / "mbpp.jsonl")[:10]:
        assert check_code(f"MBPP/{t['task_id']}", t, "```python\n" + t["code"] + "\n```") == "pass", t["task_id"]


SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}


def test_json_outcomes():
    assert validate('```json\n{"a": 1}\n```', SCHEMA) == "valid"
    assert validate('Sure! {"a": 1} hope that helps', SCHEMA) == "valid"
    assert validate('{"a": "x"}', SCHEMA) == "invalid"
    assert validate('{"a": 1', SCHEMA) == "unparseable"
    assert validate('{"a": 1}', {"$ref": "#/definitions/missing"}) == "schema_error"


def test_extract_json():
    assert extract_json('text [1, 2] more') == "[1, 2]"
