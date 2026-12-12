import json

from src.attacks import (add_comments, attack_completion, normalize_whitespace, reformat, rename_variables,
                         reorder_keys, strip_comments)

CODE = '''from typing import List

def total_even(numbers: List[int], scale=2) -> int:
    # sum the even numbers
    result = 0
    for n in numbers:
        if n % 2 == 0:
            result += n * scale
    return result
'''


def run(code, *args):
    env = {}
    exec(code, env)
    return env["total_even"](*args)


def test_rename_preserves_behaviour_and_layout():
    new = rename_variables(CODE)
    assert "result" not in new and "numbers:" not in new and "total_even" in new and "List" in new
    assert run(new, [1, 2, 3, 4]) == run(CODE, [1, 2, 3, 4]) == 12
    assert new.count("\n") == CODE.count("\n") and "# sum the even numbers" in new


def test_reformat_and_comments():
    for attack in (reformat, strip_comments, add_comments):
        assert run(attack(CODE), [2, 4], 3) == 18
    assert "#" not in strip_comments(CODE)
    assert add_comments(CODE).count("# next block") == 3


def test_attack_completion_only_touches_code_block():
    text = "Here is the code:\n```python\n" + CODE + "```\nIt sums evens."
    out = attack_completion(text, rename_variables, "code")
    assert out.startswith("Here is the code:") and out.endswith("It sums evens.") and "v0" in out


def test_json_attacks():
    text = '{\n  "a": 1,\n  "b": {"x": [1, 2], "y": null}\n}'
    reordered = reorder_keys(text)
    assert json.loads(reordered) == json.loads(text)
    assert list(json.loads(reordered)) == ["b", "a"]
    compact = normalize_whitespace(text)
    assert json.loads(compact) == json.loads(text) and " " not in compact
