"""Attacks that shouldn't change what the output does.

make_eval_sets.py re-runs the tests / schema check afterwards to make sure.
Attacks raise if they can't handle the input.
"""
import ast
import builtins
import io
import json
import tokenize

import black

from src.correctness import extract_code, extract_json


# ---- code ----

def edit_tokens(code, new_text):
    """Rewrite code token by token. new_text(tok, prev_tok) returns replacement text or None."""
    lines = code.splitlines(keepends=True)
    edits, prev = [], None
    for tok in tokenize.generate_tokens(io.StringIO(code).readline):
        replacement = new_text(tok, prev)
        if replacement is not None:
            edits.append((tok.start, tok.end, replacement))
        if tok.type not in (tokenize.NL, tokenize.COMMENT):
            prev = tok
    for (row, c0), (_, c1), text in reversed(edits):  # go right to left so columns stay valid
        line = lines[row - 1]
        lines[row - 1] = line[:c0] + text + line[c1:]
    return "".join(lines)


def rename_variables(code):
    """Rename params and assigned locals to v0, v1, ...

    Function names, imports, attributes and builtins are left alone.
    """
    tree = ast.parse(code)
    keep = set(dir(builtins))
    names = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            keep.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            keep.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.arg) and node.arg not in ("self", "cls"):
            names.append(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.append(node.id)
    mapping = {}
    for n in names:
        if n not in keep and n not in mapping:
            mapping[n] = f"v{len(mapping)}"

    def new_text(tok, prev):
        after_dot = prev is not None and prev.string == "."
        if tok.type == tokenize.NAME and tok.string in mapping and not after_dot:
            return mapping[tok.string]
        return None
    return edit_tokens(code, new_text)


def reformat(code):
    return black.format_str(code, mode=black.Mode())


def strip_comments(code):
    return edit_tokens(code, lambda tok, prev: "" if tok.type == tokenize.COMMENT else None)


def add_comments(code):
    """Insert a "# next block" comment above every line that opens a block."""
    out = []
    for line in code.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.endswith(":") and not stripped.startswith("#"):
            indent = line[: len(line) - len(line.lstrip())]
            out.append(f"{indent}# next block\n")
        out.append(line)
    return "".join(out)


# ---- json ----

def reverse_keys(value):
    """Reverse the key order of every dict, recursively."""
    if isinstance(value, dict):
        return {k: reverse_keys(value[k]) for k in reversed(list(value))}
    if isinstance(value, list):
        return [reverse_keys(v) for v in value]
    return value


def reorder_keys(text):
    """Reverse JSON key order, keeping indented or compact layout as it was."""
    value = reverse_keys(json.loads(text))
    return json.dumps(value, indent=2) if "\n" in text else json.dumps(value)


def normalize_whitespace(text):
    return json.dumps(json.loads(text), separators=(",", ":"))


CODE_ATTACKS = {"rename": rename_variables, "reformat": reformat,
                "strip_comments": strip_comments, "add_comments": add_comments}
JSON_ATTACKS = {"reorder_keys": reorder_keys, "whitespace": normalize_whitespace}


def attack_completion(completion, attack, domain):
    """Apply the attack to the code / json part only and leave the rest of the text alone."""
    part = extract_code(completion) if domain == "code" else extract_json(completion)
    new_part = attack(part)
    if new_part == part:
        raise ValueError("attack changed nothing")
    return completion.replace(part, new_part, 1)
