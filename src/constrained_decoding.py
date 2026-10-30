import json

from llm_sdk import Small_LLM_Model


def vocabulary_loader(model: Small_LLM_Model):
    vocabs_path = model.get_path_to_vocab_file()
    with open(vocabs_path, "r", encoding="utf-8") as f:
        return json.load(f)


def json_ids_validation(vocab: dict):
    valid_character = set(
        'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'
        '0123456789*_.,:-+/\'!?()[]{}"ĠĊ'
    )
    valid = set()
    for token_str, token_id in vocab.items():
        if token_str and all(c in valid_character for c in token_str):
            valid.add(token_id)
    return valid


def build_system_prompt(functions):
    lines = [
        "STRICT SYSTEM RULE: Available functions"
    ]
    for fn in functions:
        params = ", ".join(
            f"{name}: {info.type}"
            for name, info in fn.parameters.items()
        )
        lines.append(f" --{fn.name}({params}): {fn.description}")
    lines.append('\nOutput ONLY valid JSON: {"name": <fn>, "args": {<args>}}')
    return "\n".join(lines)


def get_suitable_valid_token(logits: list[float],  valid_id):
    return max(valid_id, key=lambda i: logits[i])
