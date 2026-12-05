import json
from typing import Iterable

from llm_sdk import Small_LLM_Model

from .models.functions_definition import FunctionDefinition


def vocabulary_loader(model: Small_LLM_Model) -> dict[str, int]:
    """Load the vocabulary of the model.

    Args:
        model: The loaded language model.

    Returns:
        A dictionary mapping each token string to its token id.

    Raises:
        RuntimeError: If the vocabulary file cannot be read or does not
            have the expected format.
    """
    try:
        path = model.get_path_to_vocab_file()
        with open(path, "r", encoding="utf-8") as f:
            vocab = json.load(f)
    except (OSError, ValueError) as e:
        raise RuntimeError(f"Cannot load vocabulary: {e}") from e
    if not isinstance(vocab, dict) or not vocab:
        raise RuntimeError("Unexpected or empty vocabulary format.")
    return vocab


def build_token_text_map(
    model: Small_LLM_Model,
    vocab: dict[str, int],
) -> dict[int, str]:
    """Build a mapping from token id to decoded text using the public SDK API.

    Args:
        model: The loaded language model.
        vocab: Mapping of token strings to token ids.

    Returns:
        Dictionary mapping each valid token id to its decoded string.

    Raises:
        RuntimeError: If no token text could be mapped.
    """
    token_texts: dict[int, str] = {}
    for _, token_id in vocab.items():
        if not isinstance(token_id, int) or token_id < 0:
            continue
        if token_id in token_texts:
            continue
        try:
            decoded = model.decode([token_id])
        except Exception:
            continue
        if decoded:
            token_texts[token_id] = decoded
    if not token_texts:
        raise RuntimeError("Failed to build token text mapping.")
    return token_texts


def json_ids_validation(vocab: dict[str, int]) -> set[int]:
    """Select token ids made only of characters allowed in JSON text.

    Args:
        vocab: Mapping of token strings to token ids.

    Returns:
        The set of token ids that pass the character filter.
    """
    valid_character = set(
        'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'
        '0123456789 _.,:-+/\'!?()[]{}"\\n\\r\\tĠĊ'
    )
    valid: set[int] = set()
    for token_str, token_id in vocab.items():
        if (
            isinstance(token_str, str)
            and isinstance(token_id, int)
            and token_id >= 0
            and token_str
            and all(c in valid_character for c in token_str)
        ):
            valid.add(token_id)
    return valid


def build_system_prompt(functions: list[FunctionDefinition]) -> str:
    """Build the instruction text given to the model.

    Lists every available function with its parameters and description,
    then asks the model to answer with a single function call in JSON.

    Args:
        functions: The available function definitions.

    Returns:
        The system prompt as a single string.
    """
    lines: list[str] = [
        "STRICT SYSTEM RULE: Available functions"
    ]
    for fn in functions:
        params = ", ".join(
            f"{name}: {info.type}"
            for name, info in fn.parameters.items()
        )
        lines.append(
            f" --{fn.name}({params}) -> {fn.returns.type}: {fn.description}"
        )
    lines.append(
        '\nOutput ONLY valid JSON: {"name": "<fn_name>", "args": {...}}'
    )
    return "\n".join(lines)


def _is_valid_integer_prefix(candidate: str) -> bool:
    """Return True if candidate can be a prefix of a JSON integer."""
    if not candidate:
        return False
    if candidate == "-":
        return True
    start = 1 if candidate.startswith("-") else 0
    rest = candidate[start:]
    return bool(rest) and rest.isdigit()


def _is_valid_number_prefix(candidate: str) -> bool:
    """Return True if candidate can be a prefix of a JSON number."""
    if not candidate:
        return False
    if candidate in {"-", "."}:
        return True
    i = 0
    if candidate[i] == "-":
        i += 1
        if i == len(candidate):
            return True
    seen_digit = False
    seen_dot = False
    while i < len(candidate):
        ch = candidate[i]
        if ch.isdigit():
            seen_digit = True
        elif ch == "." and not seen_dot:
            seen_dot = True
        else:
            return False
        i += 1
    return seen_digit or seen_dot


def _is_valid_boolean_prefix(candidate: str) -> bool:
    """Return True if candidate is a prefix of 'true' or 'false'."""
    return "true".startswith(candidate) or "false".startswith(candidate)


def _find_json_object_end(text: str) -> int | None:
    """Return index of matching '}' for top-level '{', or None if open."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return idx
    return None


def _extract_completed_fn_name(
    current_text: str,
    valid_fn_names: set[str],
) -> str | None:
    """Extract function name once '{"name": "<fn>"' is closed."""
    prefix = '{"name": "'
    if not current_text.startswith(prefix):
        return None
    rest = current_text[len(prefix):]
    escape = False
    for idx, ch in enumerate(rest):
        if escape:
            escape = False
        elif ch == "\\":
            escape = True
        elif ch == '"':
            candidate_name = rest[:idx]
            if candidate_name in valid_fn_names:
                return candidate_name
            return None
    return None


def _filter_value_tokens(
    expected_type: str,
    raw_value_tail: str,
    candidate_ids: Iterable[int],
    token_texts: dict[int, str],
) -> set[int]:
    """Filter tokens when generating a parameter value of a given type."""
    allowed: set[int] = set()
    stripped_tail = raw_value_tail.lstrip()

    if expected_type == "string":
        if not stripped_tail.startswith('"'):
            for tid in candidate_ids:
                piece = token_texts.get(tid, "")
                if piece and piece.lstrip().startswith('"'):
                    allowed.add(tid)
            return allowed

        # Inside a JSON string literal: allow characters until closing '"'
        in_str = True
        escape = False
        closed_string = False
        for ch in stripped_tail[1:]:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
                closed_string = True
                break

        if in_str and not closed_string:
            for tid in candidate_ids:
                piece = token_texts.get(tid, "")
                if not piece:
                    continue
                if "\n" in piece or "\r" in piece:
                    continue
                allowed.add(tid)
            return allowed

        # String closed: allow delimiter (',', '}', whitespace)
        for tid in candidate_ids:
            piece = token_texts.get(tid, "")
            s = piece.strip()
            if s in {",", "}"} or (piece and not piece.strip()):
                allowed.add(tid)
        return allowed

    if expected_type == "boolean":
        for tid in candidate_ids:
            piece = token_texts.get(tid, "")
            if not piece:
                continue
            combined = stripped_tail + piece
            if _is_valid_boolean_prefix(combined.strip()):
                allowed.add(tid)
            elif stripped_tail in {"true", "false"} and piece.strip() in {
                ",",
                "}",
            }:
                allowed.add(tid)
        return allowed

    if expected_type == "integer":
        for tid in candidate_ids:
            piece = token_texts.get(tid, "")
            if not piece:
                continue
            combined = (stripped_tail + piece).strip()
            if _is_valid_integer_prefix(combined):
                allowed.add(tid)
            elif _is_valid_integer_prefix(stripped_tail) and piece.strip() in {
                ",",
                "}",
            }:
                allowed.add(tid)
        return allowed

    # expected_type == "number"
    for tid in candidate_ids:
        piece = token_texts.get(tid, "")
        if not piece:
            continue
        combined = (stripped_tail + piece).strip()
        if _is_valid_number_prefix(combined):
            allowed.add(tid)
        elif _is_valid_number_prefix(stripped_tail) and piece.strip() in {
            ",",
            "}",
        }:
            allowed.add(tid)
    return allowed


def filter_allowed_tokens(
    current_text: str,
    candidate_ids: Iterable[int],
    token_texts: dict[int, str],
    functions: list[FunctionDefinition],
) -> set[int]:
    """Filter candidate token ids according to JSON structure and schema state.

    Args:
        current_text: JSON text generated so far.
        candidate_ids: Base set of allowed token ids.
        token_texts: Mapping from token id to decoded text.
        functions: Available function definitions.

    Returns:
        Set of valid token ids for the next generation step.
    """
    candidates = list(candidate_ids)
    if not candidates:
        return set()

    # If top-level JSON object is already closed, stop adding extra tokens
    end_idx = _find_json_object_end(current_text)
    if end_idx is not None and end_idx == len(current_text) - 1:
        return set()

    fn_by_name = {fn.name: fn for fn in functions}
    fn_names = set(fn_by_name.keys())

    # Phase 1: Inside {"name": "<function_name>
    name_prefix = '{"name": "'
    if current_text.startswith(name_prefix):
        after_name = current_text[len(name_prefix):]
        completed_fn = _extract_completed_fn_name(current_text, fn_names)

        if completed_fn is None:
            allowed: set[int] = set()
            for tid in candidates:
                piece = token_texts.get(tid, "")
                if not piece:
                    continue
                if '"' in piece:
                    before_quote = piece.split('"', 1)[0]
                    if (after_name + before_quote) in fn_names:
                        allowed.add(tid)
                else:
                    partial = after_name + piece
                    if any(name.startswith(partial) for name in fn_names):
                        allowed.add(tid)
            return allowed

        # Phase 2: Function name is closed -> transition to ,"args":{
        after_quote_idx = len(name_prefix) + len(completed_fn) + 1
        tail = current_text[after_quote_idx:]
        target_seq = ',"args":{'

        if not tail.startswith(target_seq):
            allowed = set()
            for tid in candidates:
                piece = token_texts.get(tid, "")
                if not piece:
                    continue
                combined = tail + piece
                if target_seq.startswith(combined) or combined.startswith(
                    target_seq
                ):
                    allowed.add(tid)
            return allowed

        # Phase 3: Inside {"name": "<fn>","args":{...}}
        args_body = tail[len(target_seq):]
        fn_def = fn_by_name[completed_fn]
        param_names = list(fn_def.parameters.keys())

        # If function takes no parameters, only allow closing '}}'
        if not param_names:
            allowed = set()
            for tid in candidates:
                piece = token_texts.get(tid, "")
                if piece and piece.strip() in {"}", "}}"}:
                    allowed.add(tid)
            return allowed

        # Locate last ':' outside strings to check if we are generating a value
        last_colon = -1
        in_str = False
        escape = False
        for idx, ch in enumerate(args_body):
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == ":":
                    last_colon = idx

        # Check if there is an unclosed key quote before ':'
        if last_colon == -1:
            stripped_body = args_body.lstrip()
            if not stripped_body or stripped_body.endswith(","):
                allowed = set()
                for tid in candidates:
                    piece = token_texts.get(tid, "")
                    if not piece:
                        continue
                    s = piece.lstrip()
                    if s.startswith('"'):
                        allowed.add(tid)
                    elif (
                        not stripped_body
                        and s in {"}", "}}"}
                    ):
                        allowed.add(tid)
                return allowed

            if stripped_body.startswith('"'):
                # Typing a parameter key name
                key_part = stripped_body[1:]
                allowed = set()
                for tid in candidates:
                    piece = token_texts.get(tid, "")
                    if not piece:
                        continue
                    if '"' in piece:
                        before_q = piece.split('"', 1)[0]
                        if (key_part + before_q) in param_names:
                            allowed.add(tid)
                    else:
                        partial_key = key_part + piece
                        if any(
                            p.startswith(partial_key) for p in param_names
                        ):
                            allowed.add(tid)
                return allowed

            # Expecting ':' after key
            allowed = set()
            for tid in candidates:
                piece = token_texts.get(tid, "")
                if piece and piece.strip().startswith(":"):
                    allowed.add(tid)
            return allowed

        # After ':' -> inspect preceding key name and constrain value by type
        before_colon = args_body[:last_colon]
        last_quote_open = before_colon.rfind('"')
        key_name: str | None = None
        if last_quote_open != -1:
            before_open = before_colon[:last_quote_open]
            prev_quote = before_open.rfind('"')
            if prev_quote != -1:
                candidate_key = before_open[prev_quote + 1:last_quote_open]
                if candidate_key in fn_def.parameters:
                    key_name = candidate_key

        value_tail = args_body[last_colon + 1:]
        if key_name is not None:
            expected_type = fn_def.parameters[key_name].type
            val_allowed = _filter_value_tokens(
                expected_type=expected_type,
                raw_value_tail=value_tail,
                candidate_ids=candidates,
                token_texts=token_texts,
            )
            if val_allowed:
                return val_allowed

        # After a value: allow ',', '}', or '}}' to continue or close object
        allowed = set()
        for tid in candidates:
            piece = token_texts.get(tid, "")
            if piece and piece.strip() in {",", "}", "}}"}:
                allowed.add(tid)
        return allowed

    return set(candidates)


def get_suitable_valid_token(
    logits: list[float],
    valid_id: set[int],
    fallback_ids: Iterable[int] | None = None,
) -> int:
    """Pick the allowed token with the highest logit safely.

    Args:
        logits: Scores produced by the model, one per token id.
        valid_id: The token ids allowed at this step.
        fallback_ids: Optional fallback token ids if ``valid_id`` is empty.

    Returns:
        The id of the best allowed token.

    Raises:
        RuntimeError: If logits are empty or no valid token can be chosen.
    """
    if not logits:
        raise RuntimeError("Received empty logits from model.")

    safe_ids = [
        tid for tid in valid_id
        if isinstance(tid, int) and 0 <= tid < len(logits)
    ]
    if safe_ids:
        return max(safe_ids, key=lambda tid: logits[tid])

    if fallback_ids is not None:
        safe_fallback = [
            tid for tid in fallback_ids
            if isinstance(tid, int) and 0 <= tid < len(logits)
        ]
        if safe_fallback:
            return max(safe_fallback, key=lambda tid: logits[tid])

    raise RuntimeError("No valid token id available for constrained decoding.")
