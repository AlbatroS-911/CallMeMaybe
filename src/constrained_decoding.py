"""Constrained decoding: build a function call token by token.

The model never writes free text. The output is assembled in segments that
follow the function schema. Fixed text (braces, keys, separators) is
appended directly. Only real decisions (which function, which values) are
left to the model, and for each of them only the allowed tokens can be
chosen: the logits of all the others are set to minus infinity.
"""
import heapq
import json
import re
import sys
from typing import Any, Sequence

import numpy as np
import numpy.typing as npt

from llm_sdk import Small_LLM_Model

from .models.function_call import FunctionCall
from .models.functions_definition import FunctionDefinition

MAX_NUMBER_LEN = 20
MAX_STRING_TOKENS = 120

NUMBER_TOKEN = re.compile(r"^[-0-9.]+$")
NUMBER_PREFIX = {
    "number": re.compile(r"^-?([0-9]+(\.[0-9]*)?)?$"),
    "integer": re.compile(r"^-?[0-9]*$"),
}
NUMBER_COMPLETE = {
    "number": re.compile(r"^-?[0-9]+(\.[0-9]+)?$"),
    "integer": re.compile(r"^-?[0-9]+$"),
}
CLOSE_REST_CHARS = set(',} ]\n')
STOP_CHARS = set(',}" ]\n')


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
    if not isinstance(vocab, dict):
        raise RuntimeError("Unexpected vocabulary format.")
    return vocab


def bytes_to_unicode() -> dict[int, str]:
    """Return the GPT-2 table linking each byte to a printable character.

    Byte-level BPE vocabularies store raw bytes as printable characters
    (for example a space is written ``Ġ`` and a line break ``Ċ``).

    Returns:
        A dictionary mapping each byte value (0-255) to its character.
    """
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    chars = printable[:]
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            chars.append(256 + extra)
            extra += 1
    return dict(zip(printable, map(chr, chars)))


def build_token_texts(vocab: dict[str, int]) -> dict[int, str]:
    """Convert every token string of the vocabulary to its real text.

    Tokens that cannot be decoded alone (special tokens, or pieces of a
    multi-byte UTF-8 character) are left out, so they can never be chosen.

    Args:
        vocab: Mapping of token strings to token ids.

    Returns:
        A dictionary mapping each usable token id to the text it adds.
    """
    unicode_to_byte = {c: b for b, c in bytes_to_unicode().items()}
    texts: dict[int, str] = {}
    for token, token_id in vocab.items():
        try:
            raw = bytes(unicode_to_byte[c] for c in token)
            text = raw.decode("utf-8")
        except (KeyError, UnicodeDecodeError):
            continue
        if text:
            texts[token_id] = text
    return texts


def build_system_prompt(functions: list[FunctionDefinition]) -> str:
    """Build the instruction text given to the model.

    Lists every available function with its parameters and description,
    then explains the expected answer. Everything comes from the loaded
    definitions, nothing is written for a specific function.

    Args:
        functions: The available function definitions.

    Returns:
        The system prompt as a single string.
    """
    lines = [
        "You translate a user request into exactly one function call.",
        "Choose the function according to what the request asks for. "
        "Copy the argument values from the request exactly as written, "
        "without the quotes that surround them. Write string values as "
        "plain text: do not escape backslashes.",
        "",
        "Available functions:",
    ]
    for fn in functions:
        params = ", ".join(
            f"{name}: {info.type}"
            for name, info in fn.parameters.items()
        )
        lines.append(f"- {fn.name}({params}): {fn.description}")
    lines.append("")
    lines.append("Answer with one JSON object and nothing else:")
    lines.append('{"name": "<function>", "parameters": {<name>: <value>}}')
    return "\n".join(lines)


def build_request(system_prompt: str, prompt: str) -> str:
    """Build the full text given to the model for one request.

    Uses the chat format of Qwen3 (answer without a thinking phase). If
    another model is used, only this function has to change.

    Args:
        system_prompt: The instructions and the available functions.
        prompt: The natural language request.

    Returns:
        The text to encode, ready for the answer to be appended.
    """
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def _common_prefix(sequences: list[list[int]]) -> list[int]:
    """Return the longest start shared by all the sequences.

    Args:
        sequences: Lists of token ids.

    Returns:
        The shared start, possibly empty.
    """
    first = min(sequences)
    last = max(sequences)
    for index, value in enumerate(first):
        if value != last[index]:
            return first[:index]
    return first


class ConstrainedDecoder:
    """Build a function call token by token, following the schema.

    Attributes:
        model: The language model (public methods only).
        functions: The available functions, indexed by name.
        texts: Mapping of token ids to the text they add.
        verbose: If True, print the score of each candidate function.
    """

    def __init__(
        self,
        model: Small_LLM_Model,
        functions: list[FunctionDefinition],
        texts: dict[int, str],
        system_prompt: str,
        verbose: bool = False,
    ) -> None:
        """Prepare the token tables used to restrict the model.

        Args:
            model: The loaded language model.
            functions: The available function definitions.
            texts: Mapping of token ids to real token texts.
            system_prompt: Instruction text placed before each request.
            verbose: Print the score of each candidate function.

        Raises:
            RuntimeError: If there is no function or if the vocabulary
                has no double quote token.
        """
        if not functions:
            raise RuntimeError("No function definition found.")
        self.model = model
        self.functions = {fn.name: fn for fn in functions}
        self.system = system_prompt
        self.texts = texts
        self.verbose = verbose

        if '"' not in texts.values():
            raise RuntimeError("Token '\"' not found in vocabulary.")

        # Tokens that end a string or a name: a quote, possibly followed
        # by structure ('",', '"}}', ...). They are never written, the
        # real closing text is appended afterwards.
        self.close_ids = frozenset(
            i for i, t in texts.items()
            if t[0] == '"' and set(t[1:]) <= CLOSE_REST_CHARS
        )
        # Tokens that end a number or a boolean: ',', '}', '}}', ...
        self.stop_ids = frozenset(
            i for i, t in texts.items()
            if t[0] in ",}" and set(t) <= STOP_CHARS
        )
        self.number_tokens = {
            i: t for i, t in texts.items() if NUMBER_TOKEN.match(t)
        }
        content_ids = [
            i for i, t in texts.items()
            if '"' not in t and all(c >= " " for c in t)
        ]
        closers = sorted(self.close_ids)
        self.string_choices: npt.NDArray[np.int64] = np.array(
            content_ids + closers, dtype=np.int64
        )
        # A string does not start with a space unless it is only spaces,
        # so a token such as ' *' is refused as first token (a leading
        # space can still be written with a token made of spaces only).
        self.string_first: npt.NDArray[np.int64] = np.array(
            [
                i for i in content_ids
                if not texts[i][0].isspace() or not texts[i].strip()
            ] + closers,
            dtype=np.int64,
        )

    def _log_probs(self, ctx: list[int]) -> npt.NDArray[np.float64]:
        """Return the log-probability of every possible next token.

        Args:
            ctx: Token ids generated so far, prompt included.

        Returns:
            One log-probability per token, from the model logits.
        """
        logits = np.asarray(
            self.model.get_logits_from_input_ids(ctx), dtype=np.float64
        )
        peak = float(logits.max())
        total = peak + float(np.log(np.exp(logits - peak).sum()))
        return logits - total

    def _pick(
        self,
        ctx: list[int],
        allowed: Sequence[int] | npt.NDArray[np.int64],
    ) -> int:
        """Return the allowed token with the highest logit.

        The logit of every other token is set to minus infinity. When a
        single token is allowed, the model is not called at all.

        Args:
            ctx: Token ids generated so far, prompt included.
            allowed: The token ids that may be chosen.

        Returns:
            The id of the selected token.

        Raises:
            RuntimeError: If no token is allowed.
        """
        if len(allowed) == 0:
            raise RuntimeError("No valid token available at this step.")
        if len(allowed) == 1:
            return int(allowed[0])
        logits = np.asarray(
            self.model.get_logits_from_input_ids(ctx), dtype=np.float64
        )
        ids = np.asarray(allowed, dtype=np.int64)
        ids = ids[ids < len(logits)]
        if ids.size == 0:
            raise RuntimeError("No valid token available at this step.")
        masked = np.full(len(logits), -np.inf)
        masked[ids] = logits[ids]
        return int(masked.argmax())

    def _force(self, ctx: list[int], text: str) -> None:
        """Append text to the context without asking the model.

        Args:
            ctx: Token ids generated so far, prompt included.
            text: The fixed text to add.
        """
        if text:
            ctx.extend(self.model.encode(text)[0].tolist())

    def _choose_option(
        self,
        ctx: list[int],
        options: list[str],
        end_ids: frozenset[int],
    ) -> str:
        """Let the model choose one complete option among several.

        Every option is written with its natural tokens (the ones the
        tokenizer produces for it). The model gives each option a score,
        the sum of the log-probabilities of its tokens, and the best
        complete option wins. Comparing whole options, and not the first
        token only, avoids favouring an option just because it starts
        with a very common token. The search explores the most likely
        options first and stops as soon as the best one is certain.

        Args:
            ctx: Token ids generated so far, prompt included. The tokens
                of the chosen option are added to it.
            options: The only texts that may be produced.
            end_ids: Tokens that may follow an option. They only matter
                when an option is the beginning of another one.

        Returns:
            The chosen option.

        Raises:
            RuntimeError: If no option could be scored.
        """
        seqs = {o: self.model.encode(o)[0].tolist() for o in options}
        common = _common_prefix(list(seqs.values()))
        ctx.extend(common)
        rest = {o: s[len(common):] for o, s in seqs.items()}
        if len(rest) == 1:
            only = next(iter(rest))
            ctx.extend(rest[only])
            return only

        complete = {tuple(tokens): o for o, tokens in rest.items()}
        children: dict[tuple[int, ...], set[int]] = {}
        for key in complete:
            for index in range(len(key)):
                children.setdefault(key[:index], set()).add(key[index])
        need_end = any(key in children for key in complete)
        ends = np.array(sorted(end_ids), dtype=np.int64)

        heap: list[tuple[float, int, tuple[int, ...], str | None]] = [
            (0.0, 0, (), None)
        ]
        counter = 1
        finals: list[tuple[float, str]] = []
        while heap:
            neg_score, _, prefix, option = heapq.heappop(heap)
            if option is not None:
                finals.append((-neg_score, option))
                if not self.verbose:
                    break
                continue
            logp = self._log_probs(ctx + list(prefix))
            for token in children.get(prefix, ()):
                child = prefix + (token,)
                score = -neg_score + float(logp[token])
                done = complete.get(child) if not need_end else None
                heapq.heappush(heap, (-score, counter, child, done))
                counter += 1
            if need_end and prefix in complete:
                valid = ends[ends < len(logp)]
                end_score = float(np.logaddexp.reduce(logp[valid]))
                heapq.heappush(
                    heap,
                    (neg_score - end_score, counter, prefix,
                     complete[prefix]),
                )
                counter += 1
        if not finals:
            raise RuntimeError("No option could be scored.")
        best_score, best = max(finals)
        if self.verbose:
            for score, option in sorted(finals, reverse=True):
                print(f"  candidate {option}: {score:.2f}", file=sys.stderr)
        ctx.extend(rest[best])
        return best

    def _number(self, ctx: list[int], kind: str) -> str:
        """Let the model write a number, one digit-like token at a time.

        Args:
            ctx: Token ids generated so far, prompt included.
            kind: ``"number"`` or ``"integer"``.

        Returns:
            The text of the number, which is always complete and valid.

        Raises:
            RuntimeError: If no valid number could be written.
        """
        prefix_ok = NUMBER_PREFIX[kind]
        complete = NUMBER_COMPLETE[kind]
        text = ""
        while len(text) < MAX_NUMBER_LEN:
            allowed = [
                i for i, t in self.number_tokens.items()
                if prefix_ok.match(text + t)
            ]
            if complete.match(text):
                allowed.extend(sorted(self.stop_ids))
            token = self._pick(ctx, allowed)
            if token in self.stop_ids:
                break
            ctx.append(token)
            text += self.texts[token]
        if text.endswith("."):
            text = text[:-1]
        if not complete.match(text):
            raise RuntimeError(f"Could not read a valid {kind} value.")
        return text

    def _string(self, ctx: list[int]) -> str:
        """Let the model write the content of a string.

        Double quotes and control characters are never allowed inside,
        so the string cannot break the JSON. The text is the raw value:
        backslashes are kept as written, ``json.dump`` escapes them when
        the result is saved.

        Args:
            ctx: Token ids generated so far, prompt included.

        Returns:
            The content of the string, without the surrounding quotes.
        """
        text = ""
        for index in range(MAX_STRING_TOKENS):
            choices = self.string_first if index == 0 else self.string_choices
            token = self._pick(ctx, choices)
            if token in self.close_ids:
                break
            ctx.append(token)
            text += self.texts[token]
        return text

    def _value(self, ctx: list[int], kind: str) -> Any:
        """Let the model write one value of the given type.

        Args:
            ctx: Token ids generated so far, prompt included.
            kind: The declared type of the parameter.

        Returns:
            The value as a Python object (float, int, str or bool).

        Raises:
            RuntimeError: If the type is not supported.
        """
        if kind in ("number", "integer"):
            text = self._number(ctx, kind)
            return float(text) if kind == "number" else int(text)
        if kind == "string":
            return self._string(ctx)
        if kind == "boolean":
            choice = self._choose_option(
                ctx, ["true", "false"], self.stop_ids)
            return choice == "true"
        raise RuntimeError(f"Unsupported parameter type: {kind}")

    def decode(self, prompt: str) -> FunctionCall:
        """Translate a natural language request into a function call.

        The structure comes from the schema: fixed text is appended
        directly, the function name is chosen by the model among the
        existing names, and every parameter is written in order with the
        declared type.

        Args:
            prompt: The natural language request.

        Returns:
            The chosen function name with its parameters.

        Raises:
            RuntimeError: If no valid call could be generated.
        """
        request = build_request(self.system, prompt)
        ctx: list[int] = self.model.encode(request)[0].tolist()

        self._force(ctx, '{"name": "')
        name = self._choose_option(
            ctx, list(self.functions), self.close_ids)

        tail = '", "parameters": {'
        params: dict[str, Any] = {}
        spec = self.functions[name].parameters
        for index, (pname, info) in enumerate(spec.items()):
            sep = ", " if index else ""
            tail += f"{sep}{json.dumps(pname)}: "
            if info.type == "string":
                tail += '"'
            self._force(ctx, tail)
            params[pname] = self._value(ctx, info.type)
            tail = '"' if info.type == "string" else ""
        return FunctionCall(prompt=prompt, name=name, parameters=params)
