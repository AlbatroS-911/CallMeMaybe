"""Entry point of the program, run with ``python -m src``."""
import json
import sys
import time
from pathlib import Path

from llm_sdk import Small_LLM_Model
from src.constrained_decoding import (
    ConstrainedDecoder,
    build_system_prompt,
    build_token_texts,
    vocabulary_loader,
)
from src.json_loader import load_function_definition, load_prompts
from src.models.function_call import FunctionCall
from src.validation_system import validate_call_against_schema

from .argument_parser import parse_args


def save_results(path: str, results: list[FunctionCall]) -> None:
    """Write the function calls in a JSON file.

    The parent folder is created if it does not exist.

    Args:
        path: Path of the output file.
        results: The function calls to save.

    Raises:
        RuntimeError: If the file cannot be written.
    """
    output_path = Path(path)
    data = [call.model_dump() for call in results]
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except OSError as e:
        raise RuntimeError(
            f"Cannot write output file {output_path}: {e}"
        ) from e


def main() -> None:
    """Run the function calling pipeline from start to finish.

    Reads the command-line options, loads the function definitions and
    the prompts, then loads the language model and its vocabulary. For
    each prompt, the model generates a function call token by token,
    restricted to the allowed tokens (constrained decoding). The valid
    results are finally saved in a JSON file.

    Prompts for which no valid function call could be generated are
    reported on the console and left out of the output file.

    Raises:
        RuntimeError: If an input file is missing or invalid, if no
            function or no prompt is found, if the model cannot be
            loaded, or if the output file cannot be written.
    """
    args = parse_args()

    all_functions = load_function_definition(args.functions_definition)
    all_prompts = load_prompts(args.input)
    if not all_functions:
        raise RuntimeError("No function definition found.")
    if not all_prompts:
        raise RuntimeError("No prompt found in Json test file.")
    functions_by_name = {fn.name: fn for fn in all_functions}

    print(f"Loading model: {args.model}")
    try:
        model = Small_LLM_Model(args.model)
    except Exception as e:
        raise RuntimeError(
            f"Model {args.model} not found or failed to load: {e}"
        ) from e
    print(f"Model {args.model} detected.")

    print("Building token table...")
    vocab = vocabulary_loader(model)
    decoder = ConstrainedDecoder(
        model,
        all_functions,
        build_token_texts(vocab),
        build_system_prompt(all_functions),
        verbose=args.verbose,
    )

    results: list[FunctionCall] = []
    start_time = time.time()

    for p in all_prompts:
        print()
        print(f"Prompt: {p.prompt}")
        try:
            call = decoder.decode(p.prompt)
            validate_call_against_schema(call, functions_by_name)
        except Exception as e:
            print(
                f"[Error] Cannot generate function call: {e}",
                file=sys.stderr,
            )
            continue
        results.append(call)
        print(f"{call.name}({call.parameters})")

    total_time = time.time() - start_time
    save_results(args.output, results)

    print()
    print(f"Completed: {len(results)}/{len(all_prompts)} prompts.")
    print(f"All prompts processed within {round(total_time, 2)} seconds.")
    print(f"Valid JSON saved to: {args.output}.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
        print("Function call generation interrupted", file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        print(e, file=sys.stderr)
        sys.exit(1)
