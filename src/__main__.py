
import json
import sys
import time
from pathlib import Path

from llm_sdk import Small_LLM_Model
from src.constrained_decoding import (
    build_system_prompt,
    get_suitable_valid_token,
    json_ids_validation,
    vocabulary_loader,
)
from src.json_loader import (
    extract_final_output,
    load_function_definition,
    load_prompts,
)

from .argument_parser import parse_args


def main() -> None:
    result = []
    args = parse_args()

    # Loading functions and prompts
    all_functions = load_function_definition(args.functions_definition)
    all_prompts = load_prompts(args.input)
    if not all_functions:
        raise RuntimeError("No function definition found.")
    if not all_prompts:
        raise RuntimeError("No prompt found in Json test file.")
    system = build_system_prompt(all_functions)
    print(f"Loading model: {args.model}")
    # print(system)
    try:
        model = Small_LLM_Model(args.model)
    except OSError:
        raise RuntimeError(
            f"Model {args.model} not found or failed to download"
        )
    else:
        print(f"Model {args.model} detected.")

    print("Building valid token IDs...")
    vocab = vocabulary_loader(model)
    print(len(vocab))
    valid_ids = json_ids_validation(vocab)
    output_json = {}
    start_time = time.time()
    for p in all_prompts:
        prompt = p.prompt
        print()
        print(f"Prompt: {prompt}")
        full_prompt = f"{system}\n\nUser prompt: {prompt}\nAssistant::"
        input_ids = model.encode(full_prompt)
        generated_ids = input_ids[0].tolist()

        all_generated = []
        parsed = {}
        all_generated.extend(model.encode('{"name": "')[0].tolist())
        for _ in range(150):
            logits = model.get_logits_from_input_ids(
                generated_ids + all_generated)
            next_id = get_suitable_valid_token(logits, valid_ids)
            all_generated.append(next_id)
            text = model.decode(all_generated)
            print(text)
            output_json = extract_final_output(text)

            if output_json:
                try:
                    parsed = json.loads(output_json)
                    break
                except Exception:
                    pass
        print(output_json)

        # Check if the output is present
        if not output_json:
            parsed = {"name": "none", "args": {}}
        result.append({
            "prompt": prompt,
            "name": parsed.get("name", "none"),
            "parameters": parsed.get("args", {}),
        })

        if parsed.get("name", "none") != "none":
            print(f'{parsed["name"]}({parsed['args']})')
        else:
            print("[Error] Cannot generate function call.")

    total_time = time.time() - start_time
    parsed_result = [res for res in result if res["name"] != "none"]

    # Intruction to save the valid output
    # os.makedirs(os.path.dirname(args.output), exist_ok=True)
    output_path = Path(args.output)
    try:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(parsed_result, f, ensure_ascii=False, indent=2)
    except OSError as e:
        raise RuntimeError(f"Cannot write output file {output_path}: {e}")
    print()
    print("Completed.")
    print(f"Total time of calculation {round(total_time, 2)} seconds.")
    print(f"Valid JSON saved to: {args.output}.")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, Exception) as e:
        print(e, file=sys.stderr)
        sys.exit(1)
