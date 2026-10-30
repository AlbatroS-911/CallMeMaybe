import json

from src.models.functions_definition import FunctionDefinition
from src.models.prompts import Prompt


def load_prompts(path: str):
    try:
        with open(path, "r", encoding="utf-8") as input_file:
            input_data = json.load(input_file)
        return [Prompt(**item) for item in input_data]
    except FileNotFoundError:
        raise RuntimeError(f"File not found: {path}")
    except json.JSONDecodeError:
        raise RuntimeError(f"Invalid JSON in {path}")


def load_function_definition(path: str):
    try:
        with open(path, "r", encoding="utf-8") as output_file:
            output_data = json.load(output_file)
        return [FunctionDefinition(**item) for item in output_data]
    except FileNotFoundError:
        raise RuntimeError(f"File not found: {path}")
    except json.JSONDecodeError:
        raise RuntimeError(f"Invalid JSON in {path}")


def extract_final_output(text: str):
    start = text.find("{")
    if start == -1:
        return None
    brace_counter: int = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            brace_counter += 1
        if text[i] == "}":
            brace_counter -= 1
        if brace_counter == 0:
            return text[start: i + 1]
    return None
