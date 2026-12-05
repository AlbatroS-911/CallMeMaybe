"""Loading and validation of the input JSON files."""
import json
from typing import Any

from pydantic import ValidationError

from src.models.functions_definition import FunctionDefinition

from .models.prompts import Prompt


def load_json_list(path: str) -> list[Any]:
    """Read a JSON file and return its content as a list.

    Used for both the prompts file and the functions definition file.

    Args:
        path: Path to the JSON file.

    Returns:
        The decoded JSON array.

    Raises:
        RuntimeError: If the file is missing, unreadable, not valid
            JSON, or if its top-level value is not an array.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError as e:
        raise RuntimeError(f"File not found: {path}") from e
    except json.JSONDecodeError as e:
        raise RuntimeError(
            f"Invalid JSON in {path} (line {e.lineno}): {e.msg}"
        ) from e
    except (OSError, UnicodeDecodeError) as e:
        raise RuntimeError(f"Cannot read {path}: {e}") from e
    if not isinstance(data, list):
        raise RuntimeError(f"{path}: expected a JSON array")
    return data


def load_prompts(path: str) -> list[Prompt]:
    """Load and validate the natural language prompts.

    Args:
        path: Path to the JSON file containing the prompts. Each item
            must be an object with a ``prompt`` string.

    Returns:
        A list of validated ``Prompt`` objects.

    Raises:
        RuntimeError: If the file cannot be loaded or if an item does
            not match the ``Prompt`` model.
    """
    try:
        return [Prompt(**item) for item in load_json_list(path)]
    except (ValidationError, TypeError) as e:
        raise RuntimeError(f"Invalid prompt entry in {path}: {e}") from e


def load_function_definition(path: str) -> list[FunctionDefinition]:
    """Load and validate the available function definitions.

    Args:
        path: Path to the JSON file describing the functions (name,
            description, parameters and return type).

    Returns:
        A list of validated ``FunctionDefinition`` objects.

    Raises:
        RuntimeError: If the file cannot be loaded, if an item does not
            match the ``FunctionDefinition`` model (for example an
            unsupported parameter type) or if two functions have the
            same name.
    """
    try:
        raw_items = load_json_list(path)
        functions: list[FunctionDefinition] = []
        for idx, item in enumerate(raw_items):
            if not isinstance(item, dict):
                raise RuntimeError(
                    f"Invalid function definition at index {idx} in {path}: "
                    "expected a JSON object"
                )
            functions.append(FunctionDefinition(**item))
    except (ValidationError, TypeError) as e:
        raise RuntimeError(
            f"Invalid function definition in {path}: {e}"
        ) from e

    names = [fn.name for fn in functions]
    for name in set(names):
        if names.count(name) > 1:
            raise RuntimeError(
                f"Duplicate function name in {path}: {name}"
            )
    return functions
