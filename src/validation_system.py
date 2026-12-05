"""Final check of a generated function call against the schema."""
from typing import Any

from .models.function_call import FunctionCall
from .models.functions_definition import FunctionDefinition


def _matches_expected_type(value: Any, expected_type: str) -> bool:
    """Check whether a value matches a declared parameter type.

    Args:
        value: The generated value.
        expected_type: The type declared in the function definition.

    Returns:
        True if the value has the expected type. Booleans are never
        accepted as numbers, even though ``bool`` is a kind of ``int``.
    """
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
        )
    return False


def validate_call_against_schema(
    call: FunctionCall,
    functions_by_name: dict[str, FunctionDefinition],
) -> None:
    """Check that a function call matches its definition exactly.

    The function must exist, the parameters must be exactly the declared
    ones (none missing, none added) and every value must have its
    declared type.

    Args:
        call: The generated function call.
        functions_by_name: The function definitions, indexed by name.

    Raises:
        RuntimeError: If the call does not match the schema.
    """
    fn_def = functions_by_name.get(call.name)
    if fn_def is None:
        raise RuntimeError(f"Unknown function: {call.name}")

    expected = set(fn_def.parameters)
    given = set(call.parameters)
    if expected != given:
        raise RuntimeError(
            f"Wrong parameters for {call.name}: "
            f"missing {sorted(expected - given)}, "
            f"unexpected {sorted(given - expected)}"
        )

    for pname, info in fn_def.parameters.items():
        if not _matches_expected_type(call.parameters[pname], info.type):
            raise RuntimeError(
                f"Parameter '{pname}' of {call.name} is not a {info.type}"
            )
