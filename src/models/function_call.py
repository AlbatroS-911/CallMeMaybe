from typing import Any

from pydantic import BaseModel


class FunctionCall(BaseModel):
    """One entry of the output file: a prompt and its function call.

    Attributes:
        prompt: The original natural language request.
        name: Name of the function chosen by the model.
        parameters: Mapping of argument names to their extracted values.
    """
    prompt: str
    name: str
    parameters: dict[str, Any]
