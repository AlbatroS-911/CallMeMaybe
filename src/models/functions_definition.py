from typing import Literal

from pydantic import BaseModel


class Parameter(BaseModel):
    """Description of one argument of a function.

    Attributes:
        type: The expected type of the argument. Any other value is
            rejected when the definition file is loaded.
    """
    type: Literal["number", "integer", "string", "boolean"]


class ReturnType(BaseModel):
    """Description of what a function returns.

    Attributes:
        type: The type of the returned value, as written in the
            definition file.
    """
    type: str


class FunctionDefinition(BaseModel):
    """Definition of a function the model can choose to call.

    Attributes:
        name: Name of the function, for example ``fn_add_numbers``.
        description: Short explanation of what the function does.
        parameters: Mapping of each argument name to its description.
        returns: Description of the returned value.
    """
    name: str
    description: str
    parameters: dict[str, Parameter]
    returns: ReturnType
