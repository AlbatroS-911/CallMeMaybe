from pydantic import BaseModel


class Prompt(BaseModel):
    """A natural language request to translate into a function call.

    Attributes:
        prompt: The text of the request, for example
            ``"What is the sum of 2 and 3?"``.
    """
    prompt: str
