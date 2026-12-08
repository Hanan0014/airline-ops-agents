"""The one error type every AirlineBackend raises, whatever system sits behind it."""


class ToolError(Exception):
    """A tool call failed: bad arguments, unknown record, or a business rule said no.

    The message is safe to show the model (it becomes the tool result it reasons about).
    """

    def __init__(self, tool: str, message: str) -> None:
        super().__init__(message)
        self.tool = tool
        self.message = message
