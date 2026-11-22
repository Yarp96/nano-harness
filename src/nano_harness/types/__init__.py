"""Type definitions: messages, errors, tools, events."""

from nano_harness.types.errors import (
    AuthError,
    HarnessError,
    InvalidRequestError,
    InvalidResponseError,
    ProviderError,
    RateLimitError,
    TokenBudgetExceeded,
)
from nano_harness.types.messages import (
    ImagePart,
    Message,
    Part,
    ReasoningPart,
    Request,
    Response,
    RunResult,
    TextPart,
    ToolCall,
    ToolResult,
    Usage,
)
from nano_harness.types.tools import (
    Tool,
    dataclass_to_json_schema,
)

__all__ = [
    "AuthError",
    "HarnessError",
    "ImagePart",
    "InvalidRequestError",
    "InvalidResponseError",
    "Message",
    "Part",
    "ProviderError",
    "RateLimitError",
    "ReasoningPart",
    "Request",
    "Response",
    "RunResult",
    "TextPart",
    "TokenBudgetExceeded",
    "Tool",
    "ToolCall",
    "ToolResult",
    "Usage",
    "dataclass_to_json_schema",
]

# Events are imported from nano_harness.types.events directly
# to avoid naming conflict with TokenBudgetExceeded error class.
