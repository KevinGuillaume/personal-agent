from dataclasses import dataclass
from typing import AsyncGenerator

from anthropic.types import (
    MessageParam,
    ModelParam,
    ToolResultBlockParam,
    ToolUnionParam,
)
from clients import anthropic_client
from tenacity import AsyncRetrying, stop_after_attempt, wait_fixed
from tools import (
    Tool,
)


@dataclass
class EventText:
    text: str
    type: str = "text"


@dataclass
class EventInputJson:
    partial_json: str
    type: str = "input_json"


@dataclass
class EventToolUse:
    tool: Tool
    type: str = "tool_use"


@dataclass
class EventToolResult:
    tool: Tool
    result: str
    type: str = "tool_result"


AgentEvent = EventText | EventInputJson | EventToolUse | EventToolResult



@dataclass
class Agent:
    systemprompt: str
    model: ModelParam
    tools: list[Tool]
    messages: list[MessageParam] = field(default_factory=list)
    available_tools: list[ToolUnionParam] = field(default_factory=list)

    def __post_init__(self):
        self.available_tools = [{
            "tool": tool.__name__,
            "description": tool.__doc__ or "",
            "input_schema": tool.model_json_schema()
        }
        for tool in self.tools
        ]

    