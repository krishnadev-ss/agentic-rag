from __future__ import annotations

from time import perf_counter
from typing import Any, Dict, Iterable, List

from app.core.errors import ToolExecutionError
from app.schemas.api import ToolCallRecord
from app.tools.base import BaseTool, ToolContext
from app.tools.calculator import CalculatorTool
from app.tools.database_query import DatabaseQueryTool
from app.tools.external_api import ExternalApiMockTool


class ToolRegistry:
    def __init__(self) -> None:
        self.tools: Dict[str, BaseTool] = {
            tool.name: tool
            for tool in [CalculatorTool(), DatabaseQueryTool(), ExternalApiMockTool()]
        }

    def describe_tools(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "json_schema": tool.json_schema(),
            }
            for tool in self.tools.values()
        ]

    async def execute(self, tool_name: str, arguments: Any, context: ToolContext) -> ToolCallRecord:
        tool = self.tools.get(tool_name)
        if tool is None:
            raise ToolExecutionError("Unknown tool: {tool_name}".format(tool_name=tool_name))
        try:
            parsed_args = tool.parse_arguments(arguments)
            started = perf_counter()
            output = await tool.execute(parsed_args, context)
        except Exception as exc:
            raise ToolExecutionError(
                "Tool execution failed for {tool_name}: {error}".format(
                    tool_name=tool_name,
                    error=str(exc),
                )
            ) from exc
        latency_ms = round((perf_counter() - started) * 1000, 2)
        return ToolCallRecord(
            name=tool_name,
            arguments=parsed_args.model_dump(),
            output=output,
            latency_ms=latency_ms,
        )
