from __future__ import annotations

from typing import Any, Dict

from app.schemas.llm import ExternalApiMockToolCall
from app.tools.base import BaseTool, ToolContext


class ExternalApiMockTool(BaseTool):
    name = "external_api_mock"
    description = "Call a mocked external API for shipping, weather, or account-profile lookups."
    args_model = ExternalApiMockToolCall

    async def execute(self, arguments: ExternalApiMockToolCall, context: ToolContext) -> Dict[str, Any]:
        endpoint = arguments.endpoint
        if endpoint == "shipping_status":
            return {
                "endpoint": endpoint,
                "identifier": arguments.identifier,
                "status": "in_transit",
                "eta": "2026-03-25",
                "history": (
                    [
                        {"status": "label_created", "timestamp": "2026-03-21T08:00:00Z"},
                        {"status": "picked_up", "timestamp": "2026-03-22T13:00:00Z"},
                    ]
                    if arguments.include_history
                    else []
                ),
            }
        if endpoint == "weather_lookup":
            return {
                "endpoint": endpoint,
                "identifier": arguments.identifier,
                "condition": "sunny",
                "temperature_c": 28,
            }
        return {
            "endpoint": endpoint,
            "identifier": arguments.identifier,
            "plan": "enterprise",
            "region": "us-east-1",
            "status": "active",
        }

