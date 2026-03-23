from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from app.schemas.llm import CalculatorToolCall
from app.tools.base import ToolContext
from app.tools.calculator import CalculatorTool


@pytest.mark.asyncio
async def test_calculator_tool_executes_expression():
    tool = CalculatorTool()
    result = await tool.execute(
        CalculatorToolCall(tool_name="calculator", expression="(12 + 8) / 5", precision=3),
        ToolContext(repository=MagicMock()),
    )
    assert result["result"] == 4.0
    assert result["expression"] == "(12 + 8) / 5"

