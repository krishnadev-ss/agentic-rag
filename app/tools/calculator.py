from __future__ import annotations

import ast
import operator
from typing import Any, Dict

from app.schemas.llm import CalculatorToolCall
from app.tools.base import BaseTool, ToolContext


ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
}


class CalculatorTool(BaseTool):
    name = "calculator"
    description = "Evaluate a mathematical expression."
    args_model = CalculatorToolCall

    async def execute(self, arguments: CalculatorToolCall, context: ToolContext) -> Dict[str, Any]:
        result = self._evaluate_expression(arguments.expression)
        return {
            "expression": arguments.expression,
            "result": round(result, arguments.precision),
            "precision": arguments.precision,
        }

    def _evaluate_expression(self, expression: str) -> float:
        parsed = ast.parse(expression, mode="eval")
        return float(self._eval_node(parsed.body))

    def _eval_node(self, node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_OPERATORS:
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            return ALLOWED_OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in ALLOWED_OPERATORS:
            operand = self._eval_node(node.operand)
            return ALLOWED_OPERATORS[type(node.op)](operand)
        raise ValueError("Unsupported expression.")

