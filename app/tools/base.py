from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol, Type

from pydantic import BaseModel

from app.db.repositories import Repository


@dataclass
class ToolContext:
    repository: Repository


class Tool(Protocol):
    name: str
    description: str
    args_model: Type[BaseModel]

    async def execute(self, arguments: BaseModel, context: ToolContext) -> Dict[str, Any]:
        ...

    def json_schema(self) -> Dict[str, Any]:
        ...


class BaseTool:
    name: str = ""
    description: str = ""
    args_model: Type[BaseModel]

    def json_schema(self) -> Dict[str, Any]:
        return self.args_model.model_json_schema()

    def parse_arguments(self, arguments: Any) -> BaseModel:
        if isinstance(arguments, self.args_model):
            return arguments
        return self.args_model.model_validate(arguments)

