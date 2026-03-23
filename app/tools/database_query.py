from __future__ import annotations

from typing import Any, Dict

from app.schemas.llm import DatabaseQueryToolCall
from app.tools.base import BaseTool, ToolContext


class DatabaseQueryTool(BaseTool):
    name = "database_query"
    description = "Run a structured read-only query against approved PostgreSQL tables."
    args_model = DatabaseQueryToolCall

    async def execute(self, arguments: DatabaseQueryToolCall, context: ToolContext) -> Dict[str, Any]:
        rows = await context.repository.query_table(
            table=arguments.table,
            columns=arguments.columns,
            filters=arguments.filters,
            sort=arguments.sort,
            limit=arguments.limit,
        )
        return {
            "table": arguments.table,
            "row_count": len(rows),
            "rows": rows,
        }

