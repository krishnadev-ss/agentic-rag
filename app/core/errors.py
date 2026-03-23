from __future__ import annotations


class AgenticRAGError(Exception):
    """Base class for application errors."""


class ConfigurationError(AgenticRAGError):
    """Raised when the runtime configuration is invalid."""


class RetrievalError(AgenticRAGError):
    """Raised when retrieval cannot complete."""


class ToolExecutionError(AgenticRAGError):
    """Raised when a tool call fails validation or execution."""


class VerificationError(AgenticRAGError):
    """Raised when answer verification fails."""

