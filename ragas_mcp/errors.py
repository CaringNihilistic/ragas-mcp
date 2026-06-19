class RagasMcpError(Exception):
    """Base error for all ragas-mcp failures, caught at the tool boundary."""


class ConfigError(RagasMcpError):
    pass


class MetricRequirementError(RagasMcpError):
    pass


class PipelineAdapterError(RagasMcpError):
    pass


class JudgeBackendError(RagasMcpError):
    pass
