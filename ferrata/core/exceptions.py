"""
Ferrata — Core Exceptions

Exception classes used across the pipeline.
These are distinct from the error enums — enums classify outcomes,
exceptions are raised for programming errors and infrastructure failures.
"""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ferrata.core.enums import ConfigurationError


class FerrataError(Exception):
    """Base class for all Ferrata exceptions."""
    pass


class PipelineStateError(FerrataError):
    """
    Raised when a plugin attempts to write to a once-set or immutable
    CallContext field that is already populated.
    Only raised in debug mode — production mode logs and continues.
    """
    pass


class FerrataConfigurationError(FerrataError):
    """
    Raised at gateway startup when configuration is invalid.
    Gateway does not open for requests if this is raised.
    """

    def __init__(self, code: ConfigurationError, message: str) -> None:
        self.code = code
        super().__init__(f"[{code.value}] {message}")


class AmbiguousTypeValidatorError(FerrataConfigurationError):
    """
    Raised at gateway startup when two or more registered validators
    return can_handle=True for the same field in the same tool schema.

    Resolution: declare x-ferrata-validator explicitly in the tool schema.
    """

    def __init__(
        self,
        field_name: str,
        tool_name: str,
        matching_validators: list[str],
    ) -> None:
        from ferrata.core.enums import ConfigurationError as CE
        self.field_name = field_name
        self.tool_name = tool_name
        self.matching_validators = matching_validators

        validator_list = "\n".join(
            f"    - {name} (can_handle returned True)"
            for name in matching_validators
        )
        message = (
            f"Field '{field_name}' in tool '{tool_name}' matched multiple validators:\n"
            f"{validator_list}\n\n"
            f"  Resolve by declaring x-ferrata-validator explicitly in the tool schema:\n"
            f'    "x-ferrata-validator": "{matching_validators[0]}"'
        )
        super().__init__(CE.AMBIGUOUS_TYPE_VALIDATOR, message)


class EmbeddingModelMismatchError(FerrataConfigurationError):
    """
    Raised at gateway startup when the configured EmbeddingBackend.model_id
    does not match the model_id stored in tool embeddings.
    """

    def __init__(self, stored_model: str, configured_model: str) -> None:
        from ferrata.core.enums import ConfigurationError as CE
        self.stored_model = stored_model
        self.configured_model = configured_model

        message = (
            f"Embedding model mismatch.\n"
            f"  Tools embedded with:    {stored_model}\n"
            f"  Gateway configured with: {configured_model}\n"
            f"  Run: ferrata embed --force to re-embed all tools before restarting."
        )
        super().__init__(CE.EMBEDDING_MODEL_MISMATCH, message)


class ValidatorNotFoundError(FerrataConfigurationError):
    """
    Raised at gateway startup when a tool schema declares x-ferrata-validator
    with a name that is not registered.
    """

    def __init__(self, validator_name: str, field_name: str, tool_name: str) -> None:
        from ferrata.core.enums import ConfigurationError as CE
        self.validator_name = validator_name
        self.field_name = field_name
        self.tool_name = tool_name

        message = (
            f"Validator '{validator_name}' not found.\n"
            f"  Referenced by field '{field_name}' in tool '{tool_name}'.\n"
            f"  Register a TypeValidator with this name at gateway initialisation:\n"
            f'    custom_validators=[("{validator_name}", MyValidator())]'
        )
        super().__init__(CE.VALIDATOR_NOT_FOUND, message)


class PipelineOrderViolationError(FerrataConfigurationError):
    """
    Raised at gateway startup when plugins are registered in invalid order.
    """

    def __init__(self, message: str) -> None:
        from ferrata.core.enums import ConfigurationError as CE
        super().__init__(CE.PIPELINE_ORDER_VIOLATION, message)


class WALWriteFailedError(FerrataError):
    """
    Raised by AuditLogger when AuditWAL.write() fails.
    Causes the tool call to be blocked — we cannot execute
    a tool we cannot audit.
    """
    pass


class RedactionFailedError(FerrataError):
    """
    Raised by AuditLogger when RedactionPolicy.redact() throws an exception.
    Causes the tool call to be blocked — we never emit unredacted records.
    """
    pass
