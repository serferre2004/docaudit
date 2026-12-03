"""The extractor and its repair loop."""

from pydantic import ValidationError

from docaudit.extraction.parsing import parse_json_object
from docaudit.extraction.prompts import (
    build_extraction_prompt,
    build_repair_message,
    format_validation_error,
)
from docaudit.extraction.schemas import ExtractionError, ExtractionResult, Invoice
from docaudit.llm.base import LLMProvider
from docaudit.llm.types import Message, Usage


class InvoiceExtractor:
    """Turns invoice text into a validated ``Invoice``, repairing the model's mistakes.

    ``extract(document)`` asks the model at ``temperature=0.0`` with the ``Invoice`` schema as
    ``response_schema``, then parses and validates the reply. An invalid reply goes back to the
    model, with what was wrong, as a repair turn, up to ``max_attempts`` calls in all. The result
    carries the attempt count and the ``Usage`` of every attempt: repairs cost tokens too.

    * When attempts run out it raises ``ExtractionError`` with the count and the last error.
    * ``LLMError`` is not caught: a provider failure is not the model's mistake, and retrying it
      here would hide outages (the Anthropic SDK already retries transient errors).
    * ``max_attempts`` below 1 raises ``ValueError``: no attempt could ever succeed.
    * The extractor doesn't own the provider: whoever created it closes it.
    """

    def __init__(
        self, provider: LLMProvider, *, max_attempts: int = 3, max_tokens: int = 2048
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.provider = provider
        self.max_attempts = max_attempts
        self.max_tokens = max_tokens

    async def extract(self, document: str) -> ExtractionResult:
        attempts = 0
        total_input_tokens = 0
        total_output_tokens = 0
        last_exception: Exception | None = None
        system, msgs = build_extraction_prompt(document)
        while attempts < self.max_attempts:
            attempts += 1
            response = await self.provider.complete(
                msgs,
                system=system,
                temperature=0.0,
                max_tokens=self.max_tokens,
                response_schema=Invoice.model_json_schema(),
            )
            total_input_tokens += response.usage.input_tokens
            total_output_tokens += response.usage.output_tokens
            try:
                json_obj = parse_json_object(response.text)
                invoice = Invoice.model_validate(json_obj)
                return ExtractionResult(
                    invoice=invoice,
                    attempts=attempts,
                    usage=Usage(input_tokens=total_input_tokens, output_tokens=total_output_tokens),
                )
            except (ExtractionError, ValidationError) as e:
                last_exception = e
                error_msg = format_validation_error(e) if isinstance(e, ValidationError) else str(e)
                repair_message = build_repair_message(error_msg)
                msgs.append(Message(role="assistant", content=response.text))
                msgs.append(repair_message)

        raise ExtractionError(
            f"Invoice extraction failed after {self.max_attempts} attempts: {error_msg}"
        ) from last_exception
