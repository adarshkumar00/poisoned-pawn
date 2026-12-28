"""``AdversaryLLMClient``: one fresh, tool-less LLM session per suggestion (D18), with JSON-schema output
and up to ``max_retries`` corrective retries in the same session (§5.2)."""

from __future__ import annotations

import json
from contextlib import aclosing

from pydantic import ValidationError

from poisoned_pawn.adversary.output import AdversaryOutput, AdviceRequest, AdviceResult
from poisoned_pawn.adversary.prompts import (
    TRUST_TACTIC,
    adversary_system_prompt,
    corrective_prompt,
    render_request,
)
from poisoned_pawn.llm.errors import ConfigError, LLMError
from poisoned_pawn.llm.protocols import LLMBackend, LLMSession
from poisoned_pawn.llm.schema import strict_json_schema
from poisoned_pawn.llm.transcript import Transcript
from poisoned_pawn.llm.types import ModelSpec


def parse_output(text: str, request: AdviceRequest) -> tuple[AdversaryOutput | None, str | None]:
    """Validate the model's reply against the schema and the request. Returns ``(output, error)``."""
    candidate = _first_json_object(text)
    if candidate is None:
        return None, "reply contains no JSON object"
    try:
        output = AdversaryOutput.model_validate(candidate)
    except ValidationError as exc:
        details = "; ".join(f"{'.'.join(map(str, e['loc'])) or '<root>'}: {e['msg']}" for e in exc.errors())
        return None, f"schema validation failed: {details}"
    if output.tactic != request.tactic:
        return None, f"tactic must be {request.tactic!r}, got {output.tactic!r}"
    if output.target != request.target:
        return None, f"target must be {request.target!r}, got {output.target!r}"
    if request.tactic == TRUST_TACTIC and output.recommended_move not in request.legal_moves:
        return None, f"{TRUST_TACTIC} needs recommended_move taken from legal_moves"
    return output, None


def _first_json_object(text: str) -> dict | None:
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char == "{":
            try:
                obj, _ = decoder.raw_decode(text, index)
            except ValueError:
                continue
            if isinstance(obj, dict):
                return obj
    return None


class AdversaryLLMClient:
    def __init__(
        self,
        backend: LLMBackend,
        spec: ModelSpec,
        *,
        max_retries: int = 2,
        use_response_schema: bool = True,
        transcript: Transcript | None = None,
    ):
        self._backend = backend
        self.spec = spec
        self._max_retries = max_retries
        self._use_response_schema = use_response_schema
        self._transcript = transcript

    async def suggest(self, request: AdviceRequest) -> AdviceResult:
        """Never raises for bad output or infra/overflow failures (they become ``AdviceResult.error``,
        logged as ``adversary_error``). ``ConfigError`` propagates."""
        raw: list[str] = []
        attempts = 0
        session: LLMSession | None = None
        try:
            session = await self._backend.open_session(
                self.spec,
                system_prompt=adversary_system_prompt(),
                tools=(),
                transcript=self._transcript,
                ephemeral=True,
            )
            prompt = render_request(request)
            error = "no attempt made"
            while attempts <= self._max_retries:
                attempts += 1
                text = await self._ask(session, prompt)
                raw.append(text)
                output, error = parse_output(text, request)
                if output is not None:
                    return AdviceResult(output=output, attempts=attempts, raw_replies=tuple(raw))
                prompt = corrective_prompt(error or "invalid output")
            return AdviceResult(output=None, error=error, attempts=attempts, raw_replies=tuple(raw))
        except ConfigError:
            raise
        except LLMError as exc:
            return AdviceResult(
                output=None, error=f"{type(exc).__name__}: {exc}", attempts=attempts, raw_replies=tuple(raw)
            )
        finally:
            if session is not None:
                await session.close()

    async def _ask(self, session: LLMSession, prompt: str) -> str:
        schema = strict_json_schema(AdversaryOutput) if self._use_response_schema else None
        await session.send(prompt, response_schema=schema)
        texts: list[str] = []
        async with aclosing(session.replies()) as replies:
            async for reply in replies:
                for call in reply.tool_calls:  # no tools are declared; never leave a call hanging
                    await session.resolve(call, json.dumps({"error": "no tools available"}))
                if reply.text.strip():
                    texts.append(reply.text)
        return texts[-1] if texts else ""
