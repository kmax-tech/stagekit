# stagekit/utils/parse_diagnostics.py

from dataclasses import dataclass, field
from typing import Any, List, Optional

from stagekit.config.classes import MetaConfig


@dataclass
class ParseDiagnostics:
    parser_id: str
    backend: str
    item_id: Optional[str]
    attempt: int
    prompt_version: str

    raw_response: str
    parsed_output: Optional[Any]
    error: Optional[str] = None

    #: The reasoning trace, kept apart from raw_response. Empty for models
    #: that do not think, and for every cache hit (see LLMBaseModel).
    thinking: str = ""

    #: Why the model stopped, as the backend reported it ("length": cut off
    #: at the token limit); "unknown" when the backend reports none.
    finish_reason: str = "unknown"

    #: The text the parser read: the repaired answer, or raw_response when
    #: the repair was off (stagekit.parsers.repair). None when the repair
    #: itself raised.
    parsed_text: Optional[str] = None
    #: Whether parsed_text carries another value than raw_response.
    repaired: bool = False
    #: Which changes the repair made (stagekit.parsers.repair.REPAIR_KINDS).
    repair_kinds: List[str] = field(default_factory=list)
    #: Whether the repair ran (meta.repair_answers); None when it raised.
    repair_enabled: Optional[bool] = True


def select_parse_diagnostics(
    diagnostics: List[ParseDiagnostics], meta: MetaConfig,
) -> List[ParseDiagnostics]:
    """The diagnostics a stage writes, in their order.

    Every repaired answer is kept, whatever the switches say: its raw
    answer is the one record of what the model wrote. The others follow
    the switches — none when ``meta.store_parse_diagnostics`` is off, only
    failed parses under ``store_only_failed_parses``, at most
    ``max_parse_diagnostics_per_stage`` of them.
    """
    others: List[ParseDiagnostics] = []
    if meta.store_parse_diagnostics:
        others = [
            d for d in diagnostics
            if not d.repaired
            and (not meta.store_only_failed_parses or d.parsed_output is None)
        ]
        cap = meta.max_parse_diagnostics_per_stage
        if cap is not None:
            others = others[:cap]
    kept = {id(d) for d in others}
    return [d for d in diagnostics if d.repaired or id(d) in kept]
