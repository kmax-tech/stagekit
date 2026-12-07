"""CASA's prompts: Tables 6, 7 and 8 of Liu, Feng & Chang (NAACL 2024).

Byte-identical to the lab port (counterfactual-worlds 06-casa-repro,
``scripts/casa.py``: EXTRACT_FORMAT / SAMPLE_FORMAT / REVISE_FORMAT); the
item-wise diff against the lab run depends on identical prompt bytes. The
``### Instruction / ### Input / ### Response`` frame is part of the
prompt. CASA sent it as a raw completion (backend ``ollama_completion``);
sent through a chat backend the model sees the same text inside a user
turn, which is a deviation from the original a report has to name.

A rewrite mints a new name; these four are pinned by hash in
tests/test_casa_prompts_parsers.py.
"""

from pathlib import Path

from stagekit.prompts.base import PromptTemplate
from stagekit.prompts.registry import register_prompt

TEMPLATE_DIR = Path(__file__).parent / "prompt_templates"

#: prompt name -> (file below TEMPLATE_DIR, required fields)
CASA_PROMPTS: dict[str, tuple[str, list[str]]] = {
    "casa_claim_extract": ("claim-extract.txt", ["text", "choices"]),
    "casa_sample_single": ("sample-single.txt", ["n", "neg_premise", "neg_conclusion"]),
    "casa_sample_multi": (
        "sample-multi.txt", ["n", "other_premises", "neg_premise", "neg_conclusion"],
    ),
    "casa_revise": ("revise.txt", ["context", "premise"]),
}


def _register(name: str, filename: str, fields: list[str]) -> None:
    @register_prompt(name)
    def _factory() -> PromptTemplate:
        return PromptTemplate(
            name=name,
            template_str=(TEMPLATE_DIR / filename).read_text(encoding="utf-8"),
            required_fields=list(fields),
        )


for _name, (_filename, _fields) in CASA_PROMPTS.items():
    _register(_name, _filename, _fields)
