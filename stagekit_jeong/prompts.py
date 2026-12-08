"""The prompts of the query chain, after Jeong, Jang & Park (2025).

What the source says, and where:

Step 1 (App. B.2.1): "I'll give you some texts. The texts can be question
and answer pairs or sentences. The text contains one of the following
logical fallacies:{fallacy classes}. Represent the counterargument to the
text." For the explanation the last sentence reads "Analyze the text."

Step 2 (Table 9): "I'll give you some texts and text's counterarguments.
The texts can be question and answer pairs or sentences. Create one
question for each text that analyzes the text based on counterarguments
rather than directly asking what logical fallacy is." For the explanation:
"... text's explanations ... based on explanations rather than directly
asking what a logical fallacy is."

Step 3 (App. B.2.3): "Your task is to classify the type of fallacy in the
Text. The label can be ... Please classify the type of fallacy in the Text
based on the Query."

The deviations are named in the package docstring. The files were written
in fallacy-detection (src/prompts/explanation/, 2026-12-07 and -08) and
moved here; the two query templates name their third field
``augmentation`` for both variants, the rendered text is unchanged. A
rewrite mints a new name; these five are pinned by hash in
tests/test_jeong_topic.py.
"""

from pathlib import Path

from stagekit.prompts.base import PromptTemplate
from stagekit.prompts.registry import register_prompt

TEMPLATE_DIR = Path(__file__).parent / "prompt_templates"

#: prompt name -> (file below TEMPLATE_DIR, required fields)
JEONG_PROMPTS: dict[str, tuple[str, list[str]]] = {
    "jeong_cg_augment": ("cg-augment.txt", ["claim", "premises"]),
    "jeong_ex_augment": ("ex-augment.txt", ["claim", "premises"]),
    "jeong_cg_query": ("cg-query.txt", ["claim", "premises", "augmentation"]),
    "jeong_ex_query": ("ex-query.txt", ["claim", "premises", "augmentation"]),
    "jeong_classify": ("classify.txt", ["claim", "premises", "query"]),
}


def _register(name: str, filename: str, fields: list[str]) -> None:
    @register_prompt(name)
    def _factory() -> PromptTemplate:
        return PromptTemplate(
            name=name,
            template_str=(TEMPLATE_DIR / filename).read_text(encoding="utf-8"),
            required_fields=list(fields),
        )


for _name, (_filename, _fields) in JEONG_PROMPTS.items():
    _register(_name, _filename, _fields)
