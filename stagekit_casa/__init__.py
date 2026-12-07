"""CASA (Liu, Feng & Chang, NAACL 2024) as a stagekit topic.

Argument sufficiency as Pearl's probability of sufficiency,
PS = P(Y(X=1)=1 | X=0, Y=0): sample contexts in which neither the premise
X nor the conclusion Y holds, set the premise by revising the context, and
let an NLI model say whether the conclusion now follows.

A project loads the topic by naming it in its config (``topics:
[stagekit_casa]``) and installs its dependencies with the extra ``casa``
(``pip install stagekit[casa]``: the rule-based negator, its spaCy model's
host package, torch and transformers for the NLI model). The framework
(``stagekit``) never imports this package.

Stages, in pipeline order::

    casa_claim_extract   split the argument, the model picks the conclusion
      or casa_given_claims   take premises and conclusion from the records
    casa_intervene       negate, sample contexts, revise each to hold the premise
    casa_estimate        NLI(revised context -> conclusion), no LLM
    casa_score           ps_mean and the vote per item, diagnostics, stories.md

Both claim stages write the same ``claims`` artifact, so the chain after
them does not know which one ran. Why the port looks the way it does:
NOTES.md, 2026-12-07.
"""

#: stages whose artifacts another run may read through a pin (stagekit/run/pins.py)
PUBLISHER_STAGE_TYPES = ["casa_intervene", "casa_score"]

REGISTRATIONS = {
    "stage": {
        "casa_claim_extract": "stagekit_casa.claims",
        "casa_given_claims": "stagekit_casa.claims",
        "casa_intervene": "stagekit_casa.intervene",
        "casa_estimate": "stagekit_casa.estimate",
        "casa_score": "stagekit_casa.score",
    },
    "prompt": {
        "casa_claim_extract": "stagekit_casa.prompts",
        "casa_sample_single": "stagekit_casa.prompts",
        "casa_sample_multi": "stagekit_casa.prompts",
        "casa_revise": "stagekit_casa.prompts",
    },
    "parser": {
        "casa_conclusion_index": "stagekit_casa.parsers",
        "casa_context_lines": "stagekit_casa.parsers",
        "casa_revision": "stagekit_casa.parsers",
        "casa_context_lines_chat": "stagekit_casa.parsers",
        "casa_revision_chat": "stagekit_casa.parsers",
    },
    "artifact schema": {
        "units": "stagekit_casa.schemas",
        "unit_scores": "stagekit_casa.schemas",
        "casa_scores": "stagekit_casa.schemas",
    },
}
