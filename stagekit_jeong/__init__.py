"""The query chain of Jeong, Jang & Park (Findings of NAACL 2025) as a stagekit topic, binary.

"Large Language Models Are Better Logical Fallacy Reasoners with
Counterargument, Explanation, and Goal-Aware Prompt Formulation": the
model first writes a text about the argument (the paper's contextual
augmentation), turns it into one question, and classifies the argument by
that question. Two of the paper's three variants are here: ``cg`` (a
counterargument) and ``ex`` (an explanation).

A project loads the topic by naming it in its config (``topics:
[stagekit_jeong]``). The framework (``stagekit``) never imports this
package.

Stages, in pipeline order (each with the same ``variant``)::

    jeong_augment    step 1: the counterargument or the explanation
    jeong_query      step 2: one question made from it
    jeong_classify   step 3: fallacy / non-fallacy, by the question

Deviations from the paper, the same for both variants (prompts.py quotes
the source): the sentence "The text contains one of the following
logical fallacies" is left out, since here that is what is to be decided;
the label is fallacy / non-fallacy instead of a fallacy type; one
argument per call, given as claim and premises; a background text a record
carries stands before its premises; answers come as JSON. The
paper's goal variant and its ranking of the three variants by confidence
(its step 4) are not part of this topic.
"""

#: stages whose artifacts another run may read through a pin (stagekit/run/pins.py)
PUBLISHER_STAGE_TYPES: list[str] = []

REGISTRATIONS = {
    "stage": {
        "jeong_augment": "stagekit_jeong.stages",
        "jeong_query": "stagekit_jeong.stages",
        "jeong_classify": "stagekit_jeong.stages",
    },
    "prompt": {
        "jeong_cg_augment": "stagekit_jeong.prompts",
        "jeong_ex_augment": "stagekit_jeong.prompts",
        "jeong_cg_query": "stagekit_jeong.prompts",
        "jeong_ex_query": "stagekit_jeong.prompts",
        "jeong_classify": "stagekit_jeong.prompts",
    },
    "parser": {
        "jeong_counterargument": "stagekit_jeong.parsers",
        "jeong_explanation": "stagekit_jeong.parsers",
        "jeong_query": "stagekit_jeong.parsers",
        "jeong_verdict": "stagekit_jeong.parsers",
    },
    "artifact schema": {
        "augmentations": "stagekit_jeong.schemas",
        "queries": "stagekit_jeong.schemas",
    },
}
