"""Artifact schemas of the CASA stages.

The three fields that may cross a run boundary (``preload_artifacts``)
are registered with ``ARTIFACT_SCHEMA_REGISTRY`` under their field name,
so a preloaded value is shape-checked like one produced in the run.
"""

from stagekit.stages.artifact_schemas import ARTIFACT_SCHEMA_REGISTRY

CASA_CLAIMS: dict = {
    "type": "list",
    "item_schema": {
        "required_keys": ["id", "text", "claims", "conclusion_index", "conclusion", "premises"],
        "key_types": {"claims": list, "premises": list, "conclusion_index": int},
    },
}

CASA_SKIPPED: dict = {
    "type": "list",
    "allow_empty": True,
    "item_schema": {"required_keys": ["id", "reason"]},
}

CASA_FLAGGED_NEGATIONS: dict = {
    "type": "list",
    "allow_empty": True,
    "item_schema": {
        "required_keys": ["id", "premise_index", "sentence", "negation", "nonwords", "negator_warned"],
        "key_types": {"nonwords": list, "negator_warned": bool},
    },
}

CASA_UNITS: dict = {
    "type": "list",
    "item_schema": {
        "required_keys": [
            "id", "premise_index", "unit_index", "n_requested", "premise",
            "neg_premise", "neg_premise_unchanged", "conclusion", "neg_conclusion",
            "context", "revised", "revision_response", "sample_response", "negator",
        ],
        "key_types": {"premise_index": int, "unit_index": int, "n_requested": int},
    },
}

CASA_UNIT_SCORES: dict = {
    "type": "list",
    "item_schema": {
        "required_keys": ["id", "premise_index", "unit_index", "nli"],
        "key_types": {"nli": dict},
    },
}

CASA_SCORES: dict = {
    "type": "list",
    "item_schema": {
        "required_keys": ["id", "ps_mean", "ps_min", "pred_vote", "n_premises",
                          "n_premises_scored", "per_premise"],
        "key_types": {"per_premise": list},
    },
}

PRELOAD_FIELDS: dict[str, dict] = {
    "units": CASA_UNITS,
    "unit_scores": CASA_UNIT_SCORES,
    "casa_scores": CASA_SCORES,
}

for _field, _schema in PRELOAD_FIELDS.items():
    ARTIFACT_SCHEMA_REGISTRY.register(_field)(_schema)
