"""Artifact schemas of the query chain's stages.

The two fields a later stage reads are registered with
``ARTIFACT_SCHEMA_REGISTRY`` under their field name, so a preloaded value
is shape-checked like one produced in the run. The verdicts are a
``predictions`` artifact of the framework (``PREDICTION_BATCH``).
"""

from stagekit.stages.artifact_schemas import ARTIFACT_SCHEMA_REGISTRY

#: jeong_augment: the argument as the prompts show it, and the text written about it
JEONG_AUGMENTATIONS: dict = {
    "type": "list",
    "item_schema": {
        "required_keys": ["id", "claim", "premises", "variant", "augmentation"],
        "key_types": {"claim": str, "premises": str, "variant": str, "augmentation": str},
    },
}

#: jeong_query: the argument and the one question it is classified by
JEONG_QUERIES: dict = {
    "type": "list",
    "item_schema": {
        "required_keys": ["id", "claim", "premises", "variant", "query"],
        "key_types": {"claim": str, "premises": str, "variant": str, "query": str},
    },
}

JEONG_SKIPPED: dict = {
    "type": "list",
    "allow_empty": True,
    "item_schema": {"required_keys": ["id", "reason"]},
}

PRELOAD_FIELDS: dict[str, dict] = {
    "augmentations": JEONG_AUGMENTATIONS,
    "queries": JEONG_QUERIES,
}

for _field, _schema in PRELOAD_FIELDS.items():
    ARTIFACT_SCHEMA_REGISTRY.register(_field)(_schema)
