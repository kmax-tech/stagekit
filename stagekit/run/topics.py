"""Topics: the code an experiment adds to the framework, loaded by name.

The framework's registries know only the framework's own entries. A topic
is a module named in the config's ``topics:`` list; it carries
``REGISTRATIONS``, a mapping registry kind -> {name: module that
registers it}, and loading the topic adds those entries to the
registries::

    REGISTRATIONS = {
        "stage": {"fallacies_binary": "src.stages.llm.fallacies_binary"},
        "parser": {"binary_fallacy": "src.parsers.classification"},
    }

The modules themselves stay unimported until a name is first used, as
before. Loading is idempotent per process: a topic loaded twice is added
once.

A topic that builds on another names it in ``REQUIRES``, a list of topic
names; those are loaded first::

    REQUIRES = ["stagekit_casa"]

So a config (also the stored config of an earlier run) that names only the
requiring topic still gets both, and each topic's map holds its own
modules only.

A topic whose stages write artifacts another run may read through a pin
names those stage types in ``PUBLISHER_STAGE_TYPES``; what each of them
publishes is the stage class's ``publishes`` (stagekit/run/pins.py)::

    PUBLISHER_STAGE_TYPES = ["casa_intervene", "casa_score"]

A topic with baseline stages names them in ``BASELINE_PREDICTION_STAGES``:
whichever of them ran, its ``predictions`` are pinned under the one key
``baseline.predictions``. An entry is the stage's name in a run, so the
name of a stored run whose stage type was renamed later may stand there
too::

    BASELINE_PREDICTION_STAGES = ["fallacies_binary", "ex_combined_binary"]
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence

from stagekit.run.pins import add_baseline_prediction_stages, add_publisher_stage_types
from stagekit.utils.registry import LazyRegistry

#: registry kind (as a topic writes it: lower-case words separated by
#: spaces, the registry's own ``kind``) -> "module:attribute" of the
#: framework's registry. Every LazyRegistry of the framework is here
#: (tests/test_topics.py holds that).
REGISTRY_HOMES: dict[str, str] = {
    "stage": "stagekit.pipeline.registry:STAGE_REGISTRY",
    "prompt": "stagekit.prompts.registry:PROMPT_REGISTRY",
    "parser": "stagekit.parsers.registry:PARSER_REGISTRY",
    "data loader": "stagekit.data_loader.registry:DATA_LOADER_REGISTRY",
    "split strategy": "stagekit.splits.registry:SPLIT_STRATEGY_REGISTRY",
    "model": "stagekit.models.registry:MODEL_REGISTRY",
    "backend": "stagekit.models.backends.factory:BACKEND_REGISTRY",
    "derivation": "stagekit.stages.derived_artifacts:DERIVATION_REGISTRY",
    "artifact schema": "stagekit.stages.artifact_schemas:ARTIFACT_SCHEMA_REGISTRY",
    "pipeline check": "stagekit.config.validation:PIPELINE_CHECK_REGISTRY",
    "run-name label": "stagekit.run.combinator:RUN_LABEL_REGISTRY",
}

_loaded: list[str] = []


class TopicError(ValueError):
    """A topic in ``topics:`` that cannot be loaded; the message names it."""


def registry_of(kind: str) -> LazyRegistry:
    """The framework registry for *kind*.

    Raises:
        KeyError: If no registry has that kind.
    """
    module, attr = REGISTRY_HOMES[kind].split(":")
    return getattr(importlib.import_module(module), attr)


def load_topics(topics: Sequence[str]) -> None:
    """Import each topic and add its ``REGISTRATIONS`` to the registries.

    A topic's ``REQUIRES`` are loaded before the topic itself; a required
    topic that loaded stays loaded when the topic requiring it is refused
    afterwards.

    Raises:
        TopicError: If a topic cannot be imported, has no
            ``REGISTRATIONS``, has a ``REQUIRES`` that is not a list of
            names, requires a topic that requires it back, registers
            under a kind no registry has, maps a name that another
            topic or the framework maps elsewhere, or names in
            ``PUBLISHER_STAGE_TYPES`` something that is not a list of its
            own stage names, or has a ``BASELINE_PREDICTION_STAGES`` that
            is not a list of names. The message names the topic, and for a
            required topic the one that required it.
    """
    for topic in topics:
        _load_topic(topic, required_by=())


def _load_topic(topic: str, *, required_by: tuple[str, ...]) -> None:
    """Load *topic* after the topics it requires.

    Args:
        topic: Module name of the topic.
        required_by: The chain of topics whose ``REQUIRES`` led here,
            outermost first; empty for a topic named in the config.
    """
    if topic in _loaded:
        return
    if topic in required_by:
        ring = " -> ".join([*required_by[required_by.index(topic):], topic])
        raise TopicError(f"topics require each other: {ring}")
    origin = f" (required by '{required_by[-1]}')" if required_by else " (in topics)"
    try:
        module = importlib.import_module(topic)
    except ImportError as exc:
        raise TopicError(f"topic '{topic}'{origin} cannot be imported: {exc}") from exc
    registrations = getattr(module, "REGISTRATIONS", None)
    if not isinstance(registrations, dict):
        raise TopicError(
            f"topic '{topic}' has no REGISTRATIONS mapping "
            f"(registry kind -> {{name: module}})"
        )
    requires = getattr(module, "REQUIRES", [])
    if not isinstance(requires, list) or not all(isinstance(r, str) for r in requires):
        raise TopicError(f"topic '{topic}': REQUIRES must be a list of topic names, got {requires!r}")
    for required in requires:
        _load_topic(required, required_by=(*required_by, topic))
    unknown = sorted(set(registrations) - set(REGISTRY_HOMES))
    if unknown:
        raise TopicError(
            f"topic '{topic}' registers under {unknown}, which no registry knows "
            f"(registries: {sorted(REGISTRY_HOMES)})"
        )
    publishers = getattr(module, "PUBLISHER_STAGE_TYPES", [])
    if not isinstance(publishers, list) or not all(isinstance(s, str) for s in publishers):
        raise TopicError(
            f"topic '{topic}': PUBLISHER_STAGE_TYPES must be a list of stage names, got {publishers!r}"
        )
    foreign = sorted(set(publishers) - set(registrations.get("stage", {})))
    if foreign:
        raise TopicError(
            f"topic '{topic}': PUBLISHER_STAGE_TYPES names {foreign}, which are not stages it registers"
        )
    baselines = getattr(module, "BASELINE_PREDICTION_STAGES", [])
    if not isinstance(baselines, list) or not all(isinstance(s, str) for s in baselines):
        raise TopicError(
            f"topic '{topic}': BASELINE_PREDICTION_STAGES must be a list of stage names, got {baselines!r}"
        )
    # All conflicts first, so a refused topic leaves no registry half-extended.
    for kind, entries in registrations.items():
        taken = registry_of(kind).conflicts(entries)
        if taken:
            raise TopicError(
                f"topic '{topic}' registers {kind} names that are already "
                f"mapped to other modules: {taken}"
            )
    for kind, entries in registrations.items():
        registry_of(kind).add_modules(entries, topic=topic)
    add_publisher_stage_types(publishers)
    add_baseline_prediction_stages(baselines)
    _loaded.append(topic)


def loaded_topics() -> tuple[str, ...]:
    """The topics loaded in this process, in load order."""
    return tuple(_loaded)
