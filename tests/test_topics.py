"""Loading topics: each refusal names the topic, a loaded topic adds its names."""

import ast
import textwrap
from pathlib import Path

import pytest

from stagekit.run import pins, topics
from stagekit.utils.registry import LazyRegistry

REG = LazyRegistry("thing", {"core_thing": "stagekit.utils.registry"})
STAGE_REG = LazyRegistry("stage", {})


@pytest.fixture()
def isolated(monkeypatch, tmp_path):
    """One registry of kind "thing", no topic loaded, topic modules from tmp_path."""
    fresh = LazyRegistry("thing", {"core_thing": "stagekit.utils.registry"})
    monkeypatch.setattr(topics, "REGISTRY_HOMES", {"thing": "tests.test_topics:REG",
                                                   "stage": "tests.test_topics:STAGE_REG"})
    monkeypatch.setattr(f"{__name__}.STAGE_REG", LazyRegistry("stage", {}))
    monkeypatch.setattr(topics, "_loaded", [])
    monkeypatch.setattr(pins, "_publisher_stage_types", [])
    monkeypatch.setattr(pins, "_baseline_prediction_stages", [])
    monkeypatch.setattr(f"{__name__}.REG", fresh)
    monkeypatch.syspath_prepend(str(tmp_path))

    def write_topic(name: str, body: str) -> str:
        (tmp_path / f"{name}.py").write_text(textwrap.dedent(body))
        return name

    return fresh, write_topic


def test_a_loaded_topic_adds_its_names(isolated):
    reg, write_topic = isolated
    topic = write_topic("topic_ok", """
        REGISTRATIONS = {"thing": {"a": "topic_ok_items"}}
    """)
    topics.load_topics([topic])
    topics.load_topics([topic])  # idempotent
    assert reg.available() == ["a", "core_thing"]
    assert topics.loaded_topics() == (topic,)


def test_an_unimportable_topic_is_named(isolated):
    with pytest.raises(topics.TopicError, match="topic 'no_such_topic' .* cannot be imported"):
        topics.load_topics(["no_such_topic"])


def test_a_topic_without_registrations_is_named(isolated):
    _, write_topic = isolated
    topic = write_topic("topic_bare", "X = 1\n")
    with pytest.raises(topics.TopicError, match="topic 'topic_bare' has no REGISTRATIONS"):
        topics.load_topics([topic])


def test_a_kind_no_registry_knows_is_named_with_its_topic(isolated):
    _, write_topic = isolated
    topic = write_topic("topic_kind", """
        REGISTRATIONS = {"widget": {"a": "m"}}
    """)
    with pytest.raises(topics.TopicError, match=r"topic 'topic_kind' registers under \['widget'\]"):
        topics.load_topics([topic])


def test_a_name_mapped_elsewhere_is_refused_without_half_loading(isolated):
    reg, write_topic = isolated
    topic = write_topic("topic_clash", """
        REGISTRATIONS = {"thing": {"core_thing": "elsewhere"}}
    """)
    with pytest.raises(topics.TopicError, match="topic 'topic_clash' .*core_thing"):
        topics.load_topics([topic])
    assert reg.available() == ["core_thing"]
    assert topics.loaded_topics() == ()


def test_an_unknown_name_says_which_topics_were_loaded(isolated):
    reg, write_topic = isolated
    topics.load_topics([write_topic("topic_named", 'REGISTRATIONS = {"thing": {"a": "m"}}\n')])
    with pytest.raises(ValueError, match=r"Unknown thing: 'b' \(topics that added thing names: \['topic_named'\]\)"):
        reg.get("b")


def test_every_framework_registry_has_its_home():
    """REGISTRY_HOMES resolves, and no LazyRegistry of the framework is missing from it."""
    for kind in topics.REGISTRY_HOMES:
        assert topics.registry_of(kind)._kind == kind
    assert lazy_registries_in_the_source() == set(topics.REGISTRY_HOMES.values())


def lazy_registries_in_the_source() -> set[str]:
    """Every module-level ``NAME = LazyRegistry(...)`` in stagekit, as "module:NAME"."""
    package = Path(topics.__file__).resolve().parents[1]
    found = set()
    for path in package.rglob("*.py"):
        module = ".".join(path.relative_to(package.parent).with_suffix("").parts)
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                    and getattr(node.value.func, "id", None) == "LazyRegistry"):
                found |= {f"{module}:{t.id}" for t in node.targets if isinstance(t, ast.Name)}
    return found


def test_a_topic_loads_the_topics_it_requires_first(isolated):
    reg, write_topic = isolated
    write_topic("topic_base", """
        REGISTRATIONS = {"thing": {"base": "topic_base_items"}}
    """)
    topic = write_topic("topic_needs_base", """
        REQUIRES = ["topic_base"]
        REGISTRATIONS = {"thing": {"extra": "topic_needs_base_items"}}
    """)
    topics.load_topics([topic])
    assert reg.available() == ["base", "core_thing", "extra"]
    assert topics.loaded_topics() == ("topic_base", topic)
    topics.load_topics(["topic_base"])  # already loaded through the requirement
    assert topics.loaded_topics() == ("topic_base", topic)


def test_a_required_topic_that_fails_names_the_topic_that_required_it(isolated):
    _, write_topic = isolated
    topic = write_topic("topic_needs_missing", """
        REQUIRES = ["no_such_topic"]
        REGISTRATIONS = {"thing": {"a": "m"}}
    """)
    with pytest.raises(topics.TopicError, match="'no_such_topic' .*required by 'topic_needs_missing'"):
        topics.load_topics([topic])
    assert topics.loaded_topics() == ()


def test_topics_that_require_each_other_are_refused(isolated):
    _, write_topic = isolated
    write_topic("topic_ring_a", """
        REQUIRES = ["topic_ring_b"]
        REGISTRATIONS = {"thing": {"a": "m"}}
    """)
    write_topic("topic_ring_b", """
        REQUIRES = ["topic_ring_a"]
        REGISTRATIONS = {"thing": {"b": "m"}}
    """)
    with pytest.raises(topics.TopicError, match="require each other: topic_ring_a -> topic_ring_b -> topic_ring_a"):
        topics.load_topics(["topic_ring_a"])


def test_requires_must_be_a_list_of_names(isolated):
    _, write_topic = isolated
    topic = write_topic("topic_bad_requires", """
        REQUIRES = "topic_base"
        REGISTRATIONS = {"thing": {"a": "m"}}
    """)
    with pytest.raises(topics.TopicError, match="topic 'topic_bad_requires': REQUIRES must be a list"):
        topics.load_topics([topic])


def test_a_topic_names_its_stages_whose_artifacts_can_be_pinned(isolated):
    _, write_topic = isolated
    topic = write_topic("topic_publishes", """
        REGISTRATIONS = {"thing": {"a": "m"}, "stage": {"make_a": "m", "make_b": "m"}}
        PUBLISHER_STAGE_TYPES = ["make_b"]
    """)
    assert pins.publisher_stage_types() == ()
    topics.load_topics([topic])
    topics.load_topics([topic])
    assert pins.publisher_stage_types() == ("make_b",)


def test_a_publisher_must_be_a_stage_of_the_same_topic(isolated):
    _, write_topic = isolated
    topic = write_topic("topic_publishes_foreign", """
        REGISTRATIONS = {"thing": {"a": "m"}, "stage": {"make_a": "m"}}
        PUBLISHER_STAGE_TYPES = ["someone_elses_stage"]
    """)
    with pytest.raises(topics.TopicError,
                       match=r"topic 'topic_publishes_foreign': PUBLISHER_STAGE_TYPES names "
                             r"\['someone_elses_stage'\], which are not stages it registers"):
        topics.load_topics([topic])
    assert pins.publisher_stage_types() == () and topics.loaded_topics() == ()


def test_publisher_stage_types_must_be_a_list_of_names(isolated):
    _, write_topic = isolated
    topic = write_topic("topic_publishes_text", """
        REGISTRATIONS = {"thing": {"a": "m"}, "stage": {"make_a": "m"}}
        PUBLISHER_STAGE_TYPES = "make_a"
    """)
    with pytest.raises(topics.TopicError, match="PUBLISHER_STAGE_TYPES must be a list"):
        topics.load_topics([topic])


def test_a_topic_names_the_stages_whose_predictions_are_a_baseline(isolated):
    _, write_topic = isolated
    topic = write_topic("topic_baselines", """
        REGISTRATIONS = {"thing": {"a": "m"}, "stage": {"direct_question": "m"}}
        BASELINE_PREDICTION_STAGES = ["direct_question", "name_of_an_old_run"]
    """)
    assert pins.baseline_prediction_stages() == ()
    topics.load_topics([topic])
    topics.load_topics([topic])
    assert pins.baseline_prediction_stages() == ("direct_question", "name_of_an_old_run")


def test_baseline_prediction_stages_must_be_a_list_of_names(isolated):
    _, write_topic = isolated
    topic = write_topic("topic_baselines_text", """
        REGISTRATIONS = {"thing": {"a": "m"}}
        BASELINE_PREDICTION_STAGES = "direct_question"
    """)
    with pytest.raises(topics.TopicError, match="BASELINE_PREDICTION_STAGES must be a list"):
        topics.load_topics([topic])
    assert pins.baseline_prediction_stages() == ()


# ── what the two lists do in a run directory ──────────────────────────

def _run_with(tmp_path, stage_artifacts):
    from stagekit.run.artifact_manager import ArtifactManager

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    am = ArtifactManager.for_run(run_dir)
    for stage, artifacts in stage_artifacts.items():
        am.save_stage_artifacts(stage, artifacts)
    return run_dir


PREDICTIONS = [{"id": "a", "type": {"label": "x"}}]


def test_without_a_topic_a_run_offers_nothing_to_pin(isolated, tmp_path):
    run = _run_with(tmp_path, {"direct_question": {"direct_question.predictions": PREDICTIONS}})
    assert pins.pinnable_artifacts(run) == {}


def test_a_named_baseline_stage_is_pinned_under_the_role_key(isolated, tmp_path):
    _, write_topic = isolated
    topics.load_topics([write_topic("topic_one_baseline", """
        REGISTRATIONS = {"thing": {"a": "m"}}
        BASELINE_PREDICTION_STAGES = ["direct_question"]
    """)])
    run = _run_with(tmp_path, {"direct_question": {"direct_question.predictions": PREDICTIONS},
                               "other_stage": {"other_stage.predictions": PREDICTIONS}})
    found = pins.pinnable_artifacts(run)
    assert set(found) == {pins.BASELINE_PREDICTIONS_KEY}
    assert "direct_question" in found[pins.BASELINE_PREDICTIONS_KEY].file


def test_two_baseline_stages_in_one_run_are_refused(isolated, tmp_path):
    _, write_topic = isolated
    topics.load_topics([write_topic("topic_two_baselines", """
        REGISTRATIONS = {"thing": {"a": "m"}}
        BASELINE_PREDICTION_STAGES = ["direct_question", "likelihood_question"]
    """)])
    run = _run_with(tmp_path, {"direct_question": {"direct_question.predictions": PREDICTIONS},
                               "likelihood_question": {"likelihood_question.predictions": PREDICTIONS}})
    with pytest.raises(pins.PinError, match="all produced predictions"):
        pins.pinnable_artifacts(run)
