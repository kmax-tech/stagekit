"""Prompts registered from a directory: each file under its name, refusals loud."""

import pytest

from stagekit.prompts import registry
from stagekit.prompts.base import PromptRenderer
from stagekit.utils.registry import LazyRegistry


@pytest.fixture(autouse=True)
def fresh_registry(monkeypatch):
    reg = LazyRegistry("prompt", {})
    monkeypatch.setattr(registry, "PROMPT_REGISTRY", reg)
    return reg


def test_each_file_registers_under_its_name(tmp_path, fresh_registry):
    (tmp_path / "judge_pair.txt").write_text("Compare $left with $right. $left first.")
    (tmp_path / "plain.txt").write_text("No fields.")
    (tmp_path / ".DS_Store").write_bytes(b"\0")

    assert registry.register_prompt_dir(tmp_path) == ["judge_pair", "plain"]
    template = fresh_registry.get("judge_pair")
    assert template.required_fields == ["left", "right"]
    assert PromptRenderer.render(template, {"left": "A", "right": "B"}) == "Compare A with B. A first."
    assert fresh_registry.get("plain").required_fields == []


def test_a_file_of_another_kind_is_refused(tmp_path, fresh_registry):
    (tmp_path / "ok.txt").write_text("x")
    (tmp_path / "notes.md").write_text("x")
    with pytest.raises(ValueError, match=r"more than <name>.txt files: \['notes.md'\]"):
        registry.register_prompt_dir(tmp_path)
    assert fresh_registry.available() == []


def test_a_taken_name_is_refused_and_nothing_registers(tmp_path, fresh_registry):
    fresh_registry.register("taken")(object())
    (tmp_path / "taken.txt").write_text("x")
    (tmp_path / "new.txt").write_text("x")
    with pytest.raises(ValueError, match=r"already registered: \['taken'\]"):
        registry.register_prompt_dir(tmp_path)
    assert fresh_registry.available() == ["taken"]


def test_an_empty_or_missing_directory_is_refused(tmp_path):
    with pytest.raises(ValueError, match="holds no <name>.txt file"):
        registry.register_prompt_dir(tmp_path)
    with pytest.raises(FileNotFoundError):
        registry.register_prompt_dir(tmp_path / "missing")


# --------------------------------------------------
# {name} placeholders (str.format), as labkit protocols write them
# --------------------------------------------------

def test_a_directory_of_format_templates_registers_and_renders_as_str_format(tmp_path, fresh_registry):
    """The template file can be the protocol's Prompt block word for word:
    {left} is a field, {{ and }} are literal braces, $ is plain text."""
    (tmp_path / "judge.txt").write_text('Compare {left} with {right} for $5. Answer {{"pick": "A"}}.')

    registry.register_prompt_dir(tmp_path, placeholder_style="format")
    template = fresh_registry.get("judge")
    assert (template.placeholder_style, template.required_fields) == ("format", ["left", "right"])
    assert PromptRenderer.render(template, {"left": "A", "right": "B"}) == (
        'Compare A with B for $5. Answer {"pick": "A"}.')


def test_a_format_placeholder_that_is_no_field_name_is_refused(tmp_path, fresh_registry):
    for text in ("Rank {}.", "Rank {0}.", "Rank {item.text}.", "Rank {item[0]}.", "Rank {item."):
        (tmp_path / "bad.txt").write_text(text)
        with pytest.raises(ValueError, match="bad"):
            registry.register_prompt_dir(tmp_path, placeholder_style="format")
        assert fresh_registry.available() == []


def test_an_unknown_placeholder_style_is_refused(tmp_path):
    (tmp_path / "x.txt").write_text("x")
    with pytest.raises(ValueError, match="placeholder style 'jinja'"):
        registry.register_prompt_dir(tmp_path, placeholder_style="jinja")  # type: ignore[arg-type]  # the refusal under test


def test_the_style_is_part_of_the_version_and_the_dollar_version_is_unchanged():
    """Same text, other style: other rendering ({{ is a brace in one, two in
    the other), so another version; the dollar version stays the sha of the
    text alone, as every stored prompt_version was computed."""
    import hashlib

    from stagekit.prompts.base import PromptTemplate

    text = "Answer {{x}}."
    dollar = PromptTemplate(name="t", template_str=text, required_fields=[])
    braces = PromptTemplate(name="t", template_str=text, required_fields=[], placeholder_style="format")
    assert dollar.version == hashlib.sha256(text.encode()).hexdigest()[:8]
    assert braces.version != dollar.version


def test_conformance_reads_a_format_template_by_its_style(monkeypatch, fresh_registry):
    from stagekit.pipeline import conformance
    from stagekit.prompts.base import PromptTemplate

    monkeypatch.setattr(conformance, "PROMPT_REGISTRY", fresh_registry)
    fresh_registry.register("ok")(PromptTemplate(
        name="ok", template_str="Rank {x} at $1.", required_fields=["x"], placeholder_style="format"))
    fresh_registry.register("drift")(PromptTemplate(
        name="drift", template_str="Rank {x} and {y}.", required_fields=["x"], placeholder_style="format"))
    fresh_registry.register("broken")(PromptTemplate(
        name="broken", template_str="Rank {0}.", required_fields=[], placeholder_style="format"))

    assert conformance.check_prompt("ok") == []
    assert conformance.check_prompt("drift") == [
        "prompt 'drift': required_fields ['x'] are not its placeholders ['x', 'y']"]
    [problem] = conformance.check_prompt("broken")
    assert problem.startswith("prompt 'broken': ")


def test_the_echo_check_sees_a_format_template_s_example_as_the_model_does():
    """The parser refuses an answer that repeats the template's example JSON;
    in a format template that example is written with doubled braces, which
    the model never sees."""
    from stagekit.parsers.base import BaseResponseParser
    from stagekit.prompts.base import PromptTemplate

    template = PromptTemplate(
        name="t", template_str='Rank {item}. Answer {{"ranking": ["A1", "A2"]}}.',
        required_fields=["item"], placeholder_style="format")
    assert template.literal_text == 'Rank {item}. Answer {"ranking": ["A1", "A2"]}.'
    echo = {"ranking": ["A2", "A1"]}
    assert BaseResponseParser._is_template_example(None, echo, template.literal_text)  # type: ignore[arg-type]  # self unused

    dollar = PromptTemplate(name="d", template_str='Rank $item for $$1. {"ranking": []}', required_fields=["item"])
    assert dollar.literal_text == dollar.template_str
