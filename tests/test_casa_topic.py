"""The CASA topic loads the way a project loads it, and the framework never imports it.

Loading runs in a fresh interpreter: a topic loaded here would stay in
the registries of every later test (tests/conftest.py: no topic).
"""

import ast
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_LOAD = """
import json
from stagekit.run.topics import load_topics, registry_of
import stagekit_casa
load_topics(["stagekit_casa"])
resolved = {}
for kind, names in stagekit_casa.REGISTRATIONS.items():
    for name in names:
        registry_of(kind).get(name)   # imports the module the topic maps the name to
        resolved.setdefault(kind, []).append(name)
print(json.dumps(resolved))
"""


def test_every_registered_name_resolves_after_loading_the_topic():
    result = subprocess.run([sys.executable, "-c", _LOAD], cwd="/", capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr[-2000:]
    resolved = json.loads(result.stdout.strip().splitlines()[-1])
    assert resolved == {
        "stage": ["casa_claim_extract", "casa_given_claims", "casa_intervene",
                  "casa_estimate", "casa_score"],
        "prompt": ["casa_claim_extract", "casa_sample_single", "casa_sample_multi", "casa_revise"],
        "parser": ["casa_conclusion_index", "casa_context_lines", "casa_revision",
                   "casa_context_lines_chat", "casa_revision_chat"],
        "artifact schema": ["units", "unit_scores", "casa_scores"],
    }


_PIN_NAMES = """
import json
from stagekit.run import pins
from stagekit.run.topics import load_topics
before = pins.publisher_stage_types()
load_topics(["stagekit_casa"])
print(json.dumps({"before": before, "names": pins.publish_filenames()}))
"""


def test_a_project_with_this_topic_alone_can_list_what_it_may_pin():
    """The framework names no topic's stages: without a topic nothing
    publishes, with CASA alone its two artifacts and the baseline role do."""
    result = subprocess.run([sys.executable, "-c", _PIN_NAMES], cwd="/", capture_output=True,
                            text=True, check=False)
    assert result.returncode == 0, result.stderr[-2000:]
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report["before"] == []
    assert report["names"] == {
        "casa_intervene.units": "casa_units.json",
        "casa_score.casa_scores": "casa_scores.json",
        "baseline.predictions": "predictions.json",
    }


def test_every_prompt_file_is_registered_and_shipped():
    """A template file nobody registers, or a registered one missing from the
    package data, would only show in an installed copy."""
    import tomllib

    from stagekit_casa.prompts import CASA_PROMPTS, TEMPLATE_DIR

    on_disk = sorted(p.name for p in TEMPLATE_DIR.iterdir())
    assert on_disk == sorted(filename for filename, _ in CASA_PROMPTS.values())
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    patterns = pyproject["tool"]["setuptools"]["package-data"]["stagekit_casa"]
    assert all(any(Path(TEMPLATE_DIR.name, name).match(p) for p in patterns) for name in on_disk)


def _imports(path: Path) -> list[str]:
    names = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.append(node.module)
    return names


def test_the_framework_never_imports_the_topic():
    hits = [str(p.relative_to(ROOT)) for p in sorted((ROOT / "stagekit").rglob("*.py"))
            if any(n.split(".")[0] == "stagekit_casa" for n in _imports(p))]
    assert not hits, hits


def test_the_import_scan_sees_the_topics_own_imports():
    """Probe: the same walk finds a known import, so an empty result above means something."""
    assert "stagekit_casa.schemas" in _imports(ROOT / "stagekit_casa" / "claims.py")


# ── the framework's conformance checks over every name the topic registers ──
# In a project these run over the project topic's own map; CASA's names are
# in this topic's map, so they are checked here (new stage included).

import importlib

import pytest

import stagekit_casa
from stagekit.pipeline import conformance
from stagekit_casa import schemas

# Importing a module registers its names directly; the topic itself stays
# unloaded in this process (tests/conftest.py).
for _names in stagekit_casa.REGISTRATIONS.values():
    for _module in set(_names.values()):
        importlib.import_module(_module)


@pytest.mark.parametrize("name", sorted(stagekit_casa.REGISTRATIONS["stage"]))
def test_stage_conforms(name):
    assert conformance.check_stage(name) == []


@pytest.mark.parametrize("name", sorted(stagekit_casa.REGISTRATIONS["prompt"]))
def test_prompt_conforms(name):
    assert conformance.check_prompt(name) == []


@pytest.mark.parametrize("name", sorted(stagekit_casa.REGISTRATIONS["parser"]))
def test_parser_conforms(name):
    assert conformance.check_parser(name) == []


def test_parser_cache_ids_are_unique():
    assert conformance.check_parser_cache_ids(stagekit_casa.REGISTRATIONS["parser"]) == []


@pytest.mark.parametrize("name", ["CASA_CLAIMS", "CASA_SKIPPED", "CASA_UNITS",
                                  "CASA_UNIT_SCORES", "CASA_SCORES"])
def test_schema_conforms(name):
    assert conformance.check_artifact_schema(getattr(schemas, name), where=name) == []


def test_the_conformance_check_finds_a_breach():
    """Probe: the stage check reports a name it cannot resolve, so the empty lists above mean something."""
    assert conformance.check_stage("casa_no_such_stage") != []


# ── the lists kept by hand agree in both directions ──

def _decorated_names(decorator: str) -> set[str]:
    """Names passed to ``@<decorator>("name")`` anywhere in the topic's source."""
    names = set()
    for path in (ROOT / "stagekit_casa").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            for dec in getattr(node, "decorator_list", []):
                if isinstance(dec, ast.Call) and getattr(dec.func, "id", None) == decorator:
                    names.add(dec.args[0].value)
    return names


def test_every_name_the_modules_register_is_in_the_topics_map():
    """A stage registered in a module but missing from REGISTRATIONS is only
    there when another name happened to import its module first."""
    from stagekit_casa.prompts import CASA_PROMPTS

    assert _decorated_names("register_stage") == set(stagekit_casa.REGISTRATIONS["stage"])
    assert _decorated_names("register_parser") == set(stagekit_casa.REGISTRATIONS["parser"])
    assert set(CASA_PROMPTS) == set(stagekit_casa.REGISTRATIONS["prompt"])
    assert set(schemas.PRELOAD_FIELDS) == set(stagekit_casa.REGISTRATIONS["artifact schema"])


def test_every_stage_that_publishes_is_named_as_a_publisher():
    """A stage with ``publishes`` outside PUBLISHER_STAGE_TYPES could not be pinned, without a word."""
    from stagekit.pipeline.registry import get_stage_fn

    publishing = {name for name in stagekit_casa.REGISTRATIONS["stage"] if get_stage_fn(name).publishes}
    assert publishing == set(stagekit_casa.PUBLISHER_STAGE_TYPES)
