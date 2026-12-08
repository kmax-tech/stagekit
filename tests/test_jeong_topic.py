"""The Jeong topic loads the way a project loads it, and the framework never imports it.

Loading runs in a fresh interpreter: a topic loaded here would stay in
the registries of every later test (tests/conftest.py: no topic).
"""

import ast
import hashlib
import importlib
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import stagekit_jeong
from stagekit.pipeline import conformance
from stagekit_jeong import schemas
from stagekit_jeong.prompts import JEONG_PROMPTS, TEMPLATE_DIR

ROOT = Path(__file__).resolve().parents[1]

_LOAD = """
import json
from stagekit.run.topics import load_topics, registry_of
import stagekit_jeong
load_topics(["stagekit_jeong"])
resolved = {}
for kind, names in stagekit_jeong.REGISTRATIONS.items():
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
        "stage": ["jeong_augment", "jeong_query", "jeong_classify"],
        "prompt": ["jeong_cg_augment", "jeong_ex_augment", "jeong_cg_query", "jeong_ex_query", "jeong_classify"],
        "parser": ["jeong_counterargument", "jeong_explanation", "jeong_query", "jeong_verdict"],
        "artifact schema": ["augmentations", "queries"],
    }


#: sha256 of each template file. A changed prompt is another instrument: it
#: gets a new name, and this table a new line.
PROMPT_SHA256 = {
    "cg-augment.txt": "94051388bb7da7d1a9a5927a9b2d5d9f42d35b075283f8cd10dd017d6c69624a",
    "cg-query.txt": "fb918795d842200f42102ca0dfd99c909be3ea9b00463fc2c94340574c695135",
    "classify.txt": "a3e50c13b195d4037a9fb4724540348aeeee4a69834f58b4bb9d3ace923ffa08",
    "ex-augment.txt": "94772740b4acb15a23b38a8ed9ec1a93345293f73f0335392967a44e3a5d41e1",
    "ex-query.txt": "946db5c8e7ab759e6743d92a9d3723a8c2bb39fa2450cd051ff6e3521c518da8",
}


def test_the_prompt_files_are_the_pinned_ones_registered_and_shipped():
    on_disk = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in TEMPLATE_DIR.iterdir()}
    assert on_disk == PROMPT_SHA256
    assert sorted(on_disk) == sorted(filename for filename, _ in JEONG_PROMPTS.values())
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    patterns = pyproject["tool"]["setuptools"]["package-data"]["stagekit_jeong"]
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
            if any(n.split(".")[0] == "stagekit_jeong" for n in _imports(p))]
    assert not hits, hits


def test_the_import_scan_sees_the_topics_own_imports():
    """Probe: the same walk finds a known import, so an empty result above means something."""
    assert "stagekit_jeong.schemas" in _imports(ROOT / "stagekit_jeong" / "stages.py")


# ── the framework's conformance checks over every name the topic registers ──

# Importing a module registers its names directly; the topic itself stays
# unloaded in this process (tests/conftest.py).
for _names in stagekit_jeong.REGISTRATIONS.values():
    for _module in set(_names.values()):
        importlib.import_module(_module)


@pytest.mark.parametrize("name", sorted(stagekit_jeong.REGISTRATIONS["stage"]))
def test_stage_conforms(name):
    assert conformance.check_stage(name) == []


@pytest.mark.parametrize("name", sorted(stagekit_jeong.REGISTRATIONS["prompt"]))
def test_prompt_conforms(name):
    assert conformance.check_prompt(name) == []


@pytest.mark.parametrize("name", sorted(stagekit_jeong.REGISTRATIONS["parser"]))
def test_parser_conforms(name):
    assert conformance.check_parser(name) == []


def test_parser_cache_ids_are_unique():
    assert conformance.check_parser_cache_ids(stagekit_jeong.REGISTRATIONS["parser"]) == []


@pytest.mark.parametrize("name", ["JEONG_AUGMENTATIONS", "JEONG_QUERIES", "JEONG_SKIPPED"])
def test_schema_conforms(name):
    assert conformance.check_artifact_schema(getattr(schemas, name), where=name) == []


# ── the lists kept by hand agree in both directions ──

def _decorated_names(decorator: str) -> set[str]:
    """Names passed to ``@<decorator>("name")`` anywhere in the topic's source."""
    names = set()
    for path in (ROOT / "stagekit_jeong").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            for dec in getattr(node, "decorator_list", []):
                if isinstance(dec, ast.Call) and getattr(dec.func, "id", None) == decorator:
                    names.add(dec.args[0].value)
    return names


def test_every_name_the_modules_register_is_in_the_topics_map():
    assert _decorated_names("register_stage") == set(stagekit_jeong.REGISTRATIONS["stage"])
    assert _decorated_names("register_parser") == set(stagekit_jeong.REGISTRATIONS["parser"])
    assert set(JEONG_PROMPTS) == set(stagekit_jeong.REGISTRATIONS["prompt"])
    assert set(schemas.PRELOAD_FIELDS) == set(stagekit_jeong.REGISTRATIONS["artifact schema"])


def test_every_variant_names_registered_prompts_and_parsers():
    from stagekit_jeong.stages import VARIANTS

    for variant in VARIANTS.values():
        assert {variant.augment_prompt, variant.query_prompt} <= set(stagekit_jeong.REGISTRATIONS["prompt"])
        assert variant.augment_parser in stagekit_jeong.REGISTRATIONS["parser"]
