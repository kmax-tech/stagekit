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
        "parser": ["casa_conclusion_index", "casa_context_lines", "casa_revision"],
        "artifact schema": ["units", "unit_scores", "casa_scores"],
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
