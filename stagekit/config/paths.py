"""Where the project lives: the directory a run reads its configs from and writes its output to.

The project root is the directory named by the environment variable
``STAGEKIT_PROJECT_ROOT``, else the one of the working directory and its
parents that holds ``config/config.yaml`` — exactly one: with two on the
way up (an experiment area with its own config directory needs a
``config.yaml``, stagekit/run/utils.py) the search does not guess, the
variable must name the root. The root, once found, stays for the process:
a later change of the variable raises ``ProjectRootChangedError`` at the
next lookup — also from ``load_project_env``, which the first import of
``stagekit.main_pipeline`` calls, so that import raises after such a
change — and ``reset_project_root`` starts a new project context. It is
looked up on first use
of a name below (``PROJECT_ROOT``, ``CONFIG_DIR``,
``EXPERIMENTS_CONFIG_DIR``, ``PINS_FILE``), so stagekit imports outside a
project; using one of these names there raises ``ProjectRootError``.
The project's ``.env`` is the one in that root (``load_project_env``).
A relative path in a config (``data.dataset_path``, ``meta.cache_dir``, a
stage's declared path keys) means a path below that root, wherever the run
was started (``project_path``).
"""

import os
from pathlib import Path

from dotenv import load_dotenv

ENV_VAR = "STAGEKIT_PROJECT_ROOT"
MARKER = Path("config") / "config.yaml"


class ProjectRootError(RuntimeError):
    """No project root, or more than one: the variable is unset and the search
    finds no config/config.yaml, or several."""


class ProjectRootChangedError(RuntimeError):
    """``STAGEKIT_PROJECT_ROOT`` changed after the project root was fixed.

    Not a ``ProjectRootError``: code that treats "no project" as allowed
    (``load_project_env``) must not take a changed variable for it."""


#: (the variable's value when the root was fixed, None if unset; the root),
#: None before the first lookup and after ``reset_project_root``.
_fixed: tuple[str | None, Path] | None = None


def find_project_root() -> Path:
    """The project root, by ``STAGEKIT_PROJECT_ROOT`` or by search from the working directory.

    The first lookup fixes the root for the process. When the variable
    later has another value (set, unset or changed; an empty variable
    counts as unset), the root is looked up again under it: the same
    resolved directory is no change (a script that sets the variable to
    the root the search already found), another directory, or none,
    raises instead of being ignored — the configs, data and ``.env`` read
    so far came from the fixed root. ``reset_project_root`` starts a new
    project context.

    Raises:
        ProjectRootError: If the variable names a directory without
            ``config/config.yaml``, or it is unset and the working directory
            and its parents hold none, or more than one.
        ProjectRootChangedError: If the variable changed after the root
            was fixed and now leads to another root, or to none.
    """
    global _fixed
    named = os.environ.get(ENV_VAR) or None
    if _fixed is None:
        root = _look_up_root(named)
        _fixed = (named, root)
        return root
    fixed_named, root = _fixed
    if named == fixed_named:
        return root
    try:
        now = _look_up_root(named)
    except ProjectRootError as e:
        raise ProjectRootChangedError(
            f"{ENV_VAR} changed from {fixed_named!r} to {named!r} after the project root "
            f"was fixed at {root}, and now leads to no root ({e}); call reset_project_root() "
            f"to start a new project context"
        ) from e
    if now != root:
        raise ProjectRootChangedError(
            f"{ENV_VAR} changed from {fixed_named!r} to {named!r} after the project root "
            f"was fixed at {root}; it now leads to {now}; call reset_project_root() to start "
            f"a new project context"
        )
    _fixed = (named, root)
    return root


def reset_project_root() -> None:
    """Forget the fixed project root: the next lookup reads the variable and
    the working directory again.

    The one way to change the project within a process (and between tests);
    ``find_project_root.cache_clear()``, the name of the earlier cache, is
    the same call.
    Only the root is forgotten: what was read under the old root — the
    project's ``.env`` in the environment, registered prompts, loaded
    topics, ``run.utils.config_topics`` — stays. Call ``load_project_env()``
    afterwards to load the new root's ``.env``; its values override, but a
    variable only the old ``.env`` set stays in the environment.

    Side effects:
        Clears the module's fixed root.
    """
    global _fixed
    _fixed = None


# The name functools.cache gave the reset; topic repos' tests call it
# (fallacy-detection tests/test_data_loader.py). Functions take attributes,
# the type checker does not know this one.
find_project_root.cache_clear = reset_project_root  # type: ignore[attr-defined]


def _look_up_root(named: str | None) -> Path:
    """The root the variable's value *named* names, else the one the search
    from the working directory finds. Raises ``ProjectRootError`` as
    ``find_project_root`` documents."""
    if named:
        root = Path(named).resolve()
        if not (root / MARKER).is_file():
            raise ProjectRootError(f"{ENV_VAR}={named} holds no {MARKER}")
        return root
    here = Path.cwd().resolve()
    found = [c for c in (here, *here.parents) if (c / MARKER).is_file()]
    if not found:
        raise ProjectRootError(f"no {MARKER} in {here} or a parent, and {ENV_VAR} is not set")
    if len(found) > 1:
        raise ProjectRootError(
            f"ambiguous project root: {MARKER} in {[str(c) for c in found]} — "
            f"set {ENV_VAR} to the project's directory"
        )
    return found[0]


def load_project_env() -> Path | None:
    """Load ``<project root>/.env`` (backend addresses, keys) into the environment.

    Its values override variables already set. The root is the one
    ``find_project_root`` finds, so the variable and the search apply to
    the ``.env`` as well; a ``.env`` in a subdirectory of the project (an
    experiment area) is not read.

    Returns:
        The file loaded, or None when stagekit runs outside a project (no
        root — importing stagekit there is allowed) or the project has no
        ``.env``.

    Raises:
        ProjectRootChangedError: If ``STAGEKIT_PROJECT_ROOT`` changed after
            the root was fixed — not taken for "outside a project".
    """
    try:
        root = find_project_root()
    except ProjectRootError:
        return None
    env = root / ".env"
    if not env.is_file():
        return None
    load_dotenv(env, override=True)
    return env


def project_path(path: str | Path) -> Path:
    """PATH as a config means it: a relative path below the project root
    (``find_project_root``), not below the working directory; an absolute
    path unchanged.

    Called where a path is used, never written back: the config keeps its
    text, which is what the repro hash reads.

    Raises:
        ProjectRootError: For a relative path when there is no project root,
            or more than one.
    """
    path = Path(path)
    return path if path.is_absolute() else find_project_root() / path


#: name -> its path below the project root
_BELOW_ROOT = {
    "PROJECT_ROOT": Path("."),
    "CONFIG_DIR": Path("config"),
    "EXPERIMENTS_CONFIG_DIR": Path("config") / "experiments",
    # The publication layer: which run feeds which downstream pipeline
    # (stagekit/run/pins.py). Version-controlled in the project.
    "PINS_FILE": Path("published") / "pins.yaml",
}


def __getattr__(name: str) -> Path:
    # Only these names look the root up; anything else (Python asks a
    # module for __path__ and the like) is a plain AttributeError.
    if name not in _BELOW_ROOT:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    root = find_project_root()
    return root if name == "PROJECT_ROOT" else root / _BELOW_ROOT[name]
