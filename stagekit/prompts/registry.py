from pathlib import Path
from typing import List

from stagekit.prompts.base import PLACEHOLDER_STYLES, PlaceholderStyle, PromptTemplate, placeholders
from stagekit.utils.registry import LazyRegistry

#: The framework has no prompts of its own; a topic adds its entries
#: when loaded (stagekit/run/topics.py).
PROMPT_MODULE_MAP: dict[str, str] = {}

PROMPT_REGISTRY = LazyRegistry("prompt", PROMPT_MODULE_MAP)


def register_prompt(name: str):
    """Decorator that calls the factory, validates the result, and registers."""
    def decorator(factory):
        template = factory()
        if not isinstance(template, PromptTemplate):
            raise TypeError(
                f"Prompt '{name}' must return a PromptTemplate"
            )
        # Store the instance, not the factory
        PROMPT_REGISTRY.register(name)(template)
        return factory
    return decorator


def register_prompt_dir(directory: Path, placeholder_style: PlaceholderStyle = "dollar") -> list[str]:
    """Register every ``<name>.txt`` in *directory* as prompt ``<name>``.

    Prompts from outside the topic code — an experiment's own prompt
    directory. *placeholder_style* says how every file marks a field:
    ``"dollar"`` ``$name`` (``string.Template``), ``"format"`` ``{name}``
    (``str.format``, as labkit protocols write it; ``stagekit.prompts.base``).
    The required fields are the placeholders' names.

    Returns:
        The registered names, sorted.

    Raises:
        FileNotFoundError: If *directory* does not exist.
        ValueError: If the style is unknown, the directory holds no
            ``.txt`` file, a file of another kind (it would be skipped
            without a word), a name the registry already knows, or a
            template the style cannot render (naming the file). Nothing is
            registered then.
    """
    if placeholder_style not in PLACEHOLDER_STYLES:
        raise ValueError(f"placeholder style {placeholder_style!r} is none of {list(PLACEHOLDER_STYLES)}")
    if not directory.is_dir():
        raise FileNotFoundError(f"prompt directory not found: {directory}")
    files = sorted(f for f in directory.iterdir() if not f.name.startswith("."))
    others = [f.name for f in files if f.suffix != ".txt" or not f.is_file()]
    if others:
        raise ValueError(f"prompt directory {directory} holds more than <name>.txt files: {others}")
    if not files:
        raise ValueError(f"prompt directory {directory} holds no <name>.txt file")
    taken = sorted(f.stem for f in files if f.stem in PROMPT_REGISTRY.available())
    if taken:
        raise ValueError(f"prompts in {directory} are already registered: {taken}")
    templates = []
    for f in files:
        text = f.read_text(encoding="utf-8")
        try:
            fields = placeholders(text, placeholder_style)
        except ValueError as exc:
            raise ValueError(f"prompt file {f}: {exc}") from exc
        templates.append(PromptTemplate(
            name=f.stem, template_str=text, required_fields=fields, placeholder_style=placeholder_style,
        ))
    for template in templates:
        PROMPT_REGISTRY.register(template.name)(template)
    return [f.stem for f in files]


# ------------------------------------------------------------------
# Public helpers
# ------------------------------------------------------------------

def get_prompt(name: str) -> PromptTemplate:
    return PROMPT_REGISTRY.get(name)


def list_prompts() -> List[str]:
    return PROMPT_REGISTRY.available()
