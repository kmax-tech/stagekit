# stagekit/models/llm_model.py


from stagekit.config.paths import project_path
from stagekit.models.base import LLMBaseModel
from stagekit.models.registry import register_model
from stagekit.parsers.registry import get_parser
from stagekit.prompts.registry import get_prompt
from stagekit.models.llm_cache import LLMCache


@register_model("llm")
class GenericLLMModel(LLMBaseModel):
    """
    Generic, task-driven LLM model.
    Fully defined by:
      - ModelConfig (backend + model_name + temperature)
      - LLMConfig (template, parser)
      - MetaConfig (cache, retries, workers)
    """

    def __init__(self, model_cfg, llm_task_cfg, meta_cfg):
        super().__init__(model_cfg, llm_task_cfg, meta_cfg)

        # -----------------------------
        # Resolve parser + template (only when llm_task is provided;
        # stages with manages_own_prompts set these themselves)
        # -----------------------------
        if llm_task_cfg is not None:
            self.parser = get_parser(llm_task_cfg.parser)
            self.template = get_prompt(llm_task_cfg.template)
        else:
            self.parser = None
            self.template = None

        # -----------------------------
        # Cache — independent of llm_task
        # -----------------------------
        # stagekit's cache of parsed answers, not labkit's cache of raw
        # answers: on the labkit backend the latter holds every answer and
        # the former would be a second store a corrected parser never reaches.
        if meta_cfg and meta_cfg.enable_cache and model_cfg.backend == "labkit":
            raise ValueError(
                "model.backend 'labkit' answers through labkit's cache of raw answers; "
                "stagekit's cache of parsed answers would be a second store — "
                "set meta.enable_cache=false"
            )
        if meta_cfg and meta_cfg.enable_cache:
            self.cache = LLMCache.get(project_path(meta_cfg.cache_dir))
        else:
            self.cache = None
