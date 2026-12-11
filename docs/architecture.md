# stagekit architecture

stagekit runs an experiment as a pipeline of stages: a configuration names the stages and their dependencies, the executor checks every declared contract before the first stage runs, and each run leaves a directory that says what produced it. This page is the map: which package holds what, the path of one run, what a topic adds, and how one run's output becomes another run's input. Details live in the docstrings of the modules named here.

## Packages

| Path                                        | Holds                                                                                                                                                              |
|---------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `stagekit/config/`                          | `AppConfig` and its parts (`classes.py`), config-time validation (`validation.py`), the project root (`paths.py`)                                                  |
| `stagekit/run/`                             | composing a config (`utils.py`), topics (`topics.py`), experiment axes (`combinator.py`), the run directory (`manager.py`), pins (`pins.py`, `pin.py`)             |
| `stagekit/pipeline/`                        | the DAG executor (`executor.py`), preflight (`preflight.py`), the stage registry (`registry.py`), conformance checks (`conformance.py`)                            |
| `stagekit/stages/`                          | stage base classes (`base.py`), artifact schemas and typed readers, derived artifacts, the two core stages (`pairwise.py`), canonical record schema (`canonical/`) |
| `stagekit/models/`                          | the LLM call path with retry and cache (`base.py`, `llm_cache.py`), backends (`backends/`)                                                                         |
| `stagekit/prompts/`                         | prompt templates and their registry                                                                                                                                |
| `stagekit/parsers/`                         | answer parsers, their registry, answer repair (`repair.py`)                                                                                                        |
| `stagekit/analysis/`                        | the repro hash (`repro_hash.py`), the run index (`run_index.py`), table aggregation, Bradley-Terry                                                                 |
| `stagekit/data_loader/`, `stagekit/splits/` | dataset loading and split strategies; registries a topic fills                                                                                                     |
| `stagekit_casa/`                            | the CASA topic, shipped beside the framework (README, "Topics shipped with stagekit")                                                                              |

stagekit has no config directory, no experiment definitions and no runner script of its own. A project brings them: `config/config.yaml` at its root (or `STAGEKIT_PROJECT_ROOT`, `stagekit/config/paths.py`) and a script that composes a config and calls `run_pipeline`.

## The path of one run

1. **Compose.** `compose_app_config(overrides, config_dir=…)` (`stagekit/run/utils.py`) composes the root `config` with Hydra, loads the topics it names, converts the result to an `AppConfig` and validates it (`validate_app_config`): unknown stage types, undeclared `config_override` keys, each stage's own `check_stage_config`, and the pipeline checks a topic registered. With `config_dir`, that directory is searched first and the project's `config/` follows, so an experiment area can carry its own configs.
2. **Preflight (optional).** `preflight_pipeline(cfg)` (`stagekit/pipeline/preflight.py`) builds a real `PipelineExecutor` without running it and returns the errors and the DAG; nothing is written.
3. **Run.** `run_pipeline(cfg)` (`stagekit/main_pipeline.py`) creates the run directory, loads the data by `data.mode` (`dataset` through the registered loader, `file` verbatim JSON or JSONL, `none`), and hands over to the executor.
4. **Build-time checks.** `PipelineExecutor.__init__` resolves preloaded artifacts from their pins (hash and schema checked), then checks unique stage names, dependencies, cycles (topological order), that every required enrichment and artifact is provided by an earlier stage or a preload, that every artifact a stage names in config (`artifact_config_keys`) exists, and that declared prompts and parsers are registered.
5. **Stages.** In topological order the executor resolves the stage class, loads a model only for a stage that declares `requires_model`, calls `validate` and `run`, checks the returned artifacts against the stage's `artifact_schemas`, and merges them into the run's artifact dict.
6. **Model call.** An LLM stage sends tasks through `LLMBaseModel` (`stagekit/models/base.py`): cache lookup, backend call, parser. An answer that does not parse is asked again, up to `meta.max_retries` + 1 answers per call. A backend error (refused connection, time limit, server error) brought no answer and uses up none; it is retried with a growing wait, up to `meta.max_infrastructure_retries` times (unset: as often as `meta.max_retries`). The result says what each attempt brought and what became of the call (`LLMCallResult.attempt_outcomes`, `.outcome`; `stagekit/models/outcomes.py`): `unreadable`, `truncated` or `empty` when every allowed answer came and none was read, `lost` when backend errors are why answers are missing. An error of a type in `_FATAL_ERROR_TYPES` is not retried, and a parser called without a field it needs raises `ParserContractError`, which ends the batch.
7. **Record.** The run directory holds `config_used.yaml` (the config with the repro hash and the instrument snapshot), `environment.json`, `run_inputs.yaml`, `stage_outputs/<stage>/` with one file per artifact (`<stage>__dot__<field>.json`, or `.jsonl` for a field in `row_artifacts`), `llm_stats/<stage>.json`, `pipeline_status.json` (written for failed runs too), `pipeline_summary.json` and, when artifacts were preloaded, `preload_provenance.json`.

An experiment definition is a Cartesian product of axes (`models`, `data`, `pipelines`, `llm_tasks`, `prompt_nbrs`, `modes`, `variants`, `source_models`, `methods`); `generate_combos` (`stagekit/run/combinator.py`) yields one combination per run.

## Configuration

`AppConfig` (`stagekit/config/classes.py`) has `meta` (run identity, cache, workers, retries), `topics`, `model`, `llm_task` (template and parser names), `data`, `pipeline` (stages, preloads, derived artifacts) and `tracking`. A stage entry is a `PipelineStageConfig`: `name`, `stage_type` (defaults to the name), optional `model` and `llm_task`, `config_override` and `depends_on`. `config_override` lists only deviations from the defaults in the stage's code.

## Stages

A stage is a `PipelineStage` subclass (`stagekit/stages/base.py`) registered under a name. What the executor and a reader need to know is declared as class variables; the class docstring there is the reference. The ones a new stage usually sets:

- `requires_model`, `requires_data`
- `required_artifacts`, `provides_artifacts`, `required_enrichments`, `provides_enrichments`, `_upstream_field`
- `required_config`, `optional_config`: the only keys accepted in `config_override`, so a typo fails at config time
- `artifact_schemas`: one entry per provided artifact field
- `uses_prompts`, `uses_parsers`, and `prompt_config_keys`, `parser_config_keys`, `artifact_config_keys` for names that come from the config
- `publishes`: artifact fields another run may read through a pin

| Base class           | For                                                   | A subclass writes                                       |
|----------------------|-------------------------------------------------------|---------------------------------------------------------|
| `PipelineStage`      | anything without a model call                         | `run()`                                                 |
| `LLMBatchStage`      | one batched LLM call over records                     | `emit_results`, optionally the selection and task hooks |
| `LLMGenerateStage`   | one batched LLM call whose results become an artifact | `output_field`, `desc`, `format_result`                 |
| `LLMWorkflowStage`   | several LLM steps with data flowing between them      | `run()`, calling `run_llm_step` per step                |
| `CanonicalStageBase` | a stage that builds canonical records from raw data   | see `stagekit/stages/canonical/base.py`                 |

`LLMGenerateStage` extends `LLMBatchStage`; `LLMWorkflowStage` extends `PipelineStage` directly and refuses a template outside its declared ones at the step that would send it.

`run(model, data, ctx)` gets a `StageContext` (`cfg`, `artifacts`, `stage_cfg`, `stage_dir`) and returns a `StageResult` (`metrics`, `artifacts`, optional replacement `data`). Every artifact key is `"<stage name>.<field>"`, with the name taken from `ctx.stage_cfg.name`.

Rules a stage follows:

1. Everything that can be wrong is checked at the earliest layer that sees it: a value constraint in `check_stage_config` (extend `super()`'s list), a dependency in the declarations, the rest at run time. A failure is loud.
2. Artifacts describe themselves; a consumer does not re-derive meaning from names.
3. A skipped record is data: it goes into an artifact with a reason and into the metrics. A unit of which nothing survived raises.
4. Joins go through `join_by_id` with an explicit `on_missing`; prompts and parsers come from the registries, never from inline strings or files read in a stage.
5. A config field that cannot change the output stays out of the repro hash (`stagekit/analysis/repro_hash.py`); what a backend sends is declared in `BACKEND_CAPABILITIES` (`stagekit/models/backends/factory.py`).

The framework registers two stages itself, `pairwise_choice` and `bradley_terry` (`stagekit/stages/pairwise.py`), three parsers (`answer_text`, `ab_letter`, `ab_letter_required`; none repairs an answer), the model type `llm`, the split strategy `no_split`, and no prompt and no data loader.

## Topics

A topic is a module named in the config's `topics:` list. It carries `REGISTRATIONS`, a mapping from registry kind to `{name: module}`; loading the topic (`stagekit/run/topics.py`) adds those entries to the framework's registries, and a module is imported when one of its names is first used. The kinds are the keys of `REGISTRY_HOMES` there: stage, prompt, parser, data loader, split strategy, model, backend, derivation, artifact schema, pipeline check, run-name label.

A topic may also carry `REQUIRES` (topics loaded before it), `PUBLISHER_STAGE_TYPES` (its stages whose `publishes` may be pinned) and `BASELINE_PREDICTION_STAGES` (stage names whose `predictions` are pinned under `baseline.predictions`). A topic that cannot be imported, registers under an unknown kind, or maps a name already mapped elsewhere stops the load with its name in the message.

The framework never imports a topic (`tests/test_architecture.py`, and `tests/test_casa_topic.py` for `stagekit_casa`). What a topic registers must fit: `stagekit/pipeline/conformance.py` has `check_stage`, `check_prompt`, `check_parser`, `check_parser_cache_ids`, `check_prompt_parser_pair`, `check_artifact_schema` and `check_data_loader`, each returning its findings. A topic runs them over all its names in its own tests; `tests/test_casa_topic.py` does so for CASA.

Prompts from outside topic code: `register_prompt_dir(path, placeholder_style=…)` (`stagekit/prompts/registry.py`) registers every `<name>.txt` as prompt `<name>`, with `$name` (`"dollar"`) or `{name}` (`"format"`) placeholders as its required fields.

## Models, cache, backends

Seven backends are registered in `stagekit/models/backends/factory.py`: `openai`, `ollama`, `ollama_completion`, `vllm`, `claude_cli`, `codex_cli`, `labkit`. Which model fields a backend sends, and so which enter the repro hash and the cache key, is declared per backend in `BACKEND_CAPABILITIES`.

stagekit's cache holds parsed answers below `meta.cache_dir`. The key is made from backend, rendered prompt, model name, temperature (only when the backend sends it), parser id, prompt version and the backend's further parameters (`LLMCache.make_key`, `stagekit/models/llm_cache.py`). `meta.cache_mode` is `normal` or `replay`; in a replay every answer comes from the cache and a miss raises `CacheMiss`.

The `labkit` backend goes through labkit's cache of raw answers instead and must run with `meta.enable_cache=false`; a retry after a parse failure asks labkit for a further answer, and a batch sends one call at a time unless the caller names more where it binds the cache (`answers_through(cache, simultaneous_calls=N)`, `stagekit/models/backends/labkit_backend.py`).

## Run identity and pins

The repro hash (`v3-<sha256>`, `stagekit/analysis/repro_hash.py`) covers the configuration fields that can affect output and the instrument: the versions of the prompts and the ids of the parsers the pipeline's stages use. Runs are compared only through `RunIndex` (`stagekit/analysis/run_index.py`), which recomputes today's formula from each run's stored config.

A pin makes one run the input of other pipelines. `published/pins.yaml` in the project maps a coordinate to a run directory with its `run_id`, `repro_hash` and a SHA-256 per artifact; a consumer writes `preload_artifacts: {<artifact key>: pin:<coordinate>}`, and the executor reads the artifact from the pinned run and checks its hash. Nothing is copied. Pinning is a decision after a run:

```bash
python -m stagekit.run.pin <run_dir> <coordinate> [--note "why this run"]
python -m stagekit.run.pin --list
```

Which artifacts a run offers follows from the loaded topics' `PUBLISHER_STAGE_TYPES` and those stages' `publishes`. What a consumer computes from a pinned artifact is declared as `derived_artifacts` in its pipeline (`stagekit/stages/derived_artifacts.py`) and is that run's work, not the pin's.

## Checks in this repository

`dev/check` runs `ruff check`, `pyright` and `pytest tests/` and exits 0 only when all three pass; linked as `.git/hooks/pre-commit` it runs before every commit. A module that imports the package of an optional extra at the top is exempt from the import test while that extra is not installed (`NEEDS_EXTRA` in `tests/test_architecture.py`).
