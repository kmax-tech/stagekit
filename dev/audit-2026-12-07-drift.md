# Drift-Audit stagekit — Prosa gegen Code

Stand: HEAD `95fb1a3`, 2026-12-07. Nur gelesen, nichts geändert. Pfade relativ zu `/Users/max/projects/stagekit`; „FD" = `/Users/max/projects/fallacy-detection`.

## Verdikt

Der Code-nahe Text der letzten Wochen (README, `paths.py`, `topics.py`, `pins.py`-Kommentare zu den Themenlisten, `stagekit_casa/`) stimmt mit dem Code überein. Die Drift sitzt an drei Stellen: (1) Hinweise in Fehlermeldungen nennen ein Kommando und eine Testdatei, die nur in FD liegen; (2) rund 47 Verweise in Docstrings und Kommentaren zeigen auf Dateien, Klassen und Notizen, die bei der Abspaltung in FD blieben oder umbenannt wurden; (3) `.claude/commands/experiment.md` beschreibt in weiten Teilen noch FD (Verzeichnisbaum, Kommandos, Stufenlisten).

| Gruppe                                        | Befunde | Fundstellen |
|-----------------------------------------------|---------|-------------|
| (a) Drift mit Wirkung auf den Benutzer        | 8       | 8           |
| (b) veraltete Verweise in Docstring/Kommentar | 24      | 47          |
| (c) veraltete Architektur-Referenz            | 22      | ca. 60      |

## Vorab geklärte Kandidaten

- `PUBLISHER_STAGE_TYPES` / `BASELINE_PREDICTION_STAGES`: Kein Text behauptet mehr, die Konstanten stünden in `stagekit/run/pins.py`. Alle Nennungen (README.md:58, stagekit/run/pins.py:83, stagekit/run/pins.py:103, stagekit/run/topics.py:28-39, stagekit/stages/base.py:96, .claude/commands/experiment.md:183, NOTES.md:231, TODO.md:56-57) beschreiben sie richtig als Attribute des Themenmoduls; der Code liest sie so (stagekit/run/topics.py:142, stagekit/run/topics.py:152). Kein Befund.
- `tests/test_core_boundary.py`: existiert weder hier noch in FD (dort entfernt mit Commit `61866720`, „stagekit leaves"). Fünf Verweise insgesamt, zwei davon in Test-Docstrings: tests/test_architecture.py:4, tests/test_topics.py:85, stagekit/run/topics.py:53, stagekit/pipeline/conformance.py:7, .claude/commands/experiment.md:117.
- Suchprobe: Der Pfad-Extraktor (alle `*.py|md|yaml|json|…`-Nennungen, Existenz hier und in FD geprüft) fand den bekannten Fall `tests/test_core_boundary.py` an vier Stellen, die fünfte (nackter Dateiname in tests/test_topics.py:85) im zweiten Durchgang über nackte Dateinamen. Die Bezeichner-Suche (Namen in Backticks ohne Definition im Repo) fand den bekannten Fall `eval_predictions`.

## (a) Drift mit Wirkung auf den Benutzer — 8

1. stagekit/run/pins.py:399 — Fehlermeldung bei fehlendem Pin: „Pin one with: python -m scripts.pin <run_dir> {coordinate}" — stagekit hat kein Paket `scripts` und kein Kommandozeilen-Werkzeug (kein `__main__`, kein `argparse`, kein `[project.scripts]` in `stagekit/`, `stagekit_casa/`, pyproject.toml); `scripts/pin.py` liegt in FD. In einem Projekt, das nur stagekit und z. B. `stagekit_casa` hat, führt der Hinweis ins Leere. Vorhanden ist die Funktion `pin()` (stagekit/run/pins.py:555) und `list_pins()` (stagekit/run/pins.py:592). README.md:58 sagt „a project with this topic alone can pin them" — das geht nur über diese Funktionen.
2. stagekit/run/pins.py:440 — `remedy="Re-pin the run …: python -m scripts.pin <run_dir> <coordinate>"` — wie 1.
3. stagekit/run/pins.py:463 — Konfigurationsfehler „(pin a run: python -m scripts.pin <run_dir> {coordinate})" — wie 1.
4. stagekit/models/backends/vllm_backend.py:248 — Fehlermeldung des vLLM-Backends verweist auf „NOTES.md 2026-09-01 and tests/test_parser_trace_robustness.py" — die Notiz gibt es (NOTES.md:125), die Testdatei liegt nur in FD (`tests/test_parser_trace_robustness.py`).
5. pyproject.toml:29 — Kommentar zum Extra `labkit`: Die benutzte Schnittstelle (`llm.complete_response`, `llm_cache.Cache`) sei „on labkit main, in no release yet: install labkit editable until its next release" — die Bedingung ist eingetreten: `complete_response` steht in labkits Tag `v0.108.0` und allen späteren bis `v0.119.0` (`git grep "def complete_response" v0.119.0` → `labkit/run/llm.py:737`; `class Cache` → `labkit/run/llm_cache.py:242`).
6. pyproject.toml:33 — `labkit = ["labkit>=0.107.0"]` — die Untergrenze lässt 0.107.0 zu, das `complete_response` nicht hat (`git grep -c "def complete_response" v0.107.0 -- labkit` leer; erster Tag mit dem Commit: `v0.108.0`). Der Aufruf steht in stagekit/models/backends/labkit_backend.py:3.
7. TODO.md:35 — „Braucht labkits Zweig `answer-redraw` …, der noch nicht in `main` ist: Bis dahin lehnt das Backend einen weiteren Versuch laut ab" — labkits `main` (`v0.119.0-26-g7fd20bf6`) hat `redraw: int = 0` in `Cache.complete` (`/Users/max/projects/labkit/labkit/run/llm_cache.py:319`, Commit `017fc3de`, in `main` und `answer-redraw` enthalten). Es stimmt weiter: kein Release nach 0.119.0 trägt es (pyproject.toml:32, stagekit/models/backends/labkit_backend.py:23). Ob pyright den Parameter noch meldet, habe ich nicht laufen lassen.
8. docs/coding-style.md:1 — Kopf „vendored: coding-style.md @ 09d16fa02fda (master: ~/.claude/resources)" — die Kennung ist der SHA-256 des eigenen Rumpfs und stimmt (nachgerechnet: `09d16fa02fda`); der Master (`/Users/max/projects/dotfiles/claude/.claude/resources/coding-style.md`) hat inzwischen `7276b9df0647`. Die Kopie ist also hinter dem Master: Sie hat keine `CODE-nnn`-Kennungen (0 Treffer für `CODE-0`), der Master nummeriert so (`## CODE-001 · Fail loud`) und hat CODE-003 „einmal rot" und CODE-019 dazu. Regelverweise wie „CODE-011" lassen sich in der Repo-Kopie nicht auflösen.

## (b) Veraltete Verweise in Docstrings und Kommentaren — 24 Befunde, 47 Stellen

Verweise auf Tests, die es hier nicht gibt

1. stagekit/run/topics.py:53 — „Every LazyRegistry of the framework is here (tests/test_core_boundary.py)" — Datei in keinem der beiden Repos; hier prüft kein Test, dass jede `LazyRegistry` in `REGISTRY_HOMES` steht (tests/test_architecture.py:61 prüft nur, dass die Karten ausschließlich `stagekit.`-Module nennen; tests/test_topics.py:84 nur, dass die Einträge auflösen).
2. stagekit/pipeline/conformance.py:6 — Registrierungen der Arten derivation, pipeline check, run-name label seien „held only by the map-completeness test in tests/test_core_boundary.py" — wie 1; einen solchen Test gibt es hier nicht.
3. stagekit/pipeline/conformance.py:11 — „A topic runs them … in its tests (here: tests/test_conformance.py)" — die Datei liegt in FD; hier laufen die Prüfungen über das CASA-Thema in tests/test_casa_topic.py:102-148.
4. tests/test_topics.py:85 — „the probe in test_core_boundary.py checks that no LazyRegistry is missing from it" — wie 1; die Probe existiert nicht.
5. tests/test_architecture.py:4 und tests/test_architecture.py:29 — Zeile 4 ist als Geschichte richtig („there, 2026-11-03"), die Datei ist aber auch in FD gelöscht. Zeile 29: „Imports of `src` (where topics live)" — ein Thema liegt jetzt auch in `stagekit_casa`; dessen Importverbot prüft tests/test_casa_topic.py:91, nicht diese Funktion (sie sucht nur `src`, tests/test_architecture.py:37).
6. stagekit/models/backends/vllm_backend.py:13 — „measured in tests/test_parser_trace_robustness.py" — nur in FD.
7. tests/test_ollama_completion_backend.py:154 — „same harness as tests/test_run_index.py::TestModelUsageDigest" — `tests/test_run_index.py` nur in FD.
8. tests/test_failed_run_ledger.py:3 und tests/test_llm_diagnostics_persistence.py:3 — „docs/audit-2026-09-02.md" — nur in FD (`docs/audit-2026-09-02.md`); ebenso NOTES.md:178.

Verweise auf Kommandos, Skripte und Dokumente aus FD

9. stagekit/run/pins.py:12 und stagekit/run/pins.py:424 — Docstrings nennen `python -m scripts.pin` bzw. `python -m scripts.pin --list` — in FD, siehe (a) 1.
10. stagekit/run/pins.py:17 und stagekit/run/pins.py:344 — „docs/published-pins-statt-kopien.md" — nur in FD.
11. stagekit/stages/base.py:97 — „the filename is the artifact's name in a `pin --list`/copy" — ein Kopieren von Pins ist nicht gebaut (NOTES.md:235: „Not built: `pin --copy`"), `pin --list` ist FDs Kommando.
12. stagekit/models/llm_cache.py:22 und stagekit/models/llm_cache.py:451 — „scripts/merge_caches.py merges exactly these sections" — das Skript liegt in FD, ohne dass es dasteht.
13. stagekit/pipeline/preflight.py:9, stagekit/main_pipeline.py:53, stagekit/config/classes.py:203, stagekit/run/utils.py:53, stagekit/run/utils.py:72, stagekit/run/utils.py:111 — „Used by `run_experiment --dry-run`", „set by the experiment runner", „Every runner (experiment, baseline, dataset build, story generation, debug, refinement)" — stagekit hat keinen Runner; gemeint ist FDs `scripts/run_experiment.py` und dessen Geschwister.

Umbenannte Dateien im eigenen Repo

14. stagekit/data_loader/__init__.py:2 — „LOADER_MODULE_MAP in data_loader_registry.py" — die Karte steht in stagekit/data_loader/registry.py:12.
15. stagekit/prompts/__init__.py:2 — „PROMPT_MODULE_MAP in prompt_registry.py" — stagekit/prompts/registry.py:9.
16. stagekit/stages/artifact_readers.py:18 — „`validate_kfold_assignment` in split_config.py" — stagekit/splits/config.py:117.

Klassen, Funktionen und Stufen, die in FD liegen

17. stagekit/stages/base.py:16, stagekit/stages/base.py:316, stagekit/stages/base.py:570 — `mark_needs_enrichment`, `llm_enrich`, `LLMEnrichStage` als wären sie hier — `LLMEnrichStage` steht in FD `src/stages/llm/enrich.py`; in stagekit/stages/base.py gibt es nur `LLMBatchStage`, `LLMGenerateStage`, `LLMWorkflowStage`.
18. stagekit/stages/derived_artifacts.py:16, stagekit/splits/config.py:103, stagekit/splits/config.py:104 — „One function, two call sites: … and `load_mode_artifacts`", „Written by `kfold_split` stage", „Consumed by `resolve_folds()` in classify stages" — `load_mode_artifacts` (FD `src/stages/classify/feature_utils.py`), `kfold_split` und `resolve_folds` (FD `src/stages/classify/`) liegen nicht hier.
19. stagekit_casa/score.py:15, stagekit_casa/score.py:246, stagekit/stages/artifact_readers.py:58, stagekit/stages/artifact_readers.py:92, stagekit/stages/artifact_schemas.py:358, stagekit/pipeline/executor.py:521 — `eval_predictions` als Abnehmer bzw. Erzeuger („feeds eval_predictions", „Single-run scores artifact (eval_predictions …)") — die Stufe ist in FD registriert (`src/stages/classify/eval_predictions.py`), hier in keinem Paket. Für `stagekit_casa` heißt das: Ein Projekt mit diesem Thema allein hat keinen Abnehmer für `casa_score.predictions`.

Aussagen, die der Code nicht mehr deckt

20. stagekit/config/classes.py:12 — „No default: the topic's config.yaml sets it (validation refuses "")" — die Prüfung lehnt ein leeres `data.data_loader` nur im Modus `dataset` ab (stagekit/config/validation.py:169-171) und sonst nur, wo die Konfiguration darauf verweist (stagekit/config/validation.py:163-166); TODO.md:13 hält die Änderung fest.
21. stagekit/config/classes.py:41 — `backend: str = ""  # ollama | openai | vllm | claude_cli | codex_cli` — die Karte hat sieben Namen, es fehlen `ollama_completion` und `labkit` (stagekit/models/backends/factory.py:6-14).

Verweise auf Notizen und den Plan

22. stagekit/analysis/repro_hash.py:137 — „(NOTES.md 2026-09-24)" — NOTES.md hat keinen Eintrag dieses Datums (Überschriften: 2026-09-15, dann 2026-10-08); FDs vier Einträge vom 2026-09-24 handeln vom Turnier-Piloten.
23. stagekit_casa/__init__.py:24 — „Why the port looks the way it does: NOTES.md, "CASA subsystem"" — die Überschrift „CASA subsystem" steht in FD (`NOTES.md:577`, 2026-09-21); hier heißt der Eintrag „2026-12-07 — CASA is a topic shipped beside the framework…" (NOTES.md:279). README.md:56 verweist richtig auf „NOTES.md, 2026-12-07".
24. README.md:7, stagekit/analysis/repro_hash.py:15, tests/test_labkit_backend.py:5 — „(plan, step 6)", „stagekit plan, step 0", „step 4b of the stagekit plan" — im Repo liegt kein Plan (kein `PLAN-*.md`, TODO-Commit `d9683e7`: „Plan removed"); gemeint ist `/Users/max/projects/labkit/docs/notes/2026-11-03-stagekit-plan.md`, was keine der drei Stellen sagt. Zu README.md:7 („provisional (0.x) until a second topic runs on it unchanged"): Schritt 6 des Plans heißt „counterfactual-worlds as the second case"; ob er als bestanden gilt, steht in diesem Repo nicht. Seit dem Satz liefen zwei weitere Themen auf stagekit (argmining27 `cross_rating_topic`, TODO.md:7; `stagekit_casa`). Entscheidung des Autors, kein belegter Widerspruch.

Dazu in NOTES.md, datierte Einträge, deren Stand nicht mehr gilt (in Befund 24 der Tabelle nicht mitgezählt): NOTES.md:47 („`src/` stays strict … otherwise `src.*` imports stop resolving" — pyrightconfig.json:2 nennt `stagekit`, `stagekit_casa`, `tests`); NOTES.md:187 und NOTES.md:189 („why five backends", „Five implementations register via `@register_backend`" — sieben Namen in stagekit/models/backends/factory.py:6-14, die Tabelle kennt `ollama_completion` und `labkit` nicht).

## (c) Veraltete Architektur-Referenz `.claude/commands/experiment.md` — 22 Befunde

Die Datei ist als Skill „experiment: Fallacy-Detection Experiment Framework" eingebunden und README.md:9 nennt sie „Architecture reference". Sie wurde nach der Abspaltung nur punktuell nachgezogen (`stagekit/…`-Pfade bei Config, Registries, Pins, Konformität, Kern-Stufen).

1. .claude/commands/experiment.md:1 und :3 — Titel „Fallacy-Detection Experiment Framework", „framework for fallacy detection" — das Repo ist stagekit, ohne Thema.
2. .claude/commands/experiment.md:15, :458, :466, :469, :472, :475, :479, :482, :534, :541, :578 — Kommandos `python -m scripts.pin`, `scripts.run_experiment`, `scripts.build_dataset` — alle in FD (`scripts/`), hier kein Paket `scripts`.
3. .claude/commands/experiment.md:15 — „Design: `docs/published-pins-statt-kopien.md`" — nur in FD.
4. .claude/commands/experiment.md:22-58 — Verzeichnisbaum `config/`, `src/`, `scripts/`, `extensions/` — keines davon existiert hier; `src/<x>` ist hier `stagekit/<x>`, `stages/derive` und `stages/preprocessing` gibt es nicht (nur `stagekit/stages/canonical/` und fünf Module), `config/pipeline/casa/` liegt in FD.
5. .claude/commands/experiment.md:60 — „`run_experiment.py` is the only runner" — in FD.
6. .claude/commands/experiment.md:14 — „NOTES.md 2026-09-24" — kein solcher Eintrag, siehe (b) 22.
7. .claude/commands/experiment.md:70 — `backend (openai|ollama|claude_cli|codex_cli)` — vier von sieben (stagekit/models/backends/factory.py:6-14); ebenso :43 „OpenAI, Ollama, claude/codex CLI".
8. .claude/commands/experiment.md:76 — `training: TrainingConfig # batch_size, epochs, lr` — `AppConfig` hat kein Feld `training`, eine Klasse `TrainingConfig` gibt es weder hier noch in FD (stagekit/config/classes.py:247-265).
9. .claude/commands/experiment.md:101, :113, :129, :490 — `src/fallacy_topic.py` — in FD; hier ist das einzige Themenmodul stagekit_casa/__init__.py:30.
10. .claude/commands/experiment.md:105-112 — Unterpakete `src/stages/{canonical,derive,classify,llm,preprocessing}`, `variant_mapping.py`, `kfold_utils`, `feature_utils` — FD.
11. .claude/commands/experiment.md:117-119 — „the list `CORE` in `tests/test_core_boundary.py`, the part that leaves this repo as stagekit" — die Datei gibt es nirgends, der Kern hat das Repo verlassen; hier hält tests/test_architecture.py:41 die Grenze.
12. .claude/commands/experiment.md:150-151 — „Both are calls for a caller outside the repo (step 4a); nothing in the repo passes `config_dir` yet" — tests/test_area_config.py:59 übergibt `config_dir`; README.md:7 beschreibt den Fall als normalen Weg.
13. .claude/commands/experiment.md:48, :147-149, :491 — Vorlagen nur mit `$placeholder` — `register_prompt_dir` kennt seit `432bd73` auch `placeholder_style="format"` (stagekit/prompts/registry.py:28-35).
14. .claude/commands/experiment.md:161-163 — „`tests/test_conformance.py` runs them over every registration of the fallacy topic" — in FD; hier tests/test_casa_topic.py:102-148 für das CASA-Thema.
15. .claude/commands/experiment.md:199 — „Do NOT edit `config_validation.py`" — die Datei heißt stagekit/config/validation.py; `config_validation.py` gibt es in keinem der beiden Repos.
16. .claude/commands/experiment.md:206-208, :225, :228-230, :245 — Vorbilder und Hilfen `hungarian_compute`, `_check_variant_subset` in `stages/llm/counterfactual.py`, `_build_feature_matrix`, `classify.kfold_utils`, `classify.feature_utils`, `argument_text`, `test_llm_workflow_stage` — alle in FD; hier vorhanden sind nur `join_by_id` (stagekit/stages/base.py) und `verify_recorded_hashes`.
17. .claude/commands/experiment.md:295, :297, :298 — Basisklassen `LLMEnrichStage`, `KFoldClassifierStage`, `TorchBertKFoldStage` — in FD (`src/stages/llm/enrich.py`, `src/stages/classify/base.py`); hier: `PipelineStage`, `LLMBatchStage`, `LLMGenerateStage`, `LLMWorkflowStage`, `CanonicalStageBase`.
18. .claude/commands/experiment.md:301 — „All LLM bases share one core (`LLMBatchStage`)" — `LLMWorkflowStage` erbt von `PipelineStage`, nicht von `LLMBatchStage` (stagekit/stages/base.py:741).
19. .claude/commands/experiment.md:329-330 — Kern-Parser „`ab_letter` …, `answer_text` … Neither repairs an answer" — es sind drei: `ab_letter_required` fehlt (stagekit/parsers/registry.py:8-12, stagekit/parsers/answers.py:68).
20. .claude/commands/experiment.md:332-376 — Stufenlisten (Canonical loaders, Derive operators, LLM stages, Compute, Classification, Utility) — außer `pairwise_choice` und `bradley_terry` (stagekit/pipeline/registry.py:26-29) ist keine dieser Stufen hier registriert; Stichprobe von 14 Namen (`fallacies_canonical`, `drop_empty`, `llm_enrich`, `eval_predictions`, `svm_clf`, `kfold_split`, …): 0 hier, 12 in FD. Die vier CASA-Stufen stehen unter den FD-Kategorien, liegen aber in `stagekit_casa`; `casa_given_claims` (stagekit_casa/claims.py:192) fehlt. :362 „`eval_predictions` (the ONLY scoring stage)" gilt für FD.
21. .claude/commands/experiment.md:497 — „LLM cache key = (prompt text, model, temperature, parser class, template hash)" — der Schlüssel nimmt auch `backend` und `backend_params` (stagekit/models/llm_cache.py:153-162; NOTES.md:203 „Backend = cache partition").
22. .claude/commands/experiment.md:506-508 — Backend `labkit`: „`meta.max_retries=0` (a retry would read the same stored answer)" — seit 7.12. fragt ein Wiederholversuch labkit nach einer weiteren Antwort (`redraw`), mit labkit bis 0.119.0 wird er als `BackendContractError` abgelehnt (stagekit/models/backends/labkit_backend.py:17-26, :140-144). Dazu :564-574 („When the User Asks You To…"): `src/stages/canonical/`, `src/prompts/catalog.py`, `extensions/prompt_refinement/`, `config/model/*.yaml` — FD; und :570 „parser in `stagekit/parsers/registry.py`" — diese Karte hält nur die Parser des Kerns (stagekit/parsers/registry.py:6-7), ein Themen-Parser gehört in `REGISTRATIONS["parser"]` des Themas.

## Geprüft und in Ordnung

- README.md:11-13 (Install, Extras `bert`, `tracking` vorhanden; pyproject.toml:26-44), README.md:20-58 (CASA: Stufen, Konfigurationsschlüssel, Artefaktnamen und Felder gegen stagekit_casa/claims.py:233-234, stagekit_casa/estimate.py:35-38, stagekit_casa/score.py:250-254, stagekit_casa/schemas.py:47-48, stagekit_casa/__init__.py:28).
- pyproject.toml:12 (Untergrenzen = FD `requirements-lock.txt`, zehn von zehn Paketen gleich), pyproject.toml:34-44 (`negate==1.1.6`, `en_core_web_md` 3.8.0 wie in FDs Lock), pyproject.toml:46-47 (tests/test_casa_topic.py:91).
- pyrightconfig.json: `include` nennt beide Pakete und `tests`; `../labkit` existiert.
- TODO.md:51 („pyproject.toml steht noch auf 0.1.0" — pyproject.toml:7; einziger Tag `v0.1.0`).
- NOTES-Verweise mit Datum im Code: sieben von acht lösen auf (2026-07-04, 2026-09-01 ×3, 2026-09-15, 2026-10-08, 2026-11-04); der achte ist (b) 22.
- `.claude/commands/experiment.md`: `PipelineStageConfig` (:80-93), Stufenvertrag (:259-283), `StageContext`/`StageResult` (:305-310), Konformitätsprüfungen (:155-160), `REGISTRY_HOMES` (:139), Hash-Form `v3-<sha256>` (:14), `pairwise_choice`/`bradley_terry` mit Pflichtschlüsseln (:323-328), Cache-Modi (:499-503) stimmen mit dem Code überein.

## Nicht geprüft

- README.md:20 `pip install stagekit[casa]`: Ob eine Distribution `stagekit` ohne Checkout auflösbar ist, habe ich nicht geprüft (kein Netzzugriff benutzt). TODO.md:51 spricht von einem Pin per Git-Tag.
- Die datierten NOTES-Einträge vor dem 2026-11-03 beschreiben FD-Stand (Stufen, Skripte, `published/`); ich habe sie als Geschichte gelesen und nur Pfade und Zählungen geprüft, nicht jeden Satz.
- pyright und die Tests habe ich nicht laufen lassen.
