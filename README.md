# stagekit

A framework for running experiments as configured pipeline stages, reproducible by hash: pipeline stages and their DAG executor, registries a topic adds to (`stagekit/run/topics.py`), parsing, the repro hash, the run index and pins.

It was split off from fallacy-detection on 2026-11-03, its first topic. This repository starts with one commit; the history up to the split stays in fallacy-detection, where the core left in the commit "stagekit leaves: the core is removed here and installed editable" of that day.

A project using stagekit has `config/config.yaml` (it names its topics) and runs from its root, or sets `STAGEKIT_PROJECT_ROOT` (`stagekit/config/paths.py`). An experiment area that composes its own config directory (`compose_app_config(config_dir=…)`) sets the variable and needs no `config/config.yaml` at the root. The interface is provisional (0.x) until a second topic runs on it unchanged (the stagekit plan in labkit, `docs/notes/2026-11-03-stagekit-plan.md`, step 6).

Architecture: `docs/architecture.md`. Code style: `docs/coding-style.md`. Why hard problems were solved as they were: `NOTES.md`.

```bash
pip install -e .            # or -e .[bert,tracking]
dev/check                    # style (ruff), types (pyright), tests; exit 0 only when all pass
ln -s ../../dev/check .git/hooks/pre-commit   # once per clone: run it before every commit
```

## Topics shipped with stagekit

### CASA (`stagekit_casa`): argument sufficiency as a baseline

CASA (Liu, Feng & Chang, NAACL 2024) scores how far an argument's premises suffice for its conclusion: per premise it samples contexts in which neither premise nor conclusion holds, revises each to contain the premise, and lets an NLI model say whether the conclusion follows. `pip install stagekit[casa]` installs what it needs (the rule-based negator `negate` with its spaCy model, torch and transformers for `facebook/bart-large-mnli`); a project loads it with `topics: [stagekit_casa]`. The framework never imports the package.

| Stage                | What it does                                                         | Model calls                  |
|----------------------|----------------------------------------------------------------------|------------------------------|
| `casa_claim_extract` | splits the text at punctuation, the model picks the conclusion       | 1 per argument               |
| `casa_given_claims`  | takes premises and conclusion from fields of the record instead      | none                         |
| `casa_intervene`     | negates, samples `n_contexts` contexts per premise, revises each     | 1 + `n_contexts` per premise |
| `casa_estimate`      | NLI(revised context → conclusion)                                    | none (NLI model)             |
| `casa_score`         | per argument `ps_mean` (mean entailment probability) and CASA's vote | none                         |

The two claim stages write the same `claims` artifact; a pipeline names one of them. With the argument's parts in the data (`premises`: list of strings, `claim`: string):

```yaml
stages:
  - name: casa_given_claims
    config_override:
      premises_field: premises
      conclusion_field: claim
      given_context_field: background   # optional

  - name: casa_intervene
    depends_on: [casa_given_claims]

  - name: casa_estimate
    depends_on: [casa_intervene]
    config_override:
      units_artifact: casa_intervene.units

  - name: casa_score
    depends_on: [casa_given_claims, casa_intervene, casa_estimate]
    config_override:
      claims_artifact: casa_given_claims.claims
      units_artifact: casa_intervene.units
      scores_artifact: casa_estimate.unit_scores
```

`casa_score.casa_scores` carries per argument `ps_mean`, `ps_min`, the verdict `pred_vote` (`sufficient` / `insufficient`, CASA's majority over the NLI labels; `premise_rule` says how several premises combine) and the count of scored premises; `casa_score.predictions` carries the verdict as `fallacy_status`. A threshold on `ps_mean` can be fitted afterwards without a new run. An argument with a premise that kept no context (negation failed, nothing sampled) gets no verdict and stands in `casa_score.skipped` (`missing_premise: skip_item`, the default; `score_rest` scores it on the remaining premises, as the released code does); an NLI model whose labels are not named `entailment` and `contradiction` stops the run. `given_context_field` names a text that holds in the situation without being a premise (a background sentence): `casa_intervene` asks for it in every sampled context, before the other premises, the way CASA's prompt for arguments with several premises asks for those; it is neither negated nor revised in, and an empty string means the record has none. `casa_given_claims`, the given context and a chat backend are all deviations from the published method (it segments the text itself and sends the prompts as raw completions); why the port looks the way it does: `NOTES.md`, 2026-12-07.

The rule-based negator sometimes makes up a word ("You said you didn't want to miss it" becomes "You saided you didwant to miss it."). `casa_intervene` uses such a negation as it comes, as the published method does, and records it: the metrics `negation_flagged_stages` and `negation_flagged_conclusions` count the premises and conclusions concerned, and the artifact `casa_intervene.flagged_negations` holds each sentence beside its negation. The negator's own warning about a sentence ("Sentence not supported. Output might be arbitrary.") is recorded the same way: `negation_warned_stages` and `negation_warned_conclusions`, and `negator_warned` in the artifact. Neither check finds a negation of real words with the wrong meaning. A sampling answer without a context is a skip that carries the server's `finish_reason` (`length`: the token budget ended, for a reasoning model possibly inside its trace).

A chat model answers the same prompts with a Markdown heading, remarks after the text, or a refusal, and the two parsers of the published method read those as contexts and as text. For such a model `casa_intervene` takes two further parsers:

```yaml
  - name: casa_intervene
    depends_on: [casa_given_claims]
    config_override:
      context_parser: casa_context_lines_chat
      revision_parser: casa_revision_chat
```

`casa_context_lines_chat` drops headings, rules, introducing lines and what follows a closing rule. `casa_revision_chat` removes only frame it recognises (the heading "Revised Text", remarks such as "**Note:** …" at the end); a refusal, or an answer with any other frame, is a skip with its reason in `casa_intervene.skipped` (`revision_refusal`, `revision_unrecognized_frame`, `revision_empty`) and never reaches the NLI model. The premise is then scored on the units that remain. When an answer offers several versions of the revision ("**Option 1 (Subtle):** …, **Option 2 …**", or two texts with "**OR**" between them), the first is the revision: the choice goes by position, the unit carries `first_of_several` and the metric `revisions_first_of_several` counts them; an answer whose first version is not one paragraph stays a skip. The rules were read off answers of claude-haiku-4-5 (`tests/fixtures/casa/chat-answers-claude-haiku-4-5.jsonl`); answers of another model have to be read before its numbers are used. This is one more deviation from the published method: the prompts are unchanged, how an answer is read is not.

A run is pinned with `python -m stagekit.run.pin <run_dir> <coordinate>` and the pins are listed with `--list`; the command loads the topics the project's config names. A topic says which of its stages write artifacts another run may read through a pin (`PUBLISHER_STAGE_TYPES` on the topic module; for CASA `casa_intervene` and `casa_score`), so a project with this topic alone can pin them. A topic with baseline stages names them the same way (`BASELINE_PREDICTION_STAGES`): whichever of them ran, its predictions are pinned under the one key `baseline.predictions`. CASA names none.

### The query chain of Jeong et al. (`stagekit_jeong`): a three-call baseline, binary

Jeong, Jang & Park (Findings of NAACL 2025) let the model first write a text about the argument, then turn that text into one question, then classify the argument by the question. The topic has two of the paper's three variants: `cg` (the text is a counterargument) and `ex` (an explanation). It needs no extra: `pip install stagekit`, and `topics: [stagekit_jeong]` in the project's config.

| Stage            | What it does                                                        | Model calls    |
|------------------|---------------------------------------------------------------------|----------------|
| `jeong_augment`  | step 1: the counterargument to, or the explanation of, the argument | 1 per argument |
| `jeong_query`    | step 2: one question made from that text                            | 1 per argument |
| `jeong_classify` | step 3: `fallacy` or `non-fallacy`, by the question                 | 1 per argument |

```yaml
name: jeong-cg
stages:
  - name: jeong_augment
    config_override:
      variant: cg                    # or ex; the same in jeong_query
      premises_field: premises       # a list of strings
      claim_field: claim
      background_field: background   # optional; stands before the premises
  - name: jeong_query
    depends_on: [jeong_augment]
    config_override:
      variant: cg
  - name: jeong_classify
    depends_on: [jeong_query]
```

`jeong_classify` writes a `predictions` artifact (`{"id", "type": {"fallacy_status": …}}`). An argument whose call failed or whose answer could not be read is in the stage's `skipped` artifact with the reason and has no prediction.

**Deviations from the paper**, the same for both variants (`stagekit_jeong/prompts.py` quotes the source): the sentence "The text contains one of the following logical fallacies" is left out, because here that is what is to be decided; the label is `fallacy` / `non-fallacy` instead of a fallacy type; one argument per call, given as claim and premises, with a record's background before the premises; answers come as JSON. The goal variant and the paper's ranking of the three variants by confidence are not built. The paper's numbers are therefore no reference for this chain.

Not run with a model yet (2026-12-08).
