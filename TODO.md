# TODO — stagekit

Stand: 2026-12-07. Offene Arbeit; ein Punkt wird erst durch einen ausdrücklichen Auftrag zu Bauarbeit.

## Funde der Probe unter labkit vom 29.11.

Grundlage: labkit-Notiz `/Users/max/projects/labkit/docs/notes/2026-11-29-stagekit-trial.md` (mit Arbeitsbericht daneben). argmining27s Experiment 14 — 6144 Paarbewertungen fester Szenarien durch `gpt-oss-vllm`, übernommener Lauf `2026-11-25T20-06-49_b8ea` — wurde mit stagekit `v0.1.0` als eigener Bereich nachgebaut: Worktree `/Users/max/projects/argmining27-stagekit`, Zweig `stagekit-trial` (lokal), Bereich `experiments/16-stagekit-cross-rating-replay/`, Topic `cross_rating_topic/` (eine Stufe, ein Parser), Modell über das `labkit`-Backend. Ohne Modellaufruf: Die aufgezeichneten Antworten lagen als labkit-Stand-ins im Cache, der Lauf las sie im Replay. Antwortender Lauf `2026-11-29T20-44-08_f155`: 0 von 768 Kennzahlen und 0 von 6144 Zeilen weichen vom Original ab, alle Prompts beim ersten Versuch byte-gleich. Für den Teil, den stagekit ersetzt, war der eigene Code eher länger als im Original (rund 300 gegen 100 Zeilen, verteilt auf sieben Dateien).

### Nötig für echte Messungen — erledigt am 29.11.

1. ~~`labkit`-Backend sendet kein `max_tokens`~~ — sendet `model.max_tokens` jetzt, gecacht und ungecacht (`9ae1e3b`). Ist kein Wert gesetzt, sendet stagekit weiterhin keinen, und labkit nimmt 512; gespeicherte `labkit`-Läufe behalten ihren Hash.
2. ~~`str.format`-Platzhalter~~ — `register_prompt_dir(dir, placeholder_style="format")` bzw. `PromptTemplate(placeholder_style="format")` (`432bd73`). Experiment 14s PROMPT_L/PROMPT_G wörtlich so registriert bauen alle 6144 Prompts byte-gleich nach.
3. ~~Projektmarker und ungelesene Pflichtfelder~~ — ein gesetztes `STAGEKIT_PROJECT_ROOT` braucht keine `config/config.yaml`; `data.data_loader` nur im Modus `dataset` Pflicht, beide Felder sonst nur, wo die Konfiguration `${…}` auf sie verweist (`80cad1f`).

Nachzuziehen außerhalb von stagekit, eigener Auftrag (LAB-098):

- argmining27, Bereich 16 (Zweig `stagekit-trial`): Markerdatei `config/config.yaml` im Wurzelverzeichnis, die beiden `unused`-Zeilen und die `$`-Fassungen unter `prompts/` können weg (Vorlagen dann im Stil `format`); für einen echten Lauf `model.max_tokens: 4096` setzen — die Stand-ins sind dann unter diesem Cap zu speichern, sonst findet der Replay sie nicht.
- ~~labkit `docs/stagekit-areas.md` sagt „no `max_tokens` argument“ für Stand-ins~~ — berichtigt am 7.12. im labkit-Zweig `answer-redraw`, zusammen mit dem Absatz, der dem Backend noch das Senden der Token-Grenze absprach.
- Kommentare, die die Pflicht beider Felder behaupten: `config/config.yaml` in fallacy-detection (Wurzel, Bereiche 01–03), twostage-argument-demo und argmining27 Bereich 16 (Verweis `FIELDS_THE_TOPIC_SETS` bleibt gültig, der Satz „refuses an empty value“ gilt nur noch eingeschränkt).

### Damit es sich gegenüber Skripten lohnt — erledigt am 30.11.

4. ~~Paarvergleich und Rangmodell im Kern~~ — Kern-Stufen `pairwise_choice` und `bradley_terry`, Kern-Parser `ab_letter` und `answer_text` (`b6cfbeb`, `65536fe`). Experiment 14 nur mit Kern-Stufen nachgebaut, ohne eigenes Topic: 6144 Zeilen, keine weicht in Antwort, Kennung oder Prompt-Fingerabdruck ab (Kopie im Scratchpad, `c9bee9c`).
5. ~~Zeilenausgabe~~ — eine Stufe nennt ihre Zeilen-Artefakte (`row_artifacts`), die als JSONL geschrieben und so auch wieder gelesen werden, auch über Pins (`314cebc`). Der Nachbau legt die Zeilen einmal ab: 2,6 MB statt 3,6 MB unter `stagekit/`. Die Zeilendatei selbst ist mit 2,4 MB größer als das alte Antwortdokument (1,6 MB), weil jede Zeile den vollen SHA-256 und die gewählte Option trägt.
6. ~~Zwei Caches, ein Wort~~ — stagekits Cache geparster Antworten wird mit dem Backend `labkit` abgelehnt, das Laufprotokoll nennt beide Caches (`ccbcd7b`); eine Stufe kann Vorlagen und Parser über ihre Konfiguration benennen (`prompt_config_keys`, `parser_config_keys`, `2a59a0c`).

Nachzuziehen außerhalb von stagekit, eigener Auftrag (LAB-098):

- fallacy-detection: Turnier (`src/stages/llm/tournament.py`) und `bt_score` auf `stagekit.analysis.bradley_terry` umstellen — eine Heimat für das Rangmodell; die Kern-Fassung rechnet auf 200 Zufallstabellen identisch.
- argmining27 Bereich 16: eigene Stufe `cross_rate` durch `pairwise_choice` ersetzen (Optionskennungen getrennt je Seite, z. B. `c1`/`n1`, sonst fällt `bradley_terry` die beiden Seiten zusammen).

### Offen, nicht geprüft

- Erledigt 6.12.: Ein echter Modelllauf über stagekit lief im Probe-Labor mit zwei Modellen (Urteil: `/Users/max/projects/stagekit-probe/notes/results/stagekit-traegt-die-mehrstufige-kette.md`).
- Erledigt 7.12., wartet auf labkit: **Eine unlesbare Antwort wird unter dem `labkit`-Backend neu gezogen.** Die Wiederholschleife zählt die Antworten, die der Parser abgelehnt hat, und gibt die Zahl als `redraw` an jedes Backend (`LLMBackend.generate`); das `labkit`-Backend reicht sie an `Cache.complete`, das jeden weiteren Zug unter eigenem Schlüssel speichert. Ein Versuch ohne Antwort (Transportfehler) zählt nicht, sonst fände ein späterer Lauf die Antworten nicht unter derselben Nummer. Die Zeilen von `pairwise_choice` tragen `attempts`. Geprüft mit labkits echtem Speicher und dessen ollama-Ersatzserver (erste Antwort unlesbar, zweite „A“): zwei Schlüssel, ein fortgesetzter Lauf und ein Replay fragen kein Modell; nicht gegen ein echtes Modell. Braucht labkits Zweig `answer-redraw` (Worktree `/Users/max/projects/labkit-answer-redraw`), der noch nicht in `main` ist: Bis dahin lehnt das Backend einen weiteren Versuch laut ab (`BackendContractError`), und pyright meldet in `stagekit/models/backends/labkit_backend.py` den unbekannten Parameter `redraw`. Offen beim Autor: der Name `redraw` in labkits öffentlicher Schnittstelle (gewählt, weil `attempts` dort schon die Transportwiederholungen eines Aufrufs zählt und `Run.draw` die Wiederholung eines ganzen Laufs), und das Zusammenführen des Zweigs.
- Erledigt 7.12.: **Erste gültige A/B-Antwort innerhalb der erlaubten Versuche, sonst „unlesbar“** (Regel des Autors für das Paper-Labor). Der Kern-Parser `ab_letter_required` liest wie `ab_letter`, meldet eine Antwort ohne Buchstaben aber als Parserfehler, sodass die Wiederholschleife neu fragt; `ab_letter` bleibt unverändert und fragt nie neu. `pairwise_choice` schreibt einen Aufruf, der mit Fehlertyp `parse_failure` endet, als Zeile mit `letter: None`, der letzten Rohantwort und `attempts`; jeder andere Fehler (Transport, Speicher, abgelehnte Anfrage) bricht weiter ab, auch wenn eine frühere Rohantwort vorliegt. Zehn Versuche sind `meta.max_retries: 9`. `attempts > 1` zählt auch Versuche nach Transportfehlern, ist also eine Wiederholungsquote, keine reine Formatfehlerquote. Welcher Parser gilt, gehört ins Protokoll der Messung. Ein weiterer Zug garantiert keine andere Antwort (Temperatur 0).
- Unabhängige Züge desselben Prompts (`sample_slot`) fallen unter dem `labkit`-Backend zusammen: Der Platz geht nur in stagekits eigenen Cache-Schlüssel ein, das Backend bekommt ihn nicht, und labkit gibt für denselben Prompt dieselbe gespeicherte Antwort zurück. Aus dem Code gelesen (`stagekit/models/base.py`, `_single_attempt`), nicht nachgestellt.
- `tests/test_architecture.py::test_every_module_imports_alone` ist in diesem `.venv` rot, weil `torch` fehlt (`stagekit/models/bert_text.py`); unabhängig von den Änderungen vom 7.12.
- Ob labkits Served-Instrument-Vermerk (0.117: Konfigurationskennung des vllm-swap-Proxys bei Auflösung und Laufende) für Aufrufe über das `labkit`-Backend greift; Experiment 14 prüfte den Proxy in eigenem Code, Bereich 16 hat keine solche Prüfung.

## CASA als Themenpaket `stagekit_casa` — gebaut am 7.12.

CASA (Liu, Feng & Chang, NAACL 2024: Suffizienz eines Arguments über kontrafaktische Kontexte und ein NLI-Modell) liegt jetzt einmal hier als Paket neben dem Kern (`6dfb932`, `15385e6`); fallacy-detection benutzt es über `REQUIRES` in seinem Themenmodul (dort `6e8cd583`), das Paper-Labor hat die Einbindung im Bauplan (`/Users/max/projects/argmining27-paper/PLAN-paper-experimente.md`, Entscheidung „CASA als Vergleichsverfahren“). Stufen, Beispiel-Pipeline und Begründungen: `README.md` und `NOTES.md` (2026-12-07).

### Offen, nicht geprüft

1. **Kein Lauf mit Modell aus dem Paket.** Geprüft sind Tests mit Ersatzmodell, die Prompt-Prüfsummen und dass die drei gespeicherten `casa-repro`-Läufe in fallacy-detection unter altem Code und Paket dieselbe Kennung und dieselben Prompt- und Parser-Versionen ergeben. Der Verneiner (`negate`), das NLI-Modell und ein Sprachmodell liefen aus dem Paket noch nicht.
2. **Chat-Antworten und Denkspuren.** Die drei Antwortleser sind an Rohantworten von llama2 und qwen geprüft (raw completion). Ob sie mit Chat-Antworten der Paper-Modelle (gpt-oss, DeepSeek-R1-Distill, Gemma 3, Llama 3.2) über das vLLM-Backend zurechtkommen, zeigt erst der Durchstich im Paper-Labor; Rohantworten von dort gehören dann als Fixtures nach `tests/fixtures/casa/`. Erster Befund am 7.12. mit claude-haiku-4-5 über das Claude-CLI (`/Users/max/projects/stagekit-testing/README.md`, „What has run“): In allen 18 Prämissenstufen wird die Markdown-Überschrift der Antwort als erster Kontext gelesen, 39 von 54 Umschreibungen beginnen mit einer Überschrift, 6 sind eine Weigerung; keine Kennzahl zeigt es (Ausbeute 1.0). Seit `a6d609a` gibt es dafür zwei weitere Leser (`context_parser: casa_context_lines_chat`, `revision_parser: casa_revision_chat`; README, Abschnitt CASA). Lauf damit am 7.12. mit claude-haiku-4-5: alle 18 Prämissenstufen haben drei echte Kontexte, von 54 Umschreibungen werden 37 gelesen, 5 sind als Weigerung erkannt, 12 fallen als unbekannter Rahmen aus. Unter den 12 sind Weigerungen mit Überschrift und brauchbare Umschreibungen mit einer Einleitung, die der Leser nicht kennt („Here's the text revised to contain the provided statement:“ vor einer Trennlinie). Drei Paper-Modelle über vLLM am 7.12. (`/Users/max/projects/stagekit-testing/README.md`, „Three of the paper's models through vLLM“; je 54 angeforderte Einheiten): DeepSeek-R1-Distill-Qwen-32B 54 gelesen; gpt-oss-20b 47, dazu zwei leere Sampling-Antworten (Ursache nicht untersucht) und eine Umschreibung, deren fett gesetzter Schlusssatz auf eigener Zeile als Etikett gilt (Regel `_BARE_BOLD_LABEL` zu weit); Gemma-3-27B 26, weil es in 25 Umschreibungen mehrere Fassungen anbietet („Option 1 … Option 2“) und in 3 zwei Fassungen mit „OR“ oder eine Erklärliste liefert. Keine Weigerung bei den dreien. Offen: wie mit Gemmas Mehrfachfassungen umzugehen ist (Entscheidung am Verfahren), die leeren Antworten von gpt-oss, Llama als viertes Modell; die Weigerungen (Haiku schreibt keine falsche Tatsache in einen Text) behebt kein Leser.
3. **Ganze Prämissen statt Satzstücke.** `casa_given_claims` reicht Prämissen so weiter, wie der Datensatz sie hat. Der regelbasierte Verneiner arbeitet satzweise; was er mit einer Prämisse aus mehreren Sätzen macht, ist nicht geprüft. Eine unveränderte Verneinung wird gezählt (`stages_negation_unchanged`), nicht verhindert.
4. ~~Hintergrund (`background`) der Alltagspaare~~ — entschieden von Max am 7.12. und gebaut: `casa_given_claims` nimmt ihn über `given_context_field` auf, `casa_intervene` verlangt ihn in jedem gezogenen Kontext vor den übrigen Prämissen; er wird weder verneint noch eingesetzt. Geprüft mit Ersatzmodell; die Verbindungsregel der gegebenen Texte ergibt auf den 658 Prämissenstufen der drei gespeicherten CASA-Läufe denselben Text wie zuvor. Nicht geprüft: wie ein Modell mit einem langen Hintergrund im Prompt umgeht.
5. **Version für das Paper-Labor.** Das Labor pinnt stagekit per Tag (`v0.2.0`, noch nicht gesetzt). Der Tag muss diese Commits enthalten; `pyproject.toml` steht noch auf `0.1.0`.
6. **Umgebungen mit editierbarem stagekit** finden das neue Paket erst nach `pip install -e <pfad zu stagekit> --no-deps` (in der pyenv-Umgebung `argument-fallacies` von fallacy-detection am 7.12. gemacht).

### Der Verneiner erzeugt Nicht-Wörter (7.12., ausgezählt, nicht behoben)

Der regelbasierte Verneiner (`negate` 1.1.6) macht aus „You said you didn't want to miss the last train“ den Satz „You saided you didwant to miss the last train.“ gpt-oss-20b lieferte darauf zweimal eine leere Antwort nach 3 444 und 3 613 Wörtern Denkspur; die anderen Modelle antworteten auf den kaputten Satz. Der Zähler `stages_negation_unchanged` greift nicht, weil der Satz verändert ist. Auszählung ohne Modell über alle Textstücke der beiden CASA-Datensätze (Zerlegung `segment`, Nicht-Wort = neues Wort, das das spaCy-Modell nicht kennt; geprüft an „saided“/„didwant“ als bekanntem Fall):

| Datensatz         | Argumente | Textstücke | unverändert | mit Nicht-Wort | Argumente mit Nicht-Wort | „must“ → „mustn't“ |
|-------------------|-----------|------------|-------------|----------------|--------------------------|--------------------|
| casa-bigbench-lfd | 200       | 438        | 6           | 3              | 3                        | 47 Stücke          |
| casa-climate      | 106       | 516        | 128         | 12             | 8                        | 1 Stück            |

Muster: Verb nach „said“ („saided“, „doeslike“, „dohave“), typografischer Apostroph („It’s“ → „Itdoesn't ’s“, „There’s“ → „Theredoesn't ’s“). „So it must be good“ wird zu „So it mustn't be good“: ein Wort, aber ein Verbot statt der Verneinung einer Folgerung; ob das die Messung stört, ist nicht untersucht. Seit `414855a` zählt `casa_intervene` solche Verneinungen (`negation_flagged_stages`, `negation_flagged_conclusions`) und schreibt sie ins Artefakt `flagged_negations`; es sind erkannte Verdachtsfälle, keine Fehlerquote des Verneiners. Der Verneiner selbst bleibt, solange CASA als veröffentlichtes Vergleichsverfahren läuft. Die zwei leeren gpt-oss-Antworten kamen bei einer Wiederholung desselben Prompts nicht wieder (`finish_reason` `stop`, drei Kontexte, bei 4 096 wie bei 12 000 Token Budget). Der Ausfall tritt bei diesem Prompt also nicht jedes Mal auf; warum er auftrat, ist unbekannt (seit `1dcfa48` trägt jeder Ausfall ohne Kontext den `finish_reason`). Die zwei Wiederholungen unterscheiden sich untereinander, hatten aber verschiedene Budgets und belegen deshalb keine Streuung bei gleichen Einstellungen. Nächste Prüfung, nicht gestartet und von Max zu entscheiden: dieselben Testfälle in `/Users/max/projects/stagekit-testing` mit demselben Budget und derselben Zahl paralleler Anfragen noch einmal rechnen, mit neuen Antworten statt aus dem Cache, und Urteile, Ausfälle und Abbruchgründe der beiden Läufe vergleichen. Erst danach steht an, ob die Hauptmessung Wiederholungen braucht; ein Mehrheitsurteil über mehrere Läufe wäre eine weitere Änderung am Vergleichsverfahren und ist nicht entschieden.

### Nebenfund

- ~~`stagekit/run/pins.py` nennt Stufennamen von Themen im Kern~~ — behoben am 7.12. (`89633a0`): Jedes Thema nennt seine Stufen, deren Ergebnisse ein anderer Lauf übernehmen darf, selbst (`PUBLISHER_STAGE_TYPES` am Themenmodul); mit `stagekit_casa` allein lassen sich die beiden CASA-Ergebnisse festhalten. fallacy-detection nennt seine sieben (dort `7269fffe`), `scripts.pin --list` zeigt 44 Einträge, keiner defekt.
- ~~`BASELINE_PREDICTION_STAGES` in `stagekit/run/pins.py` nennt vier Stufennamen aus fallacy-detection~~ — behoben am 7.12.: Auch diese Liste steht jetzt am Themenmodul; ein Projekt mit eigenen Baseline-Stufen nennt sie dort und kann deren Vorhersagen unter `baseline.predictions` festhalten. In fallacy-detection geprüft: alle 18 festgehaltenen Baseline-Läufe bieten dieselbe Datei mit derselben Prüfsumme an wie ihr Eintrag, darunter die sechs mit dem alten Stufennamen `ex_combined_binary`.

## Notiert, nicht geplant

### Probe aus einem zweiten Projekt, 7.12.

`/Users/max/projects/stagekit-testing` installiert stagekit mit CASA-Extra und lässt CASA mit einem Modell laufen; was dort lief, steht in dessen `README.md`. Offen daraus:

- Das `codex_cli`-Backend ist nicht darauf geprüft, ob `codex exec` die Nutzerdatei `~/.codex/AGENTS.md` mitschickt, so wie das Claude-CLI es mit `~/.claude/CLAUDE.md` tat (`NOTES.md`, 2026-12-07).

### Audit 2026-12-07

Alle zehn Punkte des Registers `dev/AUDIT-2026-12-07.md` sind am 7.12. bearbeitet; der Abschnitt „Stand der Behebung“ dort nennt je Befund den Commit. `dev/check` (ruff, pyright, pytest) läuft als Hook vor jedem Commit und ist grün (660 Tests). Offen geblieben:

- Kein Lauf mit einem echten Modell seit den Änderungen, weder für CASA noch für den Ausführer. Seit `dacd827` bekommt nur eine Stufe ein Modell, die `requires_model` anmeldet; eine Themen-Stufe, die eines benutzt, ohne es anzumelden, scheitert beim ersten Zugriff.
- `/Users/max/projects/fallacy-detection/src/parsers/tournament.py:48` wirft bei einem fehlenden Feld weiter `ValueError` statt `ParserContractError` und wird deshalb weiter wiederholt.
- Ein Tippfehler in `BASELINE_PREDICTION_STAGES` eines Themas fällt beim Laden nicht auf (alte Laufnamen sind dort erlaubt).
- Entscheidungen, die im Code vermerkt sind: Die Kennzahlen `premise_stages`, `stages_short`, `stages_duplicate_context`, `stages_negation_unchanged` und `ps_mean` behalten ihre Namen, weil das registrierte Protokoll `/Users/max/projects/fallacy-detection/config/experiments/casa/PROTOCOL-casa-repro.md` sie nennt. Der Laufindex rechnet eine fehlende Laufkennung neu, das Pinnen lehnt einen solchen Lauf ab.
- `stagekit/models/bert_text.py` wird im `.venv` ohne das Extra `bert` nicht importgeprüft (`NEEDS_EXTRA` in `tests/test_architecture.py`).

Doppelungen ohne abweichendes Verhalten, beim Zusammenlegen am 7.12. liegen gelassen (Nummern und Fundstellen in `dev/audit-2026-12-07-homes.md`, Tabelle 1):

- Felder, die ein Backend sendet, stehen in `BACKEND_CAPABILITIES` und noch einmal als `config_fields` der Backend-Klasse; nur für vllm prüft ein Test, dass sie zusammenpassen (Nr. 9).
- `pairwise_choice` rendert den Prompt nach dem Aufruf ein zweites Mal, um ihn zu hashen; ändert sich der Weg im Modell, stimmt `prompt_sha256` nicht mehr mit dem gesendeten Text (Nr. 10).
- Zwillinge ohne Unterschied: `run_llm_batched` und `run_llm_batched_with` (Nr. 11), vier gleiche Schleifen über die Klassenhierarchie in `stagekit/stages/base.py` (Nr. 15), zwei Zählungen in `stagekit/analysis/run_index.py` (Nr. 20), das Lesen der ollama-Antwort in zwei Backends (Nr. 22), `_validate_dict` gegen den Schleifenkörper in `_validate_list_items` (Nr. 17).
- Eine Workflow-Stufe kann den Cache-Bereich nicht überschreiben, eine Batch-Stufe schon (`cache_dataset_id`, Nr. 13).
- Die erlaubten Schlüssel eines Artefaktschemas stehen im Validator und als Spiegel in `stagekit/pipeline/conformance.py`, ohne Test dazwischen (Nr. 16).
- Die zwei Namenslisten, die ein Thema beim Laden anmeldet, sind in `stagekit/run/pins.py` und `stagekit/run/topics.py` je doppelt ausgeschrieben (Nr. 19).
- Sechs Stellen lesen JSON direkt statt über `stagekit/utils/serialization.py` (Tabelle 2 dort).
- `stagekit_casa/checks.py:6` (`artifact_prefix_errors`) prüft bei der Konfiguration nur den Erzeuger eines benannten Artefakts; der Ausführer prüft seit dem 7.12. den ganzen Schlüssel. Die schwächere Prüfung läuft früher und schadet nicht, ist aber eine zweite Fassung derselben Regel.
