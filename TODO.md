# TODO — stagekit

Stand: 2026-11-29. Offene Arbeit; ein Punkt wird erst durch einen ausdrücklichen Auftrag zu Bauarbeit.

## Funde der Probe unter labkit vom 29.11.

Grundlage: labkit-Notiz `/Users/max/projects/labkit/docs/notes/2026-11-29-stagekit-trial.md` (mit Arbeitsbericht daneben). argmining27s Experiment 14 — 6144 Paarbewertungen fester Szenarien durch `gpt-oss-vllm`, übernommener Lauf `2026-11-25T20-06-49_b8ea` — wurde mit stagekit `v0.1.0` als eigener Bereich nachgebaut: Worktree `/Users/max/projects/argmining27-stagekit`, Zweig `stagekit-trial` (lokal), Bereich `experiments/16-stagekit-cross-rating-replay/`, Topic `cross_rating_topic/` (eine Stufe, ein Parser), Modell über das `labkit`-Backend. Ohne Modellaufruf: Die aufgezeichneten Antworten lagen als labkit-Stand-ins im Cache, der Lauf las sie im Replay. Antwortender Lauf `2026-11-29T20-44-08_f155`: 0 von 768 Kennzahlen und 0 von 6144 Zeilen weichen vom Original ab, alle Prompts beim ersten Versuch byte-gleich. Für den Teil, den stagekit ersetzt, war der eigene Code eher länger als im Original (rund 300 gegen 100 Zeilen, verteilt auf sieben Dateien).

### Nötig für echte Messungen — erledigt am 29.11.

1. ~~`labkit`-Backend sendet kein `max_tokens`~~ — sendet `model.max_tokens` jetzt, gecacht und ungecacht (`9ae1e3b`). Ist kein Wert gesetzt, sendet stagekit weiterhin keinen, und labkit nimmt 512; gespeicherte `labkit`-Läufe behalten ihren Hash.
2. ~~`str.format`-Platzhalter~~ — `register_prompt_dir(dir, placeholder_style="format")` bzw. `PromptTemplate(placeholder_style="format")` (`432bd73`). Experiment 14s PROMPT_L/PROMPT_G wörtlich so registriert bauen alle 6144 Prompts byte-gleich nach.
3. ~~Projektmarker und ungelesene Pflichtfelder~~ — ein gesetztes `STAGEKIT_PROJECT_ROOT` braucht keine `config/config.yaml`; `data.data_loader` nur im Modus `dataset` Pflicht, beide Felder sonst nur, wo die Konfiguration `${…}` auf sie verweist (`80cad1f`).

Nachzuziehen außerhalb von stagekit, eigener Auftrag (LAB-098):

- argmining27, Bereich 16 (Zweig `stagekit-trial`): Markerdatei `config/config.yaml` im Wurzelverzeichnis, die beiden `unused`-Zeilen und die `$`-Fassungen unter `prompts/` können weg (Vorlagen dann im Stil `format`); für einen echten Lauf `model.max_tokens: 4096` setzen — die Stand-ins sind dann unter diesem Cap zu speichern, sonst findet der Replay sie nicht.
- labkit `docs/stagekit-areas.md:106` sagt „no `max_tokens` argument“ für Stand-ins: stimmt nur, solange `model.max_tokens` ungesetzt ist; ist es gesetzt, gehört derselbe Wert an `store_stand_in`.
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
- **Wiederholen bei unlesbarer Antwort unter dem `labkit`-Backend (7.12., Bedarf des Paper-Labors argmining27-paper).** `meta.max_retries` (Voreinstellung 10) fragt nach einem Parserfehler sofort neu, unter labkit aber vergeblich: labkits Speicher der Rohantworten kennt keine Versuchsnummer und gibt dieselbe Antwort zurück (`stagekit/models/backends/labkit_backend.py`, Modul-Docstring). Zu bauen, sobald labkit die Versuchsnummer im Schlüssel hat (Bauwunsch in `/Users/max/projects/labkit/TODO.md`, Abschnitt „stagekit-Bereich unter labkit“): `_single_attempt` reicht `attempt` an `backend.generate` weiter, das `labkit`-Backend gibt sie an `Cache.complete`; die anderen Backends nehmen den Parameter an und ignorieren ihn. Test: zwei Versuche desselben Prompts erreichen den Speicher mit verschiedenen Schlüsseln, ein fortgesetzter Lauf ruft keinen gespeicherten Versuch neu. Danach den Docstring-Satz „`meta.max_retries=0` says what happens“ ersetzen und die Versuche je Zeile in die Zeilenausgabe geben, damit ein Labor die Ausbeute berichten kann.
- Ob labkits Served-Instrument-Vermerk (0.117: Konfigurationskennung des vllm-swap-Proxys bei Auflösung und Laufende) für Aufrufe über das `labkit`-Backend greift; Experiment 14 prüfte den Proxy in eigenem Code, Bereich 16 hat keine solche Prüfung.
