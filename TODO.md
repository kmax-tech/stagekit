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

### Damit es sich gegenüber Skripten lohnt

4. **Paarvergleich und Rangmodell in den Kern heben.** Turnier und Bradley-Terry liegen im Topic von fallacy-detection (`src/stages/llm/tournament.py`, `src/stages/derive/bt_score.py`) und sind an Round-Robin-Slots und eigene Artefakt-Schemata gebunden; Bereich 16 schrieb lieber eine eigene Stufe mit 102 Zeilen. Eine allgemeine Stufe „Paar × Fassung × Frage → Wahl“ mit Reihenfolgetausch und ein Rangmodell im Kern wären der Teil, den stagekit einem Labor tatsächlich abnimmt.
5. **Zeilenausgabe, die labkit direkt liest.** Stufenausgaben sind eingerückte JSON-Dokumente; labkits recheck liest eine Zeile pro Datensatz, also baut jeder Bereich die Umwandlung selbst (`docs/stagekit-areas.md`, Schritt 6). Dazu legt jeder Lauf rund 5,5 MB unter `runs/<id>/stagekit/` ab (Antwortdokument, Manifeste, Prompt-Beispiele), die mit dem Lauf committet werden; drei Läufe ergaben 17 MB.
6. **Zwei Caches, ein Wort.** `meta.enable_cache=false` liest sich wie „kein Cache“, während labkits Cache jede Antwort liefert; und `uses_prompts` steht fest in der Stufenklasse, während die YAML bestimmt, welche Vorlage gesendet wird — beides kann auseinanderlaufen (Befunde des kalten Lesers, `cross_rating_topic/stage.py:83`, `scripts/01_measure.py:84`).

### Offen, nicht geprüft

- Ein echter Modelllauf über stagekit (Punkt 1 behoben; braucht den vllm-Server).
- Ob labkits Served-Instrument-Vermerk (0.117: Konfigurationskennung des vllm-swap-Proxys bei Auflösung und Laufende) für Aufrufe über das `labkit`-Backend greift; Experiment 14 prüfte den Proxy in eigenem Code, Bereich 16 hat keine solche Prüfung.
