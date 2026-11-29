# TODO — stagekit

Stand: 2026-11-29. Offene Arbeit; ein Punkt wird erst durch einen ausdrücklichen Auftrag zu Bauarbeit.

## Funde der Probe unter labkit vom 29.11.

Grundlage: labkit-Notiz `/Users/max/projects/labkit/docs/notes/2026-11-29-stagekit-trial.md` (mit Arbeitsbericht daneben). argmining27s Experiment 14 — 6144 Paarbewertungen fester Szenarien durch `gpt-oss-vllm`, übernommener Lauf `2026-11-25T20-06-49_b8ea` — wurde mit stagekit `v0.1.0` als eigener Bereich nachgebaut: Worktree `/Users/max/projects/argmining27-stagekit`, Zweig `stagekit-trial` (lokal), Bereich `experiments/16-stagekit-cross-rating-replay/`, Topic `cross_rating_topic/` (eine Stufe, ein Parser), Modell über das `labkit`-Backend. Ohne Modellaufruf: Die aufgezeichneten Antworten lagen als labkit-Stand-ins im Cache, der Lauf las sie im Replay. Antwortender Lauf `2026-11-29T20-44-08_f155`: 0 von 768 Kennzahlen und 0 von 6144 Zeilen weichen vom Original ab, alle Prompts beim ersten Versuch byte-gleich. Für den Teil, den stagekit ersetzt, war der eigene Code eher länger als im Original (rund 300 gegen 100 Zeilen, verteilt auf sieben Dateien).

### Nötig für echte Messungen

1. **Das `labkit`-Backend sendet kein `max_tokens`.** `stagekit/models/backends/labkit_backend.py` (`generate`) reicht die Obergrenze nicht weiter, auch `ModelConfig.max_tokens` wird nicht gelesen. labkit nimmt dann `DEFAULT_MAX_TOKENS = 512` (`labkit/run/llm.py:640`); Experiment 14 sendete 4096, weil die Denkspur von gpt-oss mitzählt. Im Replay unschädlich (der Cache-Schlüssel hält auf beiden Seiten 512), in einem echten Lauf werden Antworten abgeschnitten. Bau: `max_tokens` aus `cfg.model` an `llm.complete_response` geben; Test, dass der konfigurierte Wert im Aufruf ankommt und im Cache-Schlüssel steht. Betrifft auch fallacy-detection.
2. **`str.format`-Platzhalter zulassen.** Vorlagen sind `string.Template` (`$a`), labkit-Protokolle und bestehende Experimente schreiben `{a}`. Die Vorlagendatei kann deshalb nicht wörtlich dem registrierten Protokollblock des Originals entsprechen, nur der gefüllte Prompt; Bereich 16 musste eine eigene `$`-Fassung registrieren (`experiments/16-…/prompts/PROMPT_L.txt`). Bau: Platzhalterstil je Vorlage oder je Registrierung wählbar.
3. **Konfiguration im Experimentbereich ohne Projektmarker.** stagekit verlangt `config/config.yaml` im Wurzelverzeichnis, obwohl `STAGEKIT_PROJECT_ROOT` gesetzt ist und der Bereich mit `compose_app_config(config_dir=…)` sein eigenes Verzeichnis nennt; Bereich 16 brauchte eine repo-weite Markerdatei (Zweig-Commit `9e9c71a`). Dazu sind `data.data_loader` und `pipeline.variant` Pflicht, auch im Modus `data.mode: file`, wo keiner sie liest (`experiments/16-…/config/config.yaml:22`, `:26`, Wert `unused`).

### Damit es sich gegenüber Skripten lohnt

4. **Paarvergleich und Rangmodell in den Kern heben.** Turnier und Bradley-Terry liegen im Topic von fallacy-detection (`src/stages/llm/tournament.py`, `src/stages/derive/bt_score.py`) und sind an Round-Robin-Slots und eigene Artefakt-Schemata gebunden; Bereich 16 schrieb lieber eine eigene Stufe mit 102 Zeilen. Eine allgemeine Stufe „Paar × Fassung × Frage → Wahl“ mit Reihenfolgetausch und ein Rangmodell im Kern wären der Teil, den stagekit einem Labor tatsächlich abnimmt.
5. **Zeilenausgabe, die labkit direkt liest.** Stufenausgaben sind eingerückte JSON-Dokumente; labkits recheck liest eine Zeile pro Datensatz, also baut jeder Bereich die Umwandlung selbst (`docs/stagekit-areas.md`, Schritt 6). Dazu legt jeder Lauf rund 5,5 MB unter `runs/<id>/stagekit/` ab (Antwortdokument, Manifeste, Prompt-Beispiele), die mit dem Lauf committet werden; drei Läufe ergaben 17 MB.
6. **Zwei Caches, ein Wort.** `meta.enable_cache=false` liest sich wie „kein Cache“, während labkits Cache jede Antwort liefert; und `uses_prompts` steht fest in der Stufenklasse, während die YAML bestimmt, welche Vorlage gesendet wird — beides kann auseinanderlaufen (Befunde des kalten Lesers, `cross_rating_topic/stage.py:83`, `scripts/01_measure.py:84`).

### Offen, nicht geprüft

- Ein echter Modelllauf über stagekit (blockiert durch Punkt 1).
- Ob labkits Served-Instrument-Vermerk (0.117: Konfigurationskennung des vllm-swap-Proxys bei Auflösung und Laufende) für Aufrufe über das `labkit`-Backend greift; Experiment 14 prüfte den Proxy in eigenem Code, Bereich 16 hat keine solche Prüfung.
