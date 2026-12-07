# Plan: CASA als eigenes Themenpaket `stagekit_casa` ausliefern, damit fallacy-detection und das ArgMining-Paper-Labor dieselbe Baseline benutzen

**Stand:** 2026-12-07 · Schritt 1 von 6 · arbeitet

**Ziel.** CASA (Liu, Feng & Chang, NAACL 2024: Suffizienz eines Arguments über kontrafaktische Kontexte und ein NLI-Modell) liegt bisher nur in fallacy-detection (`src/stages/llm/casa.py` und Nachbarn). Danach liegt es einmal im stagekit-Repo als Paket `stagekit_casa` neben dem Kern, installierbar mit `pip install stagekit[casa]`, und ein Projekt lädt es über `topics: [stagekit_casa]`. Neu ist eine Stufe, die Prämissen und Behauptung aus dem Datensatz übernimmt, statt das Argument selbst zu zerlegen.

**Fertig, wenn:** die CASA-Tests im stagekit-Repo grün sind, fallacy-detection nur noch das Paket benutzt und seine CASA-Tests grün bleiben (Prompt-Hashes unverändert), und im Paper-Labor steht, wie Bereich 05 das Paket einbindet.

## Schritte

1. → Paket `stagekit_casa` anlegen: Stufen, Parser, Prompts, Schemas und NLI-Helfer aus fallacy-detection verschieben, Verhalten unverändert.
2. ○ Neue Stufe `casa_given_claims`: schreibt dasselbe `claims`-Artefakt aus vorgegebenen Prämissen und Behauptung, ohne Modellaufruf.
3. ○ Tests übernehmen (Prompt-Hashes, Parser an echten Rohantworten, Stufen mit Ersatzmodell) und für die neue Stufe schreiben; `pyproject.toml` (Extra `casa`, Prompt-Dateien als Paketdaten), README.
4. ○ fallacy-detection auf das Paket umstellen: eigene Kopien per `git rm`, `topics:` ergänzt, Tests grün.
5. ○ Paper-Labor: Plan dort nachziehen (CASA ist eine Kette, kein Dreiteiler; Einbindung in Bereich 05).
6. ○ Plan auflösen: Offenes in `TODO.md`, dann `git rm`.

## Entscheidungen

- Max, 2026-12-07: Das Paket liegt im stagekit-Repo und kommt mit dessen Versionsbindung; kein eigenes Repo.
- Max, 2026-12-07: Im Paper zerlegt CASA das Argument nicht selbst; Prämissen und Behauptung kommen aus dem Datensatz.
- Max, 2026-12-07: Einheitlich das vLLM-Backend. CASAs Prompttext bleibt unverändert und geht als Chat-Nachricht an das Modell.
- Max, 2026-12-07: Das Urteil folgt CASAs eigener Regel (Mehrheit über die NLI-Labels). Der Wert `ps_mean` steht in jeder Zeile, eine angepasste Schwelle lässt sich daraus ohne neuen Lauf rechnen.
- Claude, 2026-12-07: Eigenes Paket `stagekit_casa` neben `stagekit/`, nicht `stagekit.casa`. Grund: Der Kern importiert nie ein Thema (`tests/test_architecture.py`); so bleibt die Grenze am Importnamen sichtbar.
- Offen, bei Max: Wohin geht das Feld `background` der Alltagspaare? CASA hat keinen Platz dafür. Möglich wäre, es wie die „anderen Prämissen“ als gegebenen Kontext in den Sampling-Prompt zu setzen; das ändert, was gemessen wird.

## Geprüft und nicht geprüft

- Nicht geprüft: ob die drei Antwortleser mit Chat-Antworten und Denkspuren der vier Paper-Modelle zurechtkommen (zeigt erst der Durchstich im Paper-Labor).
- Nicht geprüft: ob der regelbasierte Verneiner mit ganzen, mehrsätzigen Prämissen aus den Datensätzen umgehen kann; die Stufe zählt unveränderte Verneinungen (`stages_negation_unchanged`).
