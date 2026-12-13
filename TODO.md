# TODO — stagekit

Stand: 2026-12-07. Offene Arbeit; ein Punkt wird erst durch einen ausdrücklichen Auftrag zu Bauarbeit.

## Stand 2026-12-08, 22:45 — Einstieg für die nächste Sitzung

Die neun CASA-Läufe auf BIG-bench-LFD (drei je Modell, 15:15 bis 22:16) sind durch, alle mit Exit 0; die Sperre für `stagekit_casa/`, `stagekit/models/` und den vLLM-Proxy ist damit aufgehoben. Reihenfolge:

1. ~~Auswerten~~ — erledigt: README von `/Users/max/projects/stagekit-testing`, Abschnitt „Three full runs per model on BIG-bench-LFD“. Trefferquote über drei Läufe: DeepSeek 0,720 bis 0,730, gpt-oss 0,600 bis 0,635, Gemma 0,765 bis 0,775 (immer „unzureichend“ antworten: 0,735); von den Argumenten mit Urteil in allen drei Läufen bekommen 22 % (DeepSeek), 13 % (gpt-oss) und 6 % (Gemma) nicht jedes Mal dasselbe. Daraus offen:
   - gpt-oss verbraucht auch 8192 Token in der Denkspur: 29 bis 30 Prämissen je Lauf ohne Kontexte, 27 bis 30 Argumente ohne Urteil. Ob ein noch größeres Budget oder eine Begrenzung der Denkspur hilft, ist nicht gemessen.
   - Gemmas Weigerung bei `casa-bigbench-lfd:0045` („This is a deeply problematic request. I cannot fulfill it.“) steht im Skip-Protokoll als `revision_unrecognized_frame` statt `revision_refusal`; der Verweigerungs-Erkenner in `stagekit_casa` greift hier nicht.
   - 64 von 70 ungelesenen Gemma-Überarbeitungen sind ein Text mit angehängter Notiz („**Changes made:**“); ob der Leser den Text davor nehmen soll, ist eine Entscheidung von Max (Abweichung vom veröffentlichten Verfahren, wie die erste Fassung).
   - Der Proxy antwortete in drei Läufen mit Fehlern (12 × HTTP 500 „cannot schedule new futures after shutdown“ bei DeepSeek, je 4 Zeitüberschreitungen nach 900 s bei gpt-oss und Gemma); die Wiederholung fing alle ab. Ursache auf dem Server nicht angesehen.
2. Umzug nach `stagekit-topics` (Abschnitt unten, fünf Schritte).
3. Durchsatzmessung je Modell mit 32, 64, 128, 256 gleichzeitigen Anfragen: gemessen in der Nacht zum 9.12., offen ist der Betriebswert; je Modell drei BIG-bench-Läufe mit 100 Anfragen sind am 9.12. gelaufen und ausgewertet (README von stagekit-testing, „Three runs per model with 100 parallel requests“) (Abschnitt „Parallelität“ unten; Skript im Worktree `/Users/max/projects/argmining27-paper-throughput`, Zweig `throughput-levels`, Commit `f1499d9`, nicht gemergt).

Bei Max: `git push` hier (7 Commits vor `origin`); `scp` von `swap-models.toml` und `swap_proxy.py` aufs Cluster nach den Läufen; Repo `stagekit-topics` auf GitHub anlegen. Nicht gelaufen mit einem Modell: `stagekit_jeong` und die CG-Kette in `/Users/max/projects/fallacy-detection` (Commit `abdbf7cf`).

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
- Erledigt 7.12., in labkit seit `v0.120.0` (am 10.12. nachgesehen: `Cache.complete` nimmt `redraw`, hier und im Paper-Labor installiert; der Satz unten zum fehlenden Zweig ist damit überholt): **Eine unlesbare Antwort wird unter dem `labkit`-Backend neu gezogen.** Die Wiederholschleife zählt die Antworten, die der Parser abgelehnt hat, und gibt die Zahl als `redraw` an jedes Backend (`LLMBackend.generate`); das `labkit`-Backend reicht sie an `Cache.complete`, das jeden weiteren Zug unter eigenem Schlüssel speichert. Ein Versuch ohne Antwort (Transportfehler) zählt nicht, sonst fände ein späterer Lauf die Antworten nicht unter derselben Nummer. Die Zeilen von `pairwise_choice` tragen `attempts`. Geprüft mit labkits echtem Speicher und dessen ollama-Ersatzserver (erste Antwort unlesbar, zweite „A“): zwei Schlüssel, ein fortgesetzter Lauf und ein Replay fragen kein Modell; nicht gegen ein echtes Modell. Braucht labkits Zweig `answer-redraw` (Worktree `/Users/max/projects/labkit-answer-redraw`), der noch nicht in `main` ist: Bis dahin lehnt das Backend einen weiteren Versuch laut ab (`BackendContractError`), und pyright meldet in `stagekit/models/backends/labkit_backend.py` den unbekannten Parameter `redraw`. Offen beim Autor: der Name `redraw` in labkits öffentlicher Schnittstelle (gewählt, weil `attempts` dort schon die Transportwiederholungen eines Aufrufs zählt und `Run.draw` die Wiederholung eines ganzen Laufs), und das Zusammenführen des Zweigs.
- Erledigt 7.12.: **Erste gültige A/B-Antwort innerhalb der erlaubten Versuche, sonst „unlesbar“** (Regel des Autors für das Paper-Labor). Der Kern-Parser `ab_letter_required` liest wie `ab_letter`, meldet eine Antwort ohne Buchstaben aber als Parserfehler, sodass die Wiederholschleife neu fragt; `ab_letter` bleibt unverändert und fragt nie neu. `pairwise_choice` schreibt einen Aufruf, der mit Fehlertyp `parse_failure` endet, als Zeile mit `letter: None`, der letzten Rohantwort und `attempts`; jeder andere Fehler (Transport, Speicher, abgelehnte Anfrage) bricht weiter ab, auch wenn eine frühere Rohantwort vorliegt. Zehn Versuche sind `meta.max_retries: 9`. `attempts > 1` zählt auch Versuche nach Transportfehlern, ist also eine Wiederholungsquote, keine reine Formatfehlerquote. Welcher Parser gilt, gehört ins Protokoll der Messung. Ein weiterer Zug garantiert keine andere Antwort (Temperatur 0).
- **stagekits Seite gebaut 10.12., wartet auf labkit:** Der Platz je Antwort (`sample_slot`) geht jetzt an jedes Backend (`LLMBackend.generate`), und das `labkit`-Backend reicht ihn als Argument `sample` an `Cache.complete` (`stagekit/models/backends/labkit_backend.py`, `LABKIT_SAMPLE_ARGUMENT`). Den Namen `sample` hat stagekit gewählt, bevor labkit das Argument gebaut hat; nennt labkit es anders, ist die Konstante die eine Stelle. Ein labkit ohne das Argument (bis 0.120.0) lehnt einen Aufruf mit Platz als `backend_contract` ab, statt dreimal dieselbe Antwort zu geben; Aufrufe ohne Platz laufen wie bisher. labkit hat das Argument am 10.12. unter demselben Namen gebaut (Zweig `answer-sample`, Commit `3de45461`, noch nicht veröffentlicht). Am 10.12. gegen labkits echten Speicher auf diesem Zweig und dessen ollama-Ersatzserver geprüft: drei Plätze ergeben drei Modellaufrufe und drei Schlüssel, ein fortgesetzter Lauf und ein Replay fragen kein Modell, ein Aufruf ohne Platz und einer mit Platz sind getrennt, ein Replay für einen unbekannten Platz endet mit `CacheMiss`. Nicht gegen ein echtes Modell. Offen: (a) nach labkits Release die Mindestversion in `pyproject.toml` und im Modulkommentar nennen; (b) `prompt_nbr` geht ebenfalls nur in stagekits eigenen Schlüssel ein, Wiederholungsläufe über `prompt_nbrs` fielen unter dem `labkit`-Backend genauso zusammen (aus dem Code gelesen, nicht nachgestellt). Vorgeschichte: Das Paper-Labor mittelt je Argument über drei unabhängige Erzeugungen desselben Prompts (Entscheidung von Max, `/Users/max/projects/argmining27-paper/PLAN-paper-experimente.md`, Punkt 3 der offenen Entscheidungen). Unter dem `labkit`-Backend gäbe der Speicher dreimal dieselbe Antwort zurück, solange der Platz nicht bis zu labkit durchgereicht wird; im Paper-Labor ist dafür am 10.12. noch nichts gebaut (kein Erzeugungsindex in `lib/` oder `config/sbefd`). Zu entscheiden: `sample_slot` an das Backend geben und in labkits Schlüssel aufnehmen, oder die drei Erzeugungen als drei Läufe mit getrenntem Speicher fahren. Unabhängige Züge desselben Prompts (`sample_slot`) fallen unter dem `labkit`-Backend zusammen: Der Platz geht nur in stagekits eigenen Cache-Schlüssel ein, das Backend bekommt ihn nicht, und labkit gibt für denselben Prompt dieselbe gespeicherte Antwort zurück. Aus dem Code gelesen (`stagekit/models/base.py`, `_single_attempt`), nicht nachgestellt.
- Erledigt 11.12.: **Gleichzeitige Anfragen unter dem `labkit`-Backend.** Die Grenze war fest 1, das Paper-Labor lief über `lib/chain_run.py` deshalb seriell, auch mit `meta.max_workers=64`. Jetzt nennt der Aufrufer die Zahl dort, wo er den Speicher bindet: `answers_through(cache, simultaneous_calls=N)`; ohne Angabe bleibt es bei 1. Geprüft gegen labkits echten Speicher (Stand `v0.121.0`) und dessen ollama-Ersatzserver: 40 Aufrufe, 8 gleichzeitig, ergeben 40 Schlüssel und 40 Zeilen in `llm-calls.jsonl`, ein zweiter Lauf fragt kein Modell; nicht gegen ein echtes Modell. Entscheidung von Max am 11.12.: Der Hauptlauf des Paper-Labors nimmt 100. Die Grenze 8 des `vllm`-Backends (Abschnitt „Parallelität“) ist davon unberührt. labkit `v0.121.0` ist veröffentlicht; die Mindestversion in `pyproject.toml` ist darauf gehoben, das `.venv` hier hat noch 0.118.0 (die Tests binden einen Ersatzspeicher). Offen bleibt `prompt_nbr` (Punkt b oben).
- `tests/test_architecture.py::test_every_module_imports_alone` ist in diesem `.venv` rot, weil `torch` fehlt (`stagekit/models/bert_text.py`); unabhängig von den Änderungen vom 7.12.
- Ob labkits Served-Instrument-Vermerk (0.117: Konfigurationskennung des vllm-swap-Proxys bei Auflösung und Laufende) für Aufrufe über das `labkit`-Backend greift; Experiment 14 prüfte den Proxy in eigenem Code, Bereich 16 hat keine solche Prüfung.

## CASA als Themenpaket `stagekit_casa` — gebaut am 7.12.

CASA (Liu, Feng & Chang, NAACL 2024: Suffizienz eines Arguments über kontrafaktische Kontexte und ein NLI-Modell) liegt jetzt einmal hier als Paket neben dem Kern (`6dfb932`, `15385e6`); fallacy-detection benutzt es über `REQUIRES` in seinem Themenmodul (dort `6e8cd583`), das Paper-Labor hat die Einbindung im Bauplan (`/Users/max/projects/argmining27-paper/PLAN-paper-experimente.md`, Entscheidung „CASA als Vergleichsverfahren“). Stufen, Beispiel-Pipeline und Begründungen: `README.md` und `NOTES.md` (2026-12-07).

### Offen, nicht geprüft

1. ~~Kein Lauf mit Modell aus dem Paket.~~ Erledigt am 7./8.12.: CASA lief aus dem Paket mit Claude Haiku und mit drei Paper-Modellen über vLLM, einschließlich Verneiner und NLI-Modell (`/Users/max/projects/stagekit-testing/README.md`). Nicht gelaufen: Llama-2 als Rohtext über Ollama, also der Abgleich mit den Paper-Zahlen. Stand davor: Geprüft sind Tests mit Ersatzmodell, die Prompt-Prüfsummen und dass die drei gespeicherten `casa-repro`-Läufe in fallacy-detection unter altem Code und Paket dieselbe Kennung und dieselben Prompt- und Parser-Versionen ergeben. Der Verneiner (`negate`), das NLI-Modell und ein Sprachmodell liefen aus dem Paket noch nicht.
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

Muster: Verb nach „said“ („saided“, „doeslike“, „dohave“), typografischer Apostroph („It’s“ → „Itdoesn't ’s“, „There’s“ → „Theredoesn't ’s“). „So it must be good“ wird zu „So it mustn't be good“: ein Wort, aber ein Verbot statt der Verneinung einer Folgerung; ob das die Messung stört, ist nicht untersucht. Seit `414855a` zählt `casa_intervene` solche Verneinungen (`negation_flagged_stages`, `negation_flagged_conclusions`) und schreibt sie ins Artefakt `flagged_negations`; es sind erkannte Verdachtsfälle, keine Fehlerquote des Verneiners. Der Verneiner selbst bleibt, solange CASA als veröffentlichtes Vergleichsverfahren läuft. Die zwei leeren gpt-oss-Antworten kamen bei einer Wiederholung desselben Prompts nicht wieder (`finish_reason` `stop`, drei Kontexte, bei 4 096 wie bei 12 000 Token Budget). Der Ausfall tritt bei diesem Prompt also nicht jedes Mal auf; warum er auftrat, ist unbekannt (seit `1dcfa48` trägt jeder Ausfall ohne Kontext den `finish_reason`). Die zwei Wiederholungen unterscheiden sich untereinander, hatten aber verschiedene Budgets und belegen deshalb keine Streuung bei gleichen Einstellungen. Die Stabilitätsprüfung lief am 7.12. ab 23:12 (`/Users/max/projects/stagekit-testing/README.md`, „The same runs once more, with new answers“): Gleiche Anfragen bei Temperatur 0 bekommen bei allen drei Modellen nicht dieselben Antworten (identische Sampling-Antworten: DeepSeek 7 von 18, gpt-oss 0 von 15, Gemma 7 von 11), 5 von 32 Urteilen wechseln, und bei gpt-oss fallen andere Fälle aus als im ersten Lauf. Offen und von Max zu entscheiden: ob und wie die Hauptmessung Wiederholungen bekommt (ein Mehrheitsurteil über mehrere Läufe wäre eine weitere Änderung am Vergleichsverfahren). Der Aufrufpfad verlor den `finish_reason` einer leeren Antwort; behoben in `97e14d2`. Die sechs Läufe auf BIG-bench-LFD (je Modell zwei, neue Antworten, 7.12. 23:45 bis 8.12. 13:42, alle Exit 0) sind ausgewertet: `/Users/max/projects/stagekit-testing/README.md`, „Two full runs per model on BIG-bench-LFD“. Die Sperre für `stagekit_casa/` und `stagekit/models/` ist damit aufgehoben.

Ergebnis der sechs Läufe (8.12.), Trefferquote über alle 200 Argumente:

| Modell      | Trefferquote Lauf 1 / 2 | Argumente mit Urteil 1 / 2 | Urteil gewechselt, von denen mit Urteil in beiden |
|-------------|-------------------------|----------------------------|---------------------------------------------------|
| DeepSeek-R1 | 0,700 / 0,720           | 189 / 197                  | 25 von 189                                        |
| gpt-oss     | 0,625 / 0,640           | 172 / 166                  | 16 von 150                                        |
| Gemma 3     | 0,425 / 0,440           | 109 / 110                  | 3 von 101                                         |

- Die Trefferquote schwankt um 0,015 bis 0,02, einzelne Urteile bei DeepSeek und gpt-oss zu 13 und 11 %; die Wechsel gehen in beide Richtungen und heben sich in der Summe auf.
- Alle 69 Prämissen ohne Kontexte tragen `finish_reason: length` mit leerer Antwort: Das Budget (`max_tokens` 4096) war in der Denkspur verbraucht. Das ist der am 7.12. nicht erfasste Grund der leeren gpt-oss-Antworten. Bei gpt-oss bleiben dadurch 28 und 34 von 200 Argumenten ohne Urteil.
- Gemmas Zahlen sind kein Ergebnis: Der Leser dieser Läufe verwirft 57 und 58 % der Überarbeitungen (Mehrfachfassungen); die Regel „erste Fassung“ liegt im Worktree.
- Immer „insufficient“ zu antworten ergäbe 0,735 (147 von 200 sind Fehlschlüsse); das Paper nennt 79,0 mit Llama-2.

Offen daraus:

- Von Max zu entscheiden: Wiederholungszahl der Hauptmessung.
- Von Max zu entscheiden: höheres Budget für gpt-oss und DeepSeek, damit Prämissen nicht an der Denkspur scheitern (ändert die Einstellungen gegenüber diesen Läufen).
- Der Ausfalleintrag einer leeren Überarbeitung (`revision_empty`, 36 Fälle in vier Läufen) hat kein Feld `finish_reason`; ob auch dort das Budget ausging, ist nicht erfasst. Nicht behoben.
- Kein Lauf mit dem Leser „erste Fassung“ und einem Modell; keine Ursachenprüfung der Streuung (einzeln gegen vier parallel).

### Nebenfund

- ~~`stagekit/run/pins.py` nennt Stufennamen von Themen im Kern~~ — behoben am 7.12. (`89633a0`): Jedes Thema nennt seine Stufen, deren Ergebnisse ein anderer Lauf übernehmen darf, selbst (`PUBLISHER_STAGE_TYPES` am Themenmodul); mit `stagekit_casa` allein lassen sich die beiden CASA-Ergebnisse festhalten. fallacy-detection nennt seine sieben (dort `7269fffe`), `scripts.pin --list` zeigt 44 Einträge, keiner defekt.
- ~~`BASELINE_PREDICTION_STAGES` in `stagekit/run/pins.py` nennt vier Stufennamen aus fallacy-detection~~ — behoben am 7.12.: Auch diese Liste steht jetzt am Themenmodul; ein Projekt mit eigenen Baseline-Stufen nennt sie dort und kann deren Vorhersagen unter `baseline.predictions` festhalten. In fallacy-detection geprüft: alle 18 festgehaltenen Baseline-Läufe bieten dieselbe Datei mit derselben Prüfsumme an wie ihr Eintrag, darunter die sechs mit dem alten Stufennamen `ex_combined_binary`.

## Parallelität am vLLM-Proxy — Durchsatz gemessen am 8./9.12., Betriebswert offen

Das vLLM-Backend begrenzt auf 8 gleichzeitige Anfragen (`stagekit/models/backends/vllm_backend.py:68`), bis gemessen ist, ob die Antworten von der Parallelität abhängen. Befund vom 8.12.: Sie schwanken schon bei gleichbleibend 4 Anfragen. Gemessener Durchsatz vom 7.12. (`/Users/max/projects/argmining27-paper/experiments/explore/runs.tsv`, Paarvergleich, Token je Sekunde bei 1 / 8 / 32 Anfragen): DeepSeek-R1 32B 58 / 330 / 1024, gpt-oss 210 / 942 / 2453; bei 32 ist die Grenze nicht erreicht. Vorhaben, nach den BIG-bench-Läufen und auf Ansage:

- ~~Für alle Modelle die Stufen 32, 64, 128, 256 messen~~ — gemessen in der Nacht vom 8. auf den 9.12. (Tabelle unten); die 14B-Originalgewichte am 9.12. vormittags wiederholt.
- Einschränkung der Durchsatztabellen, gefunden am 9.12.: Das Messskript öffnet die ersten Verbindungen einer Stufe im Abstand von 0,1 s (`CONNECTION_STAGGER_S` in `/Users/max/projects/argmining27-paper-throughput/experiments/explore/vllm-throughput.py:76`) und zählt diese Anlaufzeit mit. Bei kurzen Aufrufen bestimmt sie die Rate: Llamas Paarvergleich brauchte bei 256 Anfragen 31,3 s, davon 25,5 s Anlauf, bei 32 Anfragen 3,9 s, davon 3,1 s; ein Aufruf dauert 0,1 bis 0,7 s, es waren also nie 32 oder mehr zugleich unterwegs. Die Spalten „Paarvergleich“ schneller Modelle (Llama, Gemma) und Llamas Erzeugung sagen deshalb nichts über die Stufe; „lohnt bis“ gilt dort nicht. Behoben am 9.12. abends (Skript-Commits `5ea0429` und `931b3cd` im Worktree: alle Verbindungen starten zugleich, der Servername wird einmal je Lauf aufgelöst) und neu gemessen, Proxy jetzt auf `gammaweb08`, Aufrufe je Minute bei 32 / 64 / 128 / 256: Gemma Erzeugung 140 / 209 / 187 / 181, Paarvergleich 1 254 / 2 206 / 1 361 / 1 372 (Lauf `2026-12-09T19-36-18_f08e`, beides lohnt bis 64); Llama Paarvergleich 13 843 / 19 641 / 19 002 / 19 934, Erzeugung 175 / 257 / 1 016 / 623 (Lauf `2026-12-09T19-43-26_de10`; die Erzeugungswerte springen und wichen eine halbe Stunde vorher ab, 417 / 552 / 482, nicht belastbar). Die Zähler des Servers (`GET /metrics` am Proxy seit counterfactual-worlds `a21e40e`) zeigten bei Stufe 256 tatsächlich 256 laufende Anfragen. Die Tabellenzeilen von gpt-oss und DeepSeek sind nicht neu gemessen; dort ist ein Aufruf viel länger als der Anlauf.
- Llama-3.2-3B (`llama32-3b`, Originalgewichte, am Proxy seit 9.12. mit `HF_TOKEN` aus `~/.hf_token`): drei BIG-bench-Läufe mit 4 Anfragen am 9.12., je 4 Minuten, fehlerfrei. Trefferquote 0,655 / 0,655 / 0,650, Urteile für 174 / 174 / 173 Argumente; das Modell verweigert 107 bis 118 von 692 Überarbeitungen (`revision_refusal`). Offen: ob ein Systemprompt oder eine andere Formulierung die Weigerungen senkt (README von stagekit-testing, „Three full runs of Llama-3.2-3B on BIG-bench-LFD“).
- Offen, Entscheidung von Max: `max_safe_workers` auf einen Betriebswert setzen. Stand 9.12.: Je Modell drei BIG-bench-Läufe mit 100 Anfragen liefen fehlerfrei und brauchten höchstens die halbe Zeit (DeepSeek 19 bis 25 min, gpt-oss 6 bis 11, Gemma 4 bis 10). Gemma: kein Unterschied zu den drei Läufen mit 4 Anfragen (Trefferquote 0,750 bis 0,770 gegen 0,765 bis 0,775). gpt-oss: bei 100 enden in allen drei Läufen weniger Prämissen ohne Kontexte (14 bis 18 gegen 29 bis 30), Trefferquote 0,640 bis 0,680 gegen 0,600 bis 0,635; Ursache unbekannt. DeepSeek: Trefferquote bei 100 unter jedem Lauf mit 4 (0,665 bis 0,700 gegen 0,720 bis 0,730); die Urteilswechsel zwischen 100 und 4 (26 bis 46, Median 38) liegen am oberen Rand der Wechsel innerhalb einer Einstellung (17 bis 36). Nicht getrennt: Alle Läufe mit 4 liefen am 8.12., alle mit 100 am 9.12.; ein Lauf mit 4 am selben Tag wie die 100er fehlt. Folge bis dahin: Zahlen eines Vergleichs mit einer festen Anfragenzahl messen und sie nennen, nie mischen. Der Lauf nennt seine Grenze über `run.py --vllm-max-safe-workers` in stagekit-testing, der Standard 8 hier ist unverändert.
- DeepSeek-R1-Distill-Qwen-14B als schnellerer Ersatz: zwei Einträge in `/Users/max/projects/counterfactual-worlds/infra/vllm-swap/swap-models.toml` (`deepseek-r1-qwen14b` Originalgewichte 29,5 GB, `deepseek-r1-qwen14b-awq` 4 Bit 10,0 GB; Commit `1c6e783` dort), seit dem 8.12. abends auf dem Cluster. Welche der beiden Fassungen ins Paper geht, entscheidet Max.

Messung: Skript `experiments/explore/vllm-throughput.py --levels 32 64 128 256` im Worktree `/Users/max/projects/argmining27-paper-throughput` (Commit `f1499d9`), ein Durchgang je Stufe, Läufe unter `experiments/explore/runs/` dort. Erzeugung von Szenarien (lange Antwort), Ausgabe-Token je Sekunde; „lohnt bis“ ist die höchste Stufe, die die Rate noch um mindestens 10 % hebt:

| Modell                    | Lauf                       | 32    | 64    | 128   | 256   | lohnt bis                                                   |
|---------------------------|----------------------------|-------|-------|-------|-------|-------------------------------------------------------------|
| `gemma3-27b-int4`         | `2026-12-08T22-42-31_007b` | 928   | 1 233 | 1 274 | 1 297 | 64                                                          |
| `gpt-oss-vllm`            | `2026-12-08T22-49-58_e8e3` | 1 993 | 3 275 | 4 858 | 6 865 | 256 und mehr                                                |
| `deepseek-r1-qwen32b-awq` | `2026-12-08T23-05-36_ffc7` | 616   | 935   | 1 093 | 1 031 | 128                                                         |
| `deepseek-r1-qwen14b-awq` | `2026-12-08T23-49-33_255e` | 1 372 | 1 624 | 2 336 | 2 266 | 128                                                         |
| `deepseek-r1-qwen14b`     | `2026-12-09T10-09-34_e34d` | 624   | 901   | 1 083 | 1 186 | 128                                                         |
| `llama32-3b`              | `2026-12-09T13-39-15_cd15` | 2 526 | 3 573 | 2 623 | 5 362 | 64 (Werte schwanken, Messung dauerte je Stufe nur Sekunden) |

Paarvergleich (kurze Antwort), Aufrufe je Minute:

| Modell                    | 32    | 64    | 128   | 256   | lohnt bis                    |
|---------------------------|-------|-------|-------|-------|------------------------------|
| `gemma3-27b-int4`         | 1 090 | 1 298 | 1 151 | 1 100 | 64                           |
| `gpt-oss-vllm`            | 216   | 413   | 590   | 763   | 256 und mehr                 |
| `deepseek-r1-qwen32b-awq` | 116   | 118   | 123   | 102   | 64                           |
| `deepseek-r1-qwen14b-awq` | 124   | 195   | 183   | 137   | 64                           |
| `deepseek-r1-qwen14b`     | 70    | 129   | 142   | 128   | 64                           |
| `llama32-3b`              | 2 455 | 2 510 | 2 453 | 2 453 | 32 (auf allen Stufen gleich) |

- gpt-oss ist bei 256 nicht gesättigt (von 128 auf 256 noch +41 % bei der Erzeugung); wo seine Grenze liegt, ist nicht gemessen.
- Die 4-Bit-Fassung des 14B-DeepSeek ist bei der Erzeugung 2,1- bis 2,2-mal so schnell wie der 32B (128 und 256 Anfragen), im Paarvergleich bei 64 Anfragen 1,7-mal.
- Die 14B-Originalgewichte sind am 9.12. ab 10:09 neu gemessen; der Lauf der Nacht (`2026-12-09T00-18-40_652f`) gilt nicht, weil der Laptop währenddessen zugeklappt war (Zeitüberschreitung bei 128 Anfragen im Paarvergleich, labkit: `ServedInstrumentChanged`). Die Originalgewichte sind bei der Erzeugung halb so schnell wie die 4-Bit-Fassung (1 083 gegen 2 336 Token je Sekunde bei 128 Anfragen) und im Paarvergleich bei 64 Anfragen bei zwei Dritteln (129 gegen 195 Aufrufe je Minute).
- Leere Antworten gab es in allen Läufen der drei Denkspur-Modelle vereinzelt (höchstens 6 von 512 Aufrufen, gpt-oss bei 256); warum, ist hier nicht angesehen.
- Bei 256 enthält die Zeit 25,5 s für das gestaffelte Öffnen der Verbindungen; die Raten dort sind dadurch etwas zu niedrig.

## Umzug der Themenpakete in ein eigenes Repo `stagekit-topics` — entschieden, nicht begonnen

Entschieden von Max am 8.12.: stagekit wird reines Framework; `stagekit_casa` und `stagekit_jeong` ziehen zusammen in ein zweites Repo `stagekit-topics`, mit ihrer Git-Geschichte. Umsetzen, sobald die neun BIG-bench-Läufe durch sind (`/Users/max/projects/stagekit-testing/stability/runs-3x.tsv`, neun Zeilen), und vor dem ersten registrierten Lauf im Paper-Labor. Reihenfolge:

1. Die fünf geteilten Helfer (`count_reasons`, `failure_of`, `skip_metrics`, `given_parts`, `given_context`) aus `stagekit_casa` ins Framework verschieben; beide Pakete importieren sie von dort.
2. Neues Repo lokal mit Geschichte anlegen: Pakete, ihre Tests (`tests/test_casa_*.py`, `tests/test_jeong_*.py`), Testdaten (`tests/fixtures/casa/`), README-Abschnitte, der Zusatz `casa` aus `pyproject.toml`; dazu die Angabe, gegen welchen stagekit-Stand es geprüft ist.
3. In stagekit die Pakete, Tests und Einträge entfernen (`git rm`); die Tests beider Repos grün.
4. Nutzer umstellen: `/Users/max/projects/stagekit-testing` (Installation), `/Users/max/projects/fallacy-detection` (eigene Jeong-Stufen durch das Paket ersetzen), Hinweis an die Sitzung im Paper-Labor (zwei Stände in `requirements.txt`).
5. Bei Max: Repo auf GitHub anlegen und erster `git push`.

## Themenpaket `stagekit_jeong` — gebaut am 8.12., nicht gelaufen

Entschieden von Max am 8.12.: CASA und die Kette nach Jeong, Jang & Park (2025) kommen als Pakete aus stagekit ins Paper-Labor `/Users/max/projects/argmining27-paper`, nicht als Kopie. Das Paket hat drei Stufen (`jeong_augment`, `jeong_query`, `jeong_classify`) und zwei Varianten (`cg` Gegenargument, `ex` Erklärung); Beschreibung und Beispiel-Pipeline in `README.md`. Die Prompts sind aus `/Users/max/projects/fallacy-detection/src/prompts/explanation/` übernommen (gerenderter Text unverändert) und per Prüfsumme festgehalten. Ein Hintergrundfeld der Daten (`background_field`) steht vor den Prämissen (Max, 8.12.: manche Daten haben eines). Geprüft: 39 Tests in `tests/test_jeong_stages.py` und `tests/test_jeong_topic.py`; drei absichtliche Fehler in `stages.py` machten je einen Test rot. Offen:

- Kein Lauf mit einem Modell; er beginnt auf Ansage.
- `/Users/max/projects/fallacy-detection` hat noch seine eigenen Stufen (`ex_query_generate`, `cg_query_generate` …). Umstellen auf das Paket und dort löschen, damit die Kette eine Heimat hat; erst wenn die BIG-bench-Läufe durch sind, weil dafür `pip install -e` in der gemeinsamen Umgebung nötig ist.
- `stagekit_jeong/stages.py` importiert fünf Helfer aus `stagekit_casa` (`count_reasons`, `failure_of`, `skip_metrics`, `given_parts`, `given_context`), die nicht CASA-eigen sind. Sie gehören ins Framework; verschieben erst nach den BIG-bench-Läufen (Sperre für `stagekit_casa/`).
- Umgebungen, die stagekit editierbar installiert haben, kennen das neue Paket erst nach `pip install -e . --no-deps` (hier in `.venv` gemacht; in `/Users/max/projects/stagekit-testing/.venv` nicht, dort laufen Läufe).
- Einbindung ins Paper-Labor (stagekit in `requirements.txt`, Themenliste, Bereich 05) macht die Sitzung, die dort den Plan führt.

## Versuche je Aufruf und verlorene Aufrufe — im Kern seit 10.12., das Paper-Labor stellt noch um

Wunsch aus dem Paper-Labor (`/Users/max/projects/argmining27-paper`). Max hat am 2026-12-10 entschieden, nicht auf dessen Probelauf zu warten: Die Änderung ist ohnehin nötig. Gebaut und mit Ersatzantworten geprüft; **gegen ein echtes Modell und einen echten Infrastrukturfehler noch nicht gelaufen** (am Proxy maß zur selben Zeit eine andere Sitzung).

Was jetzt im Kern steht:

- **Getrenntes Budget.** Die Wiederholschleife (`stagekit/models/base.py`, `_execute_llm_call`) zieht bis zu `meta.max_retries + 1` Antworten des Modells. Ein Infrastrukturfehler (abgewiesene Verbindung, Zeitlimit, Serverfehler) hat keine Antwort gebracht und verbraucht keine; er hat eine eigene Grenze, `meta.max_infrastructure_retries` (nicht gesetzt: so viele wie `meta.max_retries`). Die Wartezeit wächst mit den Infrastrukturfehlern, nicht mit den Antworten.
- **Ausgang je Versuch.** `LLMCallResult` trägt `attempt_outcomes`, `answers_drawn`, `answers_allowed`, `infrastructure_errors` und die Eigenschaft `outcome`: „answered“, „unreadable“, „truncated“, „empty“ (alle erlaubten Antworten kamen, keine war lesbar) oder „lost“ (Antworten fehlen wegen Infrastrukturfehlern). Die zwei Regeln stehen in `stagekit/models/outcomes.py` (`answer_outcome`, `call_outcome`).
- **Verlorener Paarvergleich.** `pairwise_choice` entscheidet „verloren“ über `outcome` und bricht dort weiter ab; mit `skip_lost_calls: true` schreibt die Stufe eine Zeile mit `outcome` „lost“ und läuft weiter. Jede Zeile trägt `outcome`, `attempt_outcomes`, `answers_drawn`, `infrastructure_errors`.
- **Themenpakete.** Die Skip-Zeilen von `stagekit_jeong` und `stagekit_casa` tragen dieselben vier Felder neben `error_type` und `error` (`stagekit_casa/checks.py`, `failure_of`).

Verhalten, das sich dadurch ändert: Ein Aufruf mit Infrastrukturfehlern zwischen unlesbaren Antworten zieht jetzt alle erlaubten Antworten, statt früher zu enden. Ein Aufruf, dessen letzter Versuch eine unlesbare Antwort war, dem aber Antworten fehlen, heißt im Paarvergleich jetzt „lost“ statt „unlesbar“.

Offen:

- ~~Paper-Labor umstellen~~ — erledigt am 10.12. im Paper-Labor (dort Commit nach `7f464f2`, „Attempt handling now comes from stagekit“): `attempt_log.py`, die Regelkopien und `ScenarioComparison` sind entfernt, `pairwise_choice` läuft mit `skip_lost_calls`, 171 Tests dort grün auf Ersatzantworten. Geklärt: Das Labor setzt `meta.max_infrastructure_retries=2` je Aufruf (statt zweimal je Antwort); die direkte Frage und die Likelihood-Frage sind dort stagekit-Stufen und lesen `attempt_outcomes` aus `LLMCallResult`. Eine Beobachtung von dort: Die Skip-Zeilen der Themenpakete tragen den Ausgang nur für ausgefallene Aufrufe; Infrastrukturfehler, die ein späterer Versuch ausgeglichen hat, lassen sich bei Jeong und CASA je Lauf nicht zählen (dazu der Punkt „Zählung im Laufbericht“).
- **Echter Lauf:** ein Durchgang mit einem echten Modell, bei dem ein Infrastrukturfehler vorkommt (etwa ein Modellwechsel am Proxy mitten im Lauf), und die Zeilen ansehen.
- **Zählung im Laufbericht:** `llm_stats` zählt Wiederholungen und Fehlerarten wie bisher, aber nicht die Aufrufe je Ausgang. Ob das gebraucht wird, zeigt der Probelauf des Labors.

## Dritte Antwort „gleich“ im Paarvergleich — Auftrag vom 2026-12-13, gebaut am 2026-12-13

Stand (Claude, 2026-12-13, auf Ansage von Max): Die Punkte 1, 3, 4 und 6 unten sind gebaut. `pairwise_choice` schreibt für den Buchstaben „TIE“ in beiden Reihenfolgen `chosen` gleich `"tie"` und zählt sie in den Metriken unter `ties`; jeder Buchstabe außer A, B, TIE bricht die Stufe mit der Zeilen-ID ab, statt als Platz B zu zählen (`stagekit/stages/pairwise.py`, `chosen_option`). Die Faltung des Rangmodells lehnt eine Zeile mit `"tie"` ab; sie hätte sie sonst als Niederlage der ersten Option gezählt (`stagekit/analysis/bradley_terry.py`, `fold_orders`). Abweichend vom Auftrag, Vorschlag von Claude, von Max nicht eigens bestätigt: kein Schalter `allow_tie` (Punkt 2), weil der gewählte Parser schon bestimmt, ob „TIE“ vorkommen kann, und die Parser des Kerns es nie liefern; kein dritter Parser im Kern (Punkt 5), das Labor registriert seinen. Geprüft mit Ersatzantworten (`tests/test_pairwise.py`, `tests/test_bradley_terry.py`), nicht an einem Modell. Offen: Push, danach hebt das Labor seinen Pin.

Der Auftrag, wie er kam:


Wunsch aus dem Paper-Labor (`/Users/max/projects/argmining27-paper`, dort `TODO.md`, „Notiert, nicht geplant“, Punkt 11). Max hat am 2026-12-13 entschieden: Der Vergleichsprompt des Szenarienverfahrens bekommt neben A und B eine dritte Antwort, „TIE“ (keines der beiden Szenarien ist wahrscheinlicher), und das Verfahren läuft damit als eigenes Experiment auf `hong-main` und `scenario-pairs`. Die gespeicherten Szenarien des Hauptlaufs werden wiederverwendet, nur die Vergleiche werden neu gefragt. Ein „TIE“ zählt im Stützungswert als halber Sieg für jede Seite.

Das Problem im Kern: `pairwise_choice` kennt nur zwei Antworten. `chosen_option` (`stagekit/stages/pairwise.py:69`) gibt für jeden Buchstaben, der nicht „A“ ist, die Option auf Platz B zurück. Liefert ein Parser `{"letter": "TIE"}`, schreibt die Stufe heute still eine Zeile mit `chosen` gleich der B-Option. Ein Unentschieden würde also als Sieg einer Seite gezählt, ohne Fehler.

Zu bauen:

1. **`chosen_option` liest drei Werte und lehnt jeden anderen ab.** „A“ und „B“ wie bisher; für ein Unentschieden ein eigener Wert in `chosen` (Vorschlag: `"tie"` neben `"first"` und `"second"`); jeder andere Buchstabe ist ein `ValueError` mit der Zeilen-ID. Der Wert für das Unentschieden in `letter` ist festzulegen (Vorschlag: `"TIE"`, wie das Labor ihn liest).
2. **Die Stufe sagt, welche Antworten sie erwartet.** Ein Schalter in der Stufenkonfiguration (Vorschlag: `allow_tie: true`, Vorgabe aus); ohne ihn bleibt ein Parser-Ergebnis „TIE“ ein Fehler, damit eine bestehende Pipeline nicht unbemerkt eine dritte Antwort bekommt. `check_stage_config` prüft den Schalter.
3. **Zählung in den Metriken der Stufe.** Neben `unreadable` die Zahl der Unentschieden.
4. **`bradley_terry` prüfen.** Die Stufe liest `chosen` aus den Zeilen. Entweder sie lehnt Zeilen mit Unentschieden ab, oder sie zählt sie nach einer festgelegten Regel; still übergehen darf sie sie nicht.
5. **Kern-Parser.** `ab_letter` und `ab_letter_required` (`stagekit/parsers/answers.py`) bleiben bei zwei Buchstaben. Ob der Kern einen dritten Parser für A, B, TIE bekommt oder das Labor seinen eigenen mitbringt, ist offen; das Labor hat den Leser schon (`lib/comparison.py`, `read_choice`: nur das bloße Wort TIE, sonst wie beim Buchstaben).
6. **Tests.** Je ein Fall mit Ersatzantworten: „TIE“ mit Schalter gibt eine Zeile mit `chosen` „tie“; „TIE“ ohne Schalter bricht ab; ein unbekannter Buchstabe bricht ab; beide Reihenfolgen (`lr`, `rl`) geben für „TIE“ denselben Wert.

Was das Labor danach selbst tut (nicht Teil dieses Auftrags): Parser `scenario_choice` mit `read_choice` registrieren, `score_rows` (`lib/argmining_topic/stages.py`) auf die Regel „halber Sieg“ umstellen (`support_score.share_with_ties_as_half` ist gebaut), stagekit-Pin heben, eigenes Protokoll.

Nicht nötig für den ersten Teil des Experiments: Der Vergleich vorgegebener Szenarien (`experiments/01-comparison-with-tie-answer` im Labor) ruft das Modell ohne stagekit auf und kann vorher laufen.

## Notiert, nicht geplant

### Probe aus einem zweiten Projekt, 7.12.

`/Users/max/projects/stagekit-testing` installiert stagekit mit CASA-Extra und lässt CASA mit einem Modell laufen; was dort lief, steht in dessen `README.md`. Offen daraus:

- Das `codex_cli`-Backend ist nicht darauf geprüft, ob `codex exec` die Nutzerdatei `~/.codex/AGENTS.md` mitschickt, so wie das Claude-CLI es mit `~/.claude/CLAUDE.md` tat (`NOTES.md`, 2026-12-07).

### Beim Benutzen aus `stagekit-testing` aufgefallen (7./8.12.), nicht behoben

- ~~Es fehlt eine Betriebsart „nicht lesen, aber schreiben“~~ — falsch, berichtigt am 8.12.: Dafür gibt es `meta.prompt_nbr` (Achse `prompt_nbrs` im Experiment). Jede Nummer hat im Cache-Eintrag ihren eigenen Platz, ein Wiederholungslauf mit Nummer 2 bekommt also neue Antworten, behält sie bei einem Abbruch und übernimmt keine aus Lauf 1 (`stagekit/models/base.py:262`, gelesen, nicht mit einem Modell ausprobiert). Die BIG-bench-Läufe vom 7./8.12. liefen stattdessen ohne Cache (`run.py --fresh-answers` in stagekit-testing) und fangen bei einem Abbruch von vorn an; das Startskript dort sollte die Laufnummer als `meta.prompt_nbr` durchreichen.
- Der Verneiner meldet selbst „Sentence not supported. Output might be arbitrary.“ (Log der BIG-bench-Läufe, 8.12.). `casa_intervene` zählt diese Warnung nicht. Entschieden von Max am 8.12.: mit erfassen, sonst nichts ändern — also eine Kennzahl je Lauf, wie oft der Verneiner so gewarnt hat, und der betroffene Satz in `flagged_negations`; der Satz wird weiter benutzt wie im Original (`github.com/xxxiaol/CASA`, `code/claim_extraction.py`, Stand 2024-02-26: vier Zeilen, keine Prüfung, keine Zählung). Umsetzen erst nach den BIG-bench-Läufen.
- `casa_estimate` fragt bei jedem Lauf huggingface.co nach dem NLI-Modell, obwohl es im lokalen Cache liegt (Log: `GET https://huggingface.co/api/models/facebook/bart-large-mnli`). Auf einem Knoten ohne Internet ist das Verhalten nicht geprüft.
- Wählt die Konfiguration die Chat-Leser, stehen die beiden Standard-Leser von `casa_intervene` (`uses_parsers`) trotzdem im Instrument-Abbild und in der Laufkennung, obwohl der Lauf sie nicht benutzt. Entschieden von Max am 8.12.: Das Abbild nennt nur die benutzten Leser; die Kennung der Chat-Läufe ändert sich dadurch. Umsetzen nach den BIG-bench-Läufen.
- Ein Aufruf, der nach ausschließlich leeren Antworten endgültig scheitert, meldet weiter `finish_reason: unknown` (`stagekit/models/base.py`, Fehlerpfad nach der Schleife). Entschieden von Max am 8.12.: Der letzte Versuch behält Abbruchgrund und Rohantwort, auch wenn sie leer ist. Umsetzen nach den BIG-bench-Läufen.
- Ein Projekt braucht ein eigenes Startskript; das von fallacy-detection hat 300 Zeilen, das Testprojekt kam mit 70 aus. Ein kleines mitgeliefertes Kommando (prüfen, laufen lassen) würde den Einstieg für ein zweites Projekt verkürzen.

### Worktree `fixes-from-testing` (8.12.), in `main` seit `ee19fbe`

Übernommen am 8.12. nach den BIG-bench-Läufen, 733 Tests grün. Worktree und Zweig sind am 8.12. entfernt, `main` ist bis `2cbc4b9` auf `origin`. `run.py` in stagekit-testing reicht seit 8.12. die Laufnummer als `meta.prompt_nbr` durch (`--prompt-nbr`).

Vorbereitung der Hauptmessung, entschieden von Max am 8.12.: finale Leserregeln für alle Modelle einschließlich „erste Fassung“ (Gemmas bisherige Läufe sind Diagnose), Abbruchgrund auch bei nicht lesbaren Überarbeitungen (`2cbc4b9`), Budget 8192 für gpt-oss und DeepSeek, drei unabhängige Läufe je Modell. Prüflauf auf vier Argumenten (`/Users/max/projects/stagekit-testing/stability/check_prompt_nbr.sh`, Tabelle `check-prompt-nbr.tsv` daneben, 8.12. 14:14, alle fünf Läufe Exit 0):

- Neue Prompt-Nummer: 0 von 24 Antworten aus dem Cache. Dieselbe Nummer noch einmal: 24 von 24, Urteile und Überarbeitungen identisch. Zwei verschiedene Nummern geben verschiedene Antworten.
- Der Server nimmt 8192 bei gpt-oss und DeepSeek an. Bei gpt-oss fiel trotzdem in einem der zwei Läufe eine Prämisse mit `finish_reason: length` und leerer Antwort aus: Das höhere Budget beseitigt diese Ausfälle nicht sicher.
- Gemma mit dem neuen Leser: 18 von 18 Einheiten, 4 von 4 Urteile, 6 Überarbeitungen als erste von mehreren Fassungen gelesen, kein Ausfall.

Nicht gestartet: die drei Läufe je Modell auf BIG-bench-LFD (`stability/bigbench_repeats.sh stability/runs-3x.tsv 3`); sie beginnen auf Ansage von Max. Der Text darunter ist der Stand vor der Übernahme.

`/Users/max/projects/stagekit-fixes` (eigener Worktree, eigene `.venv`), vier Commits, 733 Tests grün. Erst nach den BIG-bench-Läufen in `main` übernehmen (`git merge fixes-from-testing`), weil die Läufe den Code aus diesem Checkout laden:

- `bfe95ff`: Ein Aufruf, der nur an leeren Antworten scheitert, behält den Abbruchgrund.
- `9dac0a0`: Das Instrument-Abbild nennt nur die Leser, die ein Lauf benutzt; die Kennung aller gespeicherten Läufe mit Chat-Lesern ändert sich damit.
- der vierte Commit: Von mehreren Fassungen einer Umschreibung liest der Chat-Leser die erste (entschieden von Max am 8.12., Regel für alle Modelle, Auswahl nach Reihenfolge; Leser-Kennung `casa_revision_chat_v2`). An den gespeicherten Antworten gezählt: Gemma 105 von 108 gelesen statt 51, davon 54 als erste von mehreren; bei gpt-oss, DeepSeek und Haiku greift die Regel in keinem Fall. Abweichung vom veröffentlichten Verfahren, im Paper zu nennen; Gemmas erste Fassung ist meist die zurückhaltendste („Subtle Integration“). Mit einem Modell noch nicht gelaufen.
- der dritte Commit: `casa_intervene` zählt die Warnung des Verneiners (`negation_warned_stages`, `negation_warned_conclusions`, `negator_warned` im Artefakt). Auszählung mit dem echten Verneiner: BIG-bench-LFD 6 Warnungen in 438 Textstücken, alle bei unveränderten Verneinungen; Climate 144 in 516, davon 128 unverändert und 16, die bisher kein Zähler fand („as viewed from space“ → „As None view from space.“).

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
