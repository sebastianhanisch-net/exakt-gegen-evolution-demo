# Exakt gegen Evolution: wie viel der Pareto-Front findet NSGA-II? – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-exakt-gegen-evolution-demo.streamlit.app/)**
Stück der Reihe **mehrziel** in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Beim zweikriteriellen 0/1-Rucksack (erfundene Sendungen mit Ladevolumen,
Erlös und Pünktlichkeitsgewinn, beide maximiert) ist die Pareto-Front **exakt berechenbar** (dynamische Programmierung nach Nemhauser und Ullmann). Die Demo nimmt diese Front als Wahrheit und zählt, wie viele ihrer Punkte
**NSGA-II** und **MOEA/D** (eigene Fassungen, gleiche Reparatur, gleiches Archiv, in Auswertungen gezählt, auf anderen Instanzen abgestimmt) in ihrem Archiv haben. Veröffentlichte Nachbarn, in denen die Verfahren selbst stehen:
[`multicriteria-demo`](https://github.com/sebastian-hanisch/multicriteria-demo),
[`nsga2-demo`](https://github.com/sebastian-hanisch/nsga2-demo) und [`moead-demo`](https://github.com/sebastian-hanisch/moead-demo); hier steht der Vergleich mit der exakten Front.

Das Repository gehört zu `github.com/sebastianhanisch-net/exakt-gegen-evolution-demo`; die App-Adresse lautet `sebastianhanisch-exakt-gegen-evolution-demo`.
Alle Daten sind erfunden; das Anwendungsbeispiel ist Ladungsplanung. Die Demo gibt keine Empfehlung für den Einsatz eines Verfahrens.

## Warum dieses Problem

Wer nur eine Evolution laufen lässt, weiß nicht, wie viel der Front fehlt: das Archiv sieht plausibel aus. Beim Rucksack mit zwei Zielen und ganzzahligen Werten lässt sich bei Werten bis 100 und Gewichten 1 bis 20 die ganze Front bis n = 70 in unter einer Sekunde
exakt bestimmen (bei n = 150 in 17,1 bis 19,1 s; nur wenige Instanzen gemessen, eigene Python-Fassung; die DP wächst mit dem Wertebereich); dann ist „wie viel fehlt“ eine Zählung und keine Schätzung. Die Kernfrage der Demo: **Wie viele Punkte der exakten Front findet die Evolution in welcher Zelle, wo fehlen sie, was bringt mehr Budget
oder eine andere Einstellung, und wann ist die exakte Rechnung die billigere?**

## Modell

Gewichte (Ladevolumen) `w = 1 + below(20)`, Erlös `p1 = 1 + below(R)`; Pünktlichkeitsgewinn `p2` unabhängig (`unc`), gegenläufig (`neg`: `p2 = clip(R + 1 − p1 + Rauschen)`, Rauschen gleichverteilt in ±R/10) oder gleichläufig
(`pos`, nur Gegenprobe); Kapazität = halbe Gesamtmenge (abgerundet). Zufall: SplitMix64 mit Zufalls-Seed (`egv_rng.py`, Kopie des Vorlagen-Moduls, im Test gegen den gespeicherten Hash und Referenzwerte geprüft). Formeln stehen im 📐-Expander der App.

## Methodik

* **Wahrheit:** Nemhauser–Ullmann-DP (Zustand = Volumen, Erlös, Pünktlichkeit; „DP-Zustände“). Gegenproben im Test: Aufzählung (n ≤ 20), ε-Constraint mit HiGHS (zweistufig, `mip_rel_gap=0`, im Handbeispiel 17 Aufrufe), LP für „unterstützt“.
* **Evolution:** NSGA-II (nichtdominierter Rang, Crowding-Distanz; Abweichung: gleiche Zielvektoren stehen nur einmal in der Population) und MOEA/D (Tschebyscheff, Abweichungen durch die Archivspannweite geteilt; Nachbarschaft mit Wahrscheinlichkeit 0,9, sonst ganze Population, nach K. Li eine spätere Variante; weitere Abweichungen: alle Kinder einer Generation entstehen zuerst, und jedes ersetzt höchstens zwei Lösungen); binäre Kodierung, gleichmäßige Kreuzung (0,9), Bit-Mutation mit Rate Faktor/n, Reparatur: Sendungen mit dem kleinsten gewichteten Nutzen je Volumen
  fliegen zuerst raus; Archiv aller gesehenen nichtdominierten Vektoren; **Zähleinheit: Auswertungen** (Anfangspopulation eingeschlossen). **Gefunden** = Frontpunkt steht im Archiv.
* **Abstimmen und Messen getrennt:** Raster (NSGA-II: 5 Populationsgrößen × 5 Mutationsfaktoren; MOEA/D: 7 Paare aus Population und Nachbarschaft × 5 Mutationsfaktoren) auf Instanzen 30000.. und Zufalls-Seeds 9000.. (4 Instanzen × 3 Zufalls-Seeds je Zelle,
  Rauschen des Scores nicht gemessen); Messung auf Instanzen 40000.. und Zufalls-Seeds 500000... Aussagen über Unterschiede gepaart je Instanz (Instanz-Mittel über die Zufalls-Seeds, Differenz, Standardfehler über die Instanzen; „Unterschied“ = z über 2).
* **Stichproben nie gemischt:** S1 (Tabelle A, E1 bis E3), S2 (Budget), S3 (n = 100), S4 (n = 70, 150, 200, 300), S5 (DP-Zeiten), S6 (Auswahl), `pos` (Gegenprobe); jede Tabelle nennt Zähler, Nenner und Verfahren.
* **Eingefroren:** `egv_tables.json` (erzeugt von `tools/egv_make_tables.py`, Entscheidungskriterien im Kopf des Skripts, vor dem Lauf festgelegt); alle Zahlen dieser README außer den Plan-Erwartungen im Abschnitt „Befunde und Korrekturen“ rechnet `tests/test_claims.py` aus den Rohwerten neu.
  Zeiten sind Wanduhr auf einem belasteten Rechner (Verteilungen, keine Konstanten); kein Test hängt an ihnen.

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen: eigene Implementierungen, erfundene Instanzfamilien (Gewichte 1 bis 20, Kapazität halbe Gesamtmenge), Zelle = Familie, Wertebereich R und n; „Anteil“ = gefundene Frontpunkte / Frontpunkte je Lauf.
Jede Zeile gilt nur für ihre Zellen; was nicht gemessen ist (andere Familien, andere Implementierungen, n über 50 mit abgestimmten Einstellungen), ist damit nicht ausgeschlossen.

**Tabelle A (S1: 20 Instanzen × 10 Zufalls-Seeds je Zelle, 20 000 Auswertungen).** Mittel der Instanz-Mittel ± Standardfehler über die 20 Instanzen.

| Zelle | Front (Mittel) | NSGA-II abgestimmt | NSGA-II Standard | MOEA/D abgestimmt | MOEA/D Standard | NSGA-II abgestimmt: Läufe mit ganzer Front |
|---|---|---|---|---|---|---|
| unkorreliert, R = 100, n = 50 | 43,8 | 0,785 ± 0,014 | 0,784 ± 0,014 | 0,633 ± 0,013 | 0,633 ± 0,013 | 0,5 % |
| gegenläufig, R = 10, n = 50 | 43,2 | 0,802 ± 0,018 | 0,804 ± 0,016 | 0,764 ± 0,019 | 0,758 ± 0,016 | 0,0 % |
| gegenläufig, R = 100, n = 30 | 64,8 | 0,920 ± 0,008 | 0,914 ± 0,009 | 0,870 ± 0,013 | 0,873 ± 0,010 | 3,5 % |
| gegenläufig, R = 100, n = 50 | 133,9 | 0,576 ± 0,017 | 0,555 ± 0,019 | 0,535 ± 0,016 | 0,532 ± 0,014 | 0,0 % |

| Frage | Befund (Bedingung im selben Satz) |
|---|---|
| Wie viel der Front liegt im Archiv? | Bei 20 000 Auswertungen (0,10 bis 0,18 s je Lauf bei NSGA-II) liegt der Anteil in den vier Zellen bei 0,576 bis 0,920 (NSGA-II abgestimmt) und 0,535 bis 0,870 (MOEA/D abgestimmt); die ganze Front liegt bei den abgestimmten Einstellungen nur in 0,0 % bis 3,5 % der Läufe vollständig im Archiv (NSGA-II Standard bis 4,5 %). Gegenfall: in der Zelle gegenläufig, R = 100, n = 30 liegen 0,920 im Archiv. |
| NSGA-II gegen MOEA/D? | Gepaart (NSGA-II minus MOEA/D, abgestimmt): 0,152 ± 0,012 (z = 12,3; vorn in 20 von 20 Instanzen), 0,039 ± 0,011 (z = 3,6; 16 von 20), 0,050 ± 0,008 (z = 6,0; 18 von 20), 0,041 ± 0,010 (z = 4,0; 17 von 20). Mit Standard-Einstellung in der letzten Zelle nur 0,023 ± 0,010 (z = 2,4). Das gilt für die eigenen Fassungen in diesen vier Zellen. |
| Hilft Abstimmen? | Abgestimmt minus Standard (Anteil, z): NSGA-II 0,001 (0,1), −0,002 (−0,3), 0,006 (1,9), 0,021 (2,7); MOEA/D 0,000 (0,0), 0,006 (0,6), −0,003 (−0,5), 0,003 (0,4). Nur in einer Zelle liegt NSGA-II über 2 Standardfehlern; in der Zelle unkorreliert, R = 100 ist die abgestimmte MOEA/D-Einstellung die Standard-Einstellung. Die besten Einstellungen liegen in zwei Zellen am Rand des Rasters (NSGA-II Mutationsfaktor 0,1 in der Zelle gegenläufig, R = 100, n = 50; MOEA/D Mutationsfaktor 2,0 in der Zelle gegenläufig, R = 100, n = 30); „Abstimmen bringt wenig“ gilt nur für dieses Raster auf 4 Instanzen × 3 Zufalls-Seeds. |
| Wo fehlen die Punkte? | Fehlender Anteil (NSGA-II abgestimmt, Mittel über die 20 Instanzen): beide Randpunkte 0,615 / 0,610 / 0,285 / 0,853, mittleres Drittel 0,085 / 0,096 / 0,031 / 0,259; bei MOEA/D Ränder 0,613 / 0,713 / 0,375 / 0,860, mittleres Drittel 0,263 / 0,098 / 0,077 / 0,338. In allen acht Kombinationen fehlt das mittlere Drittel seltener als die Ränder. |
| Fehlen nicht unterstützte Punkte häufiger? | Nicht unterstützt minus unterstützt (fehlender Anteil, z): NSGA-II 0,015 (0,7), −0,018 (−0,7), −0,008 (−0,5), 0,105 (4,5); MOEA/D 0,109 (4,2), −0,031 (−0,9), 0,006 (0,3), 0,144 (8,1). Über 2 Standardfehlern liegen drei von acht Kombinationen, bei den übrigen kein Unterschied nachweisbar (unter 2 Standardfehlern). |
| Anteil oder Hypervolumen? | Hypervolumen-Verhältnis (Referenz Nadir − 1) der Instanz-Mittel 0,9771 bis 0,9998 (abgestimmt, beide Verfahren) bei Zell-Mittel-Anteilen 0,535 bis 0,920. Gepaart NSGA-II minus MOEA/D: 0,0038 ± 0,0006 (z = 6,0), 0,0027 ± 0,0006 (z = 4,7), 0,0011 ± 0,0005 (z = 2,2), −0,0005 ± 0,0007 (z = −0,7); in 1, 3, 3 und 7 von 20 Instanzen ordnen Anteil und Hypervolumen die Verfahren verschieden. In der letzten Zelle weist das Hypervolumen keinen Unterschied nach (z = −0,7), der Anteil schon (z = 4,0). |
| Referenzpunkt? | Ein ferner Referenzpunkt (Nadir − 1 − 1,0 Spannweite) ändert das Hypervolumen-Verhältnis der Instanz-Mittel um −0,0080 bis 0,0163, ein mittlerer (− 0,1 Spannweite) um −0,0038 bis 0,0050. Im Handbeispiel (8 Sendungen) kehrt der ferne Referenzpunkt die Rangfolge zweier Mengen um: 269/279 gegen 275/279 beim nahen, 1509/1519 gegen 1435/1519 beim fernen Referenzpunkt. |

**Tabelle B (S2: 8 Instanzen × 5 andere Zufalls-Seeds, abgestimmt; ein Lauf je Zufalls-Seed mit Zwischenständen).** Anteil nach Auswertungen; Zeit je Lauf bei NSGA-II 0,11 bis 0,18 s (20 000) und 1,07 bis 1,82 s (200 000).

| Zelle | NSGA-II 20 000 | 50 000 | 100 000 | 200 000 | ganze Front bei 200 000 | MOEA/D 20 000 | 50 000 | 100 000 | ganze Front bei 100 000 |
|---|---|---|---|---|---|---|---|---|---|
| unkorreliert, R = 100, n = 50 | 0,805 | 0,902 | 0,949 | 0,973 | 50,0 % | 0,656 | 0,808 | 0,877 | 7,5 % |
| gegenläufig, R = 10, n = 50 | 0,821 | 0,933 | 0,972 | 0,989 | 52,5 % | 0,748 | 0,895 | 0,958 | 10,0 % |
| gegenläufig, R = 100, n = 30 | 0,900 | 0,967 | 0,986 | 0,996 | 80,0 % | 0,851 | 0,940 | 0,969 | 25,0 % |
| gegenläufig, R = 100, n = 50 | 0,555 | 0,732 | 0,836 | 0,901 | 0,0 % | 0,522 | 0,685 | 0,790 | 0,0 % |

**Tabelle C (S3: n = 100, R = 100, NSGA-II, 6 Instanzen × 2 Zufalls-Seeds × 2 nicht für n = 100 abgestimmte Einstellungen = 24 Läufe je Familie).** Spanne aller Läufe und Instanz-Mittel ± Standardfehler.

| Familie | Front | DP je Instanz | 20 000 | 100 000 | 500 000 |
|---|---|---|---|---|---|
| gegenläufig | 285 bis 451 | 2,2 bis 4,4 s | 0,01 bis 0,25 (0,087 ± 0,023) | 0,22 bis 0,59 (0,377 ± 0,037) | 0,56 bis 0,85 (0,704 ± 0,022) |
| unkorreliert | 64 bis 166 | 0,6 bis 1,5 s | 0,16 bis 0,52 (0,299 ± 0,038) | 0,43 bis 0,81 (0,636 ± 0,038) | 0,64 bis 0,97 (0,879 ± 0,032) |

**Tabelle C′ (S4, nur Hinweis, keine Standardfehler; gegenläufig, R = 100, NSGA-II, 2 Einstellungen × 2 Zufalls-Seeds je Instanz).**

| n | Instanzen | Front | DP je Instanz | 20 000 | 100 000 | 500 000 |
|---|---|---|---|---|---|---|
| 70 | 2 | 202 bis 212 | 0,7 bis 0,8 s | 0,20 bis 0,39 | 0,54 bis 0,75 | 0,85 bis 0,95 |
| 150 | 2 | 648 bis 697 | 17,1 bis 19,1 s | 0,00 bis 0,01 | 0,01 bis 0,09 | 0,14 bis 0,34 |
| 200 | 1 | 1024 | 50,3 s | 0,00 bis 0,00 | 0,01 bis 0,04 | 0,06 bis 0,15 |
| 300 | 1 | 2004 | 234,2 s | 0,00 bis 0,00 | 0,00 bis 0,01 | 0,00 bis 0,04 |

**Tabelle D (S5: DP-Zeit je Instanz, Wanduhr auf belastetem Rechner; 20 000 Auswertungen derselben Instanzen, abgestimmt, ein Lauf je Instanz; Instanzen 5000..).**

| Familie, n | Instanzen | Front | DP | NSGA-II | MOEA/D | DP / NSGA-II | DP / MOEA/D |
|---|---|---|---|---|---|---|---|
| unkorreliert, 50 | 5 | 29 bis 53 | 0,04 bis 0,07 s | 0,12 bis 0,14 s | 0,42 bis 0,52 s | 0,37 bis 0,51 | 0,09 bis 0,16 |
| gegenläufig, 50 | 5 | 92 bis 173 | 0,14 bis 0,23 s | 0,12 bis 0,14 s | 0,45 bis 0,49 s | 1,09 bis 1,80 | 0,30 bis 0,48 |
| unkorreliert, 100 | 4 | 99 bis 161 | 0,72 bis 1,43 s | 0,14 bis 0,15 s | 0,45 bis 0,49 s | 4,99 bis 9,23 | 1,46 bis 3,15 |
| gegenläufig, 100 | 4 | 271 bis 436 | 2,32 bis 3,64 s | 0,14 bis 0,17 s | 0,50 bis 0,55 s | 14,11 bis 25,13 | 4,26 bis 7,23 |
| gegenläufig, 70 | 2 | 142 bis 250 | 0,61 bis 0,84 s | – | – | – | – |
| gegenläufig, 150 | 2 | 660 bis 771 | 15,51 bis 19,97 s | – | – | – | – |

| Frage | Befund (Bedingung im selben Satz) |
|---|---|
| Wann ist die exakte Rechnung schneller? | Der Maßstab steht immer dabei. (a) Festes Budget 20 000 Auswertungen: bei n = 50 braucht die DP 0,04 bis 0,07 s (unkorreliert) bzw. 0,14 bis 0,23 s (gegenläufig), ein NSGA-II-Lauf 0,12 bis 0,14 s, also DP / NSGA-II 0,37 bis 0,51 bzw. 1,09 bis 1,80; DP / MOEA/D höchstens 0,48. Bei n = 100 ist die Evolution mit diesem Budget schneller (DP / NSGA-II 4,99 bis 25,13), findet aber nur 0,01 bis 0,52 der Front (Tabelle C). (b) Zeit bis zur ganzen Front gegen Zeit bis zu einem Anteil: Bei n = 100 gegenläufig erreicht keine der 24 Läufe nach 500 000 Auswertungen (3,7 bis 4,2 s) die ganze Front; die DP braucht 2,2 bis 4,4 s. Die Einstellungen sind für n = 100 nicht abgestimmt. Die DP ist hier eine eigene Python-Schleife, die Evolution rechnet mit numpy; mit einer kompilierten DP verschieben sich alle Zeitverhältnisse. |
| Was bei großem n? | Wo die DP lange braucht (n = 300, eine Instanz: 234,2 s), ist die Evolution mit festem Budget früher fertig, liefert aber 0,00 bis 0,04 der Front nach 500 000 Auswertungen (7,0 bis 7,2 s); bei n = 150 sind es 0,14 bis 0,34 nach 4,5 bis 5,0 s (DP 17,1 bis 19,1 s). Gemessen sind 1 bis 2 Instanzen, nur Hinweise. |
| Mehr Budget? | NSGA-II abgestimmt (Tabelle B): 20 000 → 200 000 Auswertungen hebt den Anteil von 0,555 auf 0,901 (gegenläufig, R = 100, n = 50) bzw. von 0,805 auf 0,973 (unkorreliert); die ganze Front liegt bei 200 000 in 0,0 % bis 80,0 % der Läufe im Archiv. MOEA/D bei 100 000: 0,790 bis 0,969. |

**Tabelle E (S6: Auswahl aus der Front; n = 50, R = 100, 20 Instanzen je Familie; ε additiv, auf die Spannweite normiert).** Optimum = gierige Intervall-Überdeckung (im Handbeispiel unabhängig nachgerechnet).

| Familie | Front (Mittel) | ε | k optimal | k gleichmäßig nach Rang | Faktor Rang / optimal |
|---|---|---|---|---|---|
| gegenläufig | 144,3 | 1 % | 33,0 | 84,3 | 2,55 |
| gegenläufig | 144,3 | 2 % | 17,8 | 39,1 | 2,19 |
| gegenläufig | 144,3 | 5 % | 7,6 | 14,8 | 1,96 |
| unkorreliert | 44,1 | 1 % | 24,5 | 42,2 | 1,70 |
| unkorreliert | 44,1 | 2 % | 15,1 | 33,1 | 2,21 |
| unkorreliert | 44,1 | 5 % | 7,5 | 14,8 | 2,01 |

Der Mehrbedarf entsteht ohne konstruierte Zacken. Ob die Unregelmäßigkeit der Lücken (Variationskoeffizient im Mittel 1,58 gegenläufig, 0,82 unkorreliert) ihn erklärt, ist uneinheitlich: Spearman-Korrelation bei ε = 1 % −0,18 (gegenläufig), 0,77 (unkorreliert), 0,74 (beide, 40 Fronten): ein Hinweis, keine Ursache.
In der Familie unkorreliert bei ε = 1 % deckelt die Frontgröße das Verhältnis (k nach Rang 42,2 bei Front 44,1), und die Bogenlängenregel erreicht ε in 16 von 20 Fronten für kein k bis zur Frontgröße. Gerade Front (101 Punkte): Optimum 34 / 21 / 10 bei ε = 1 / 2 / 5 %.

**Gegenprobe gleichläufig (`pos`, n = 50, R = 100, NSGA-II Standard, 20 Instanzen × 10 Zufalls-Seeds):** im Mittel 2,3 Frontpunkte, Anteil 99,9 %: wo die Front fast aus einem Punkt besteht, gibt es nichts zu verfehlen.

**Population.** Die beste Einstellung des Rasters hatte bei NSGA-II je Zelle N = 200 / 50 / 200 / 200 (Mutationsfaktor 0,25 / 1,0 / 0,5 / 0,1), also das Vielfache 1,14 bis 5,23 der mittleren Frontgröße der Abstimm-Instanzen; bei MOEA/D lag das Vielfache bei 0,35 bis 2,61. Das ist Raster auf 4 Instanzen × 3 Zufalls-Seeds, keine Messung (Rauschen des Scores nicht gemessen).

## Befunde und Korrekturen (gegen die Erwartung im Plan)

Neu gemessen mit anderem Zufallsgenerator (SplitMix64 statt numpy-Strom der Vormessung); Instanzen und Läufe sind andere, die Aussagen wurden nicht an die Vormessung angepasst.

* **Hypervolumen kehrt die Rangfolge in der Zelle gegenläufig, R = 100, n = 50 nicht um.** Die Vormessung hatte für NSGA-II minus MOEA/D im Hypervolumen −0,0009 ± 0,0004 (z = −2,6) und 17 von 20 verschieden ordnenden Instanzen erwartet; gemessen sind −0,0005 ± 0,0007 (z = −0,7) und 7 von 20. Die Aussage „das Hypervolumen kehrt die Rangfolge um“ steht deshalb nicht in App und README; geblieben ist: das Hypervolumen weist dort keinen Unterschied nach, der Anteil schon.
* **Anteile fallen anders aus:** erwartet 0,799 / 0,810 / 0,901 / 0,562 (NSGA-II) und 0,693 / 0,776 / 0,840 / 0,518 (MOEA/D), gemessen 0,785 / 0,802 / 0,920 / 0,576 und 0,633 / 0,764 / 0,870 / 0,535 (abgestimmt). Die Spanne bei n = 50 allein ist 0,535 bis 0,802 (Plan: 0,52 bis 0,81).
* **MOEA/D abgestimmt gegen Standard:** der Plan erwartete +0,031 ± 0,007 in der unkorrelierten Zelle; die abgestimmte Einstellung ist dort die Standard-Einstellung (Differenz 0,000).
* **Budget:** erwartet bei 200 000 Auswertungen 0,933 (gegenläufig, R = 100, n = 50), gemessen 0,901; ganze Front bei 200 000 erwartet in 80,0 % / 40,0 % / 75,0 % / 2,5 % der Läufe, gemessen 50,0 % / 52,5 % / 80,0 % / 0,0 %.
* **Zeiten:** DP / NSGA-II bei n = 50 erwartet 0,43 bis 1,02 (unkorreliert) und 1,19 bis 2,45 (gegenläufig), gemessen 0,37 bis 0,51 und 1,09 bis 1,80; n = 300 gegenläufig erwartet 190 s und Front 1577, gemessen 234,2 s und Front 2004.
* **Hypervolumen-Verhältnis:** erwartet 0,9911 bis 0,9986, gemessen 0,9771 bis 0,9998 (Instanz-Mittel, abgestimmt).
* **Nicht erneut behauptet** (in der Vormessung umgekehrt): „die Mitte fehlt am häufigsten“, „Tschebyscheff gleich teuer wie Gewichtssumme“, „die Gewichtssumme verfehlt immer viel“ und „die DP ist schneller als die Evolution“ ohne n und Verfahren.

## Ehrliche Grenzen

* Vier Zellen (n = 30 und 50, zwei Familien, R = 10 und 100) sind mit 20 Instanzen gemessen; n = 70 bis 300 nur als Hinweis auf wenigen Instanzen, mit nicht abgestimmten Einstellungen.
* Eigene Fassungen von NSGA-II und MOEA/D mit gemeinsamer Reparatur und Archiv; andere Implementierungen, Kreuzungen, Reparaturen oder Lokalsuche sind nicht gemessen.
* Abstimmung auf 4 Instanzen × 3 Zufalls-Seeds bei 20 000 Auswertungen; das Rauschen des Scores ist nicht gemessen, die Populationsaussage ist ein Raster, keine Messung.
* Gleichläufige Familien (`pos`) nur als Gegenprobe. Drei und mehr Ziele sind nicht gemessen.
* Zeiten sind Wanduhr auf einem belasteten lokalen Rechner (Verteilungen, keine Konstanten); die Zeiten in der Cloud sind nicht gemessen, die Zeitgrenze der Live-Läufe (8 s) ist eine Annahme darüber. Die DP ist eine eigene Python-Schleife; alle Zeitverhältnisse zwischen DP und Evolution gelten für diese Fassungen und verschieben sich mit einer kompilierten DP.
* Der Anteil gefundener Punkte zählt jeden Frontpunkt gleich; das Hypervolumen gewichtet anders und hängt vom Referenzpunkt ab. Beide sind Maße, keine Empfehlung.

## Literatur

* H. Röglin, *Smoothed Analysis of Pareto Curves in Multiobjective Optimization*, [arXiv 2010.11064](https://arxiv.org/abs/2010.11064), Algorithmus 1 und Satz 4: die dynamische Programmierung nach Nemhauser und Ullmann (1969, zitiert nach Röglin). Für einen Gewinn und ein Gewicht gibt es eine Umsetzung mit Aufwand proportional zur Summe der Teilfrontgrößen; mit zwei Gewinnen wie hier geht der lineare Durchgang nach Röglin nicht mehr, die Demo sortiert die Kandidaten je Sendung.
* W. Zheng, B. Doerr, *Mathematical Runtime Analysis for the Non-Dominated Sorting Genetic Algorithm II (NSGA-II)*, [arXiv 2112.08581](https://arxiv.org/abs/2112.08581): Beschreibung des Verfahrens von Deb, Pratap, Agarwal, Meyarivan (2002, zitiert nach Zheng und Doerr).
* K. Li, *Decomposition Multi-Objective Evolutionary Optimization*, [arXiv 2108.09588](https://arxiv.org/abs/2108.09588): Beschreibung von MOEA/D nach Zhang und Li (2007, zitiert nach K. Li) und spätere Varianten.
* Zitzler, Thiele, Laumanns, Fonseca, Grunert da Fonseca (2003), IEEE Trans. Evol. Comput. 7(2):117–132 (Qualitätsindikatoren): führt das Hypervolumen auf Zitzler und Thiele (1998) zurück.
* Auger, Bader, Brockhoff, Zitzler (FOGA 2009), [HAL inria-00430540](https://inria.hal.science/inria-00430540), Einleitung und Abschnitt 4: Die Wahl des Referenzpunkts beeinflusst, welche Punktmengen das Hypervolumen am größten machen (zwei Ziele).
* Papadimitriou, Yannakakis (FOCS 2000, zitiert nach Röglin): ε-Approximation, **multiplikativ**; die hier verwendete ε-Überdeckung ist **additiv und auf die Spannweite normiert**, also etwas anderes.
* Keine Neuheitsbehauptung: der Vergleich von Evolution und exakter Front ist ein üblicher Aufbau; die Demo zeigt ihn mit eigenen Fassungen auf erfundenen Daten.

## Verifikation

* **Wahrheit:** DP gegen Aufzählung in reinem Python (60 Zufallsinstanzen, Handbeispiel mit 136 zulässigen Teilmengen und 8 Frontpunkten), gegen ε-Constraint mit HiGHS (zweistufig, 17 Aufrufe im Handbeispiel); „unterstützt“ gegen LP und ein Raster von 999 rationalen Gewichten; absichtlich falsche DP wird erkannt.
* **Evolution:** Budgetzähler genau B Auswertungen; Ränge und Crowding gegen die Definition (exakte Brüche, Handwerte 0,55 / 1,00 / 1,45); Reparatur von Hand und als Eigenschaft; Archiv-Prüfer gegen die exakte Front und gegen eine absichtlich falsche Wahrheit; Zweigtest: jede Variante weicht irgendwo ab.
* **Auswahl:** gierige Überdeckung gegen Brute Force, Formel der Geraden, Handwerte (k optimal 4 / 2 / 2 / 1 bei ε = 10 / 20 / 30 / 50 %).
* **Zahlen:** `tests/test_claims.py` rechnet die Zahlen dieser README (ohne die Plan-Erwartungen) aus den Rohwerten in `egv_tables.json` neu (eigene Formeln in `tests/claims_values.py`); `tests/test_tables_data.py` prüft Aufbau und Wertebereiche; `tests/test_tables_check.py` rechnet eine Instanz neu (Band).
* **Verdikte:** reine Funktionen, jeder Zweig und Randfall (`tests/test_stats_verdicts.py`); **Oberfläche:** AppTest für Standardansicht, jedes Preset, jede Kombination von Familie, Verfahren und Einstellung, jeden Regler an Minimum und Maximum, Experiment-Ansichten und Permalink (`tests/test_views.py`, `tests/test_layout.py`, `tests/test_app.py`).
* **Zufall und Daten:** SplitMix64-Referenzwerte (Vigna), Hash der Kopie, blockweiser Strom gleich Einzelstrom.

Gesamt: 240 Tests.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App (sechs Experimente, Grenzen, Mathematik) |
| `egv_rng.py`, `egv_vecrng.py` | SplitMix64 (Kopie der Vorlage) und blockweiser Strom |
| `egv_data.py` | Instanzfamilien unc / neg / pos |
| `egv_truth.py` | Aufzählung, Nemhauser-Ullmann-DP, unterstützt, Hypervolumen, Gruppen |
| `egv_evo.py` | NSGA-II, MOEA/D, Reparatur, Archiv, Budgetzähler |
| `egv_stats.py`, `egv_select.py` | Statistik (gepaart), Auswahl aus der Front |
| `egv_verdict.py` | Verdikte als reine Funktionen |
| `egv_tables.py`, `egv_tables.json` | eingefrorene Messung und ihre Auswertung |
| `egv_live.py` | Live-Rechnungen mit Zeitregel |
| `egv_constants.py`, `egv_presets.py`, `egv_layout.py`, `egv_visualization.py` | Regler, Presets, fester Kopf, Plotly-Abbildungen |
| `tools/egv_make_tables.py` | Messerzeuger (Entscheidungskriterien im Kopf), `--check` |
| `requirements.txt` / `requirements-dev.txt` | Laufzeit (streamlit, numpy, plotly) / plus pytest und scipy (nur Gegenproben) |
| `tests/` | Orakel, Zahlen-Tests, Verdikte, Oberfläche, Layout, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

* Weitere Verfahren (NSGA-III, Lokalsuche, gelernte Verfahren), andere Reparaturen und Kreuzungen: der Vergleich bleibt bei zwei Verfahren mit gleichen Hilfen.
* Abstimmung je Budget und je n: die Einstellungen gelten für die Zellen mit n = 50 und 20 000 Auswertungen.
* Drei und mehr Ziele sowie Zeiten in der Cloud: nicht gemessen.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
