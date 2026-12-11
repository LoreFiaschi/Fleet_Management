Status: done (10 Dec 2026). All sections filled; nothing pending.

# Links to see the bus networks of three depots in the canton of Zurich

Checked on 10 Dec 2026. Every link below was opened, except where the text says otherwise.

**Evidence basis.**
- Network maps: both PDFs downloaded and read in full (one A3 page each). Text layer extracted, and each page
  rendered at 60 dpi (overview) and at 150 dpi in six tiles (to read the line numbers). Every line listed as
  "found" was seen in a rendered tile.
- Depot locations: each OSM link opened in the browser; the marker sits on the depot area. Each OSM way page
  opened and its tags read.
- Route relations: ids from Overpass (one query per depot). All 47 chosen relations fetched again from Overpass
  with their members: each has way members (12 to 237 ways), and each carries `gtfs:release_date=2025-12-18`,
  that is, its stops match the timetable data of the 2026 timetable year. Three relation pages opened in the
  browser and checked visually (lines 31, 743, 766): the route is drawn on the map. The other 44 relation pages
  were not opened one by one.

**Timetable year.** Both network maps say "Gültig ab 14.12.2025" (valid from 14 Dec 2025), that is, timetable
year 2026. The timetable changes on 13 Dec 2026; ZVV may then publish new maps under the same URLs.

## Network maps (one per depot)

| Map | URL | What it is |
|---|---|---|
| ZVV "Stadt Zürich / Zurich City" | https://www.zvv.ch/content/dam/fahrgastinfo/netzpl%C3%A4ne/stadt-zuerich.pdf | ZVV network map of the city of Zurich (fare zone 110), A3, 1 page; footer "©ZVV / VBZ / Gültig ab 14.12.2025"; PDF created 8 Oct 2025 |
| ZVV "Zürich Flughafen / Zurich Airport" (regional map, fare zone 121) | https://www.zvv.ch/content/dam/fahrgastinfo/netzpl%C3%A4ne/regionalnetz-flughafen.pdf | ZVV regional network map of the airport region and Glattal (Kloten, Bassersdorf, Wallisellen, Dietlikon, Opfikon, Rümlang, Dübendorf), A3, 1 page; footer "© ZVV/Gültig ab 14.12.2025/V-12/flughafen"; PDF created 13 Jul 2026 |

Pages that link to them (opened):
- ZVV, network maps: https://www.zvv.ch/de/fahrplan-und-informationen/liniennetzplaene.html (lists `stadt-zuerich.pdf`
  and `regionalnetz-flughafen.pdf`, with the network-wide map and the night maps).
- ZVV, regional maps by locality: https://www.zvv.ch/de/fahrplan-und-informationen/liniennetzplaene/regionalnetz.html
  (Bassersdorf, Kloten, Wallisellen, Dietlikon, Opfikon, Rümlang: all point to `regionalnetz-flughafen.pdf`).
- VBG, network page: https://www.vbg.ch/liniennetz-und-haltestellen/liniennetz-fahrplaene-und-haltestellen/
  (links `regionalnetz-flughafen.pdf` as "Region Glattal/Flughafen/Dübendorf").

## VBZ bus garage Hardau

### Network map
- **Map:** ZVV "Stadt Zürich / Zurich City", https://www.zvv.ch/content/dam/fahrgastinfo/netzpl%C3%A4ne/stadt-zuerich.pdf
- **Timetable year:** 2026 (valid from 14 Dec 2025).
- **Lines found on it: all 24.** 31, 32, 33, 46, 72, 83, 70, 89, 161, 165, 184, 185, 66, 78, 67, 76, 77, 99, 38, 39,
  40, 42, 64, 73.
- **Evidence:** opened and checked page 1 (the only page), rendered tiles at 150 dpi.

### Depot location
- **OSM link:** https://www.openstreetmap.org/?mlat=47.38191&mlon=8.50702#map=17/47.38191/8.50702
- **OSM object:** way 1470191222, https://www.openstreetmap.org/way/1470191222. Tags: `name=Busgarage Hardau`,
  `alt_name=VBZ Garage 6`, `operator=VBZ`, `depot=bus`, `landuse=industrial`. Coordinates: centre of the way
  (Overpass `out center`). The map shows the label "Busgarage Hardau" under the marker.

### Route relations (OpenStreetMap)
| Line | OSM relation URL | Relation name (route type) |
|---|---|---|
| 31 | https://www.openstreetmap.org/relation/1143404 | Bus 31: Zürich, Hermetschloo → Kienastenwies (trolleybus) |
| 32 | https://www.openstreetmap.org/relation/1152896 | Bus 32: Zürich, Holzerhurd → Strassenverkehrsamt (trolleybus) |
| 33 | https://www.openstreetmap.org/relation/1140354 | Bus 33: Zürich, Bahnhof Tiefenbrunnen → Triemliplatz (trolleybus) |
| 46 | https://www.openstreetmap.org/relation/34763 | Bus 46: Zürich, Bahnhofquai/HB → Rütihof (trolleybus) |
| 72 | https://www.openstreetmap.org/relation/49327 | Bus 72: Zürich, Morgental → Milchbuck (trolleybus) |
| 83 | https://www.openstreetmap.org/relation/5583687 | Bus 83: Zürich, Milchbuck → Bahnhof Altstetten (tagged `route=bus`, although VBZ lists 83 as trolleybus) |
| 70 | https://www.openstreetmap.org/relation/1711674 | Bus 70: Zürich, Mittelleimbach → Bahnhof Wollishofen (bus) |
| 89 | https://www.openstreetmap.org/relation/34764 | Bus 89: Unterengstringen, Sennenbüel → Zürich, Sihlcity (bus) |
| 161 | https://www.openstreetmap.org/relation/73131 | Bus 161: Zürich, Bürkliplatz → Kilchberg ZH, Neuweid (bus) |
| 165 | https://www.openstreetmap.org/relation/73130 | Bus 165: Zürich, Bürkliplatz → Rüschlikon, Park im Grüene (bus) |
| 184 | https://www.openstreetmap.org/relation/120662 | Bus 184: Zürich, Bahnhof Wollishofen → Adliswil, Bahnhof (bus) |
| 185 | https://www.openstreetmap.org/relation/2093803 | Bus 185: Zürich, Bahnhof Wollishofen → Adliswil, Bahnhof (bus) |
| 66 | https://www.openstreetmap.org/relation/73149 | Bus 66: Zürich, Bahnhof Enge/Bederstrasse → Kilchberg ZH, Kirche (bus) |
| 78 | https://www.openstreetmap.org/relation/70136 | Bus 78: Zürich, Dunkelhölzli → Heizenholz (bus) |
| 67 | https://www.openstreetmap.org/relation/70134 | Bus 67: Zürich, Dunkelhölzli → Bahnhof Wiedikon (bus) |
| 76 | https://www.openstreetmap.org/relation/120676 | Bus 76: Zürich, Bahnhof Wiedikon → Binz Center (bus) |
| 77 | https://www.openstreetmap.org/relation/54135 | Bus 77: Zürich, Hegibachplatz → Balgrist (bus) |
| 99 | https://www.openstreetmap.org/relation/14990101 | Bus 99: Zürich, Balgrist → Zollikon, Bahnhof (bus) |
| 38 | https://www.openstreetmap.org/relation/54246 | Bus 38: Zürich, Waidspital → Schützenhaus Höngg (bus) |
| 39 | https://www.openstreetmap.org/relation/118226 | Bus 39: Zürich, Letzistrasse → Im Klösterli (bus) |
| 40 | https://www.openstreetmap.org/relation/1148313 | Bus 40: Zürich, Bucheggplatz → Seebach (bus) |
| 42 | https://www.openstreetmap.org/relation/16806872 | Bus 42: Zürich, ETH Hönggerberg → Seebach (bus) |
| 64 | https://www.openstreetmap.org/relation/53192 | Bus 64: Zürich, Bahnhof Oerlikon Nord → Maillartstrasse → Bahnhof Oerlikon Nord (bus) |
| 73 | https://www.openstreetmap.org/relation/124911 | Bus 73: Zürich, Schweighof → Zielweg (bus) |

24 of 24 lines have a relation. Other variants exist in OSM for 31, 32, 33, 46, 66, 73, 165 and others (the
other direction or a short working); they are not listed.

## VBZ bus garage Hagenholz

### Network map
- **Map:** ZVV "Stadt Zürich / Zurich City", https://www.zvv.ch/content/dam/fahrgastinfo/netzpl%C3%A4ne/stadt-zuerich.pdf
- **Timetable year:** 2026 (valid from 14 Dec 2025).
- **Lines found on it: all 8.** 61, 62, 69, 75, 80, 743, 745, 37 (743 and 745 near Bahnhof Stettbach, at the map edge).
- **Also shown** on the ZVV airport-region map (`regionalnetz-flughafen.pdf`): 743 and 745, drawn from Bahnhof
  Stettbach toward Fällanden.
- **Evidence:** opened and checked page 1 (the only page) of each map, rendered tiles at 150 dpi.

### Depot location
- **OSM link:** https://www.openstreetmap.org/?mlat=47.41544&mlon=8.55762#map=17/47.41544/8.55762
- **OSM object:** way 1204205216, https://www.openstreetmap.org/way/1204205216. Tags: `name=Busgarage Hagenholz`,
  `alt_name=VBZ Garage 9`, `operator=VBZ`, `depot=bus`, `landuse=industrial`. Coordinates: centre of the way. The
  map shows the label "Busgarage Hagenholz" under the marker.

### Route relations (OpenStreetMap)
| Line | OSM relation URL | Relation name (route type) |
|---|---|---|
| 61 | https://www.openstreetmap.org/relation/1321566 | Bus 61: Zürich, Mühlacker → Wallisellen, Glatt (bus) |
| 62 | https://www.openstreetmap.org/relation/54317 | Bus 62: Zürich, Waidhof → Schwamendingerplatz (bus) |
| 69 | https://www.openstreetmap.org/relation/34766 | Bus 69: Zürich, Milchbuck → ETH Hönggerberg (bus) |
| 75 | https://www.openstreetmap.org/relation/53193 | Bus 75: Zürich, Schwamendingerplatz → Seebacherplatz (bus) |
| 80 | https://www.openstreetmap.org/relation/34765 | Bus 80: Zürich, Bahnhof Oerlikon Nord → Triemlispital (bus) |
| 743 | https://www.openstreetmap.org/relation/56179 | Bus 743: Zürich, Bahnhof Stettbach → Maur, See (bus) |
| 745 | https://www.openstreetmap.org/relation/7552959 | Bus 745: Zürich, Bahnhof Stettbach → Fällanden, Wigarten (bus) |
| 37 | https://www.openstreetmap.org/relation/161285 | Bus 37: Zürich, Mühlacker → ETH Hönggerberg (bus) |

8 of 8 lines have a relation. Line 743 also has a short variant Stettbach → Fällanden, Neuhus (relation 11717905).

## EUROBUS welti-furrer AG, depot Bassersdorf (lines run for VBG)

### Network map
- **Map:** ZVV "Zürich Flughafen / Zurich Airport", https://www.zvv.ch/content/dam/fahrgastinfo/netzpl%C3%A4ne/regionalnetz-flughafen.pdf
- **Timetable year:** 2026 (valid from 14 Dec 2025; version V-12).
- **Lines found on it: all 15.** 739, 742, 749, 759, 766, 768, 769, 771, 772, 773, 774, 781, 787, 795, 797.
- **Also shown** on the city map (`stadt-zuerich.pdf`): the Zurich sections of 742, 759, 768, 781, 787.
- **Evidence:** opened and checked page 1 (the only page), rendered tiles at 150 dpi.

### Depot location
- **OSM link:** https://www.openstreetmap.org/?mlat=47.44575&mlon=8.60823#map=17/47.44575/8.60823
- **OSM object:** way 759000935, https://www.openstreetmap.org/way/759000935. Tags: `name=Busgarage Bassersdorf`,
  `alt_name=Buszentrum Glatttal`, `loc_name=Busgarage Grindel`, `operator=Eurobus Welti-Furrer AG`, `depot=bus`,
  `landuse=industrial`. Coordinates: centre of the way. The way page draws the area with the label "Busgarage
  Bassersdorf".
- **Address, from OSM:** node 7089275160 (`office=company`, `name=Eurobus Welti-Furrer AG`), Grindelstrasse 8,
  8303 Bassersdorf; a defibrillator node (13891711303) inside is described as "VBG Busgarage, Grindelstrasse 8".

### Route relations (OpenStreetMap)
| Line | OSM relation URL | Relation name (route type) |
|---|---|---|
| 739 | https://www.openstreetmap.org/relation/8607826 | Bus 739: Zürich Flughafen, Bahnhof → REGA (bus) |
| 742 | https://www.openstreetmap.org/relation/70455 | Bus 742: Zürich, Seebach → Rümlang, Bahnhof (bus) |
| 749 | https://www.openstreetmap.org/relation/2916679 | Bus 749: Bassersdorf, Bahnhof Süd → Dietlikon, Hinentalstrasse (bus) |
| 759 | https://www.openstreetmap.org/relation/148489 | Bus 759: Zürich Flughafen, Bahnhof → Wangen bei Dübendorf, Dorfplatz (bus) |
| 766 | https://www.openstreetmap.org/relation/2926371 | Bus 766: Bassersdorf, Bahnhof → Kloten, Bahnhof (bus) |
| 768 | https://www.openstreetmap.org/relation/53208 | Bus 768: Zürich, Bahnhof Oerlikon → Zürich Flughafen, Bahnhof (bus) |
| 769 | https://www.openstreetmap.org/relation/2926560 | Bus 769: Bassersdorf, Bahnhof → Breite bei Nürensdorf (bus) |
| 771 | https://www.openstreetmap.org/relation/2926655 | Bus 771: Wallisellen, Bahnhof → Schäfligraben (bus) |
| 772 | https://www.openstreetmap.org/relation/15028816 | Bus 772: Wallisellen, Bahnhof → Sportzentrum (bus) |
| 773 | https://www.openstreetmap.org/relation/15028818 | Bus 773: Wallisellen, Bahnhof → Frohheimstrasse (bus) |
| 774 | https://www.openstreetmap.org/relation/19678509 | Bus 774: Wallisellen, Bahnhof → Schulhaus Bürgli (bus) |
| 781 | https://www.openstreetmap.org/relation/120577 | Bus 781: Zürich, Bahnhof Oerlikon → Glattbrugg, Giebeleichstrasse (bus) |
| 787 | https://www.openstreetmap.org/relation/121832 | Bus 787: Zürich, Bahnhof Oerlikon → Brüttisellen, Obere Wangenstrasse (bus) |
| 795 | https://www.openstreetmap.org/relation/7524593 | Bus 795: Rümlang, Chilestieg → Bahnhof → Ifangstrasse (bus) |
| 797 | https://www.openstreetmap.org/relation/69396 | Bus 797: Rümlang, Bahnhof → Oberhasli, Dorf (bus) |

15 of 15 lines have a relation. All 15 carry the tag `contractor=Eurobus` (with `operator=VBG`, `network=ZVV`), which
agrees with the VBG partner page. The queries also returned same-numbered lines of other networks (739 and 766 of
Ostwind; 33 of Südbadenbus, Stein am Rhein to Singen); they are not listed.

## Interactive official maps
- **VBZ, site of the timetable change of 13 Dec 2026:** https://fahrplanwechsel.vbz.ch/ (opened; non-essential
  cookies declined). The button "Liniennetz-Karte anzeigen" opens a zoomable schematic map of the VBZ tram and bus
  network, with line numbers on the routes. Its layer menu has two switches only, "Tram" and "Busse"; with trams
  switched off, only the bus network remains. I found no way to show one single line on this map. The site has one
  page per line with a change, with a strip diagram of the stops (example opened:
  https://fahrplanwechsel.vbz.ch/buslinie/linie-33/). Depot lines with such a page: 33, 73, 77, 83, 89, 161, 165,
  184, 185, 743, 745. I could not establish whether the map shows the 2026 or the 2027 network.
- **ZVV:** no interactive network map found on the ZVV network-map pages opened (listed above); they offer PDF
  downloads only.

## Could not obtain
- **A single-line view on an official interactive map:** not found (see above). The OSM relations are the only
  per-line maps in this list.
- **Network maps for the timetable year 2027** (from 13 Dec 2026): not yet on the ZVV page on 10 Dec 2026.
- **Visual check of 44 of the 47 relation pages:** not done one by one; their existence and their way members were
  checked through Overpass (see Evidence basis).
- **Line lists, a discrepancy to check:** the VBZ depot page (re-opened 10 Dec 2026) lists more lines than the brief:
  Hardau also 304 and 35; Hagenholz also 744 (and 75 twice). These lines were not searched.
- **A change that the 2026 map does not show (seen on https://fahrplanwechsel.vbz.ch/buslinie/linie-33/, not a map
  item):** line 33 turns at Hegibachplatz because of construction work near Botanischer Garten/Zollikerstrasse,
  from November 2026 until about December 2027 ("bis ca. Dezember 2027"); the section Hegibachplatz to Bahnhof
  Tiefenbrunnen is not served. The OSM relation of line 33 still runs to Tiefenbrunnen.
