# SPRT amin'ny GitHub Actions

Mampitaha dikan-teny roa an'ny engine (`base` vs `new`) amin'ny **fastchess**, zarain'ny job maro miaraka,
avy eo angonina ny PGN ary aseho ao amin'ny summary ny **Elo**, ny **LLR** ary ny fanapahan-kevitra SPRT.

## Rakitra (2 ihany no alefa any amin'ny repo)
```
.github/workflows/sprt.yml   workflow: tsy maintsy rakitra tena izy ao amin'ny repo (tsy azo atao ao anaty tgz)
sprt-kit.tgz                 fitambarana: openings.epd + tools/aggregate.py + tools/make_openings.py
JORO.cpp                     ny engine (efa ao amin'ny repo; na ovay ny input `source`)
```
Ny workflow dia mamoha ny `sprt-kit.tgz` ho azy aorian'ny checkout (`tar -xzf`), ka tsy mila alefa tsirairay ny rakitra.
Misy ihany koa ny rakitra malalaka (`openings.epd`, `tools/`) raha tianao: ny ao anatin'ny tgz no manoratra ambony azy.

## Fampiasana
1. Apetraho ao amin'ny repo ny `sprt-kit.tgz` (fototra) sy ny `sprt.yml` (ao amin'ny `.github/workflows/`), ao amin'ny branch izay hanombohana ny workflow (ohatra `main`).
   - Ao amin'ny GitHub web: **Add file -> Upload files** ho an'ny `sprt-kit.tgz`; ary **Add file -> Create new file**, soraty `.github/workflows/sprt.yml` ho anarana ary apetaho ny votoaty.
2. **Actions -> SPRT -> Run workflow**, fenoy:
   - `base_ref`: dikan-teny fototra (branch / tag / SHA), ohatra `main` na `v0.3`.
   - `new_ref`: dikan-teny hizahana (foana = ny ref nanombohana ny workflow).
   - `tc`: `5+0.05` no default (fohy, mba hahavita lalao maro). Ho an'ny search lalina kokoa, andramo `10+0.1` na `20+0.2`.
   - `jobs` x `rounds` x 2 = isan'ny lalao. Default 8 x 50 x 2 = 800. Ho an'ny fanapahan-kevitra azo antoka: `16` x `100` = 3200 farafahakeliny.
   - `elo0` / `elo1`: fetra SPRT. `0` / `5` raha hijery fanatsarana; `-3` / `1` raha hijery fa tsy nisy regression.
3. Fitsapana voalohany: A/A test (`base_ref` = `new_ref` = `main`) tokony hanome eo amin'ny 0 Elo.
4. Rehefa vita, jereo ny **Summary** ny run (job "Merge results") sy ny artifact `all-games` (PGN rehetra).

## Famakiana ny vokatra
- **Elo ± CI 95%**: ny hevitra ankapobeny. Raha misy ny 0 ao anatin'ny CI dia tsy mbola mazava ny fiovana.
- **LLR** misy fetra -2.94 .. +2.94 (alpha = beta = 0.05):
  - miakatra mihoatra ny +2.94 -> **H1** (tombony ≥ `elo1`),
  - midina ambanin'ny -2.94 -> **H0**,
  - eo anelanelany -> tsy mazava: andefaso indray miaraka amin'ny lalao maro kokoa.
- Ny fandrefesana dia pentanomial (mpifandray miaraka amin'ny loko mifamadika) rehefa azo atao, raha tsy izany dia W/D/L fotsiny.
- **Fampitandremana "ended abnormally"**: misy lalao nifarana tamin'ny illegal move / time forfeit / crash. Hamarino aloha ny engine na ampitomboy ny TC.

## Fitandremana
- **Tsy voasoratra tamin'ny fitsapana feno ny dingana fastchess**: nohamarinina amin'ny rakitra fanaovana fastchess (man.md) ny safidy (`-engine`, `-each`, `-openings`, `-repeat -games 2`, `-resign`, `-draw`, `-recover`, `-report penta=true`, `-pgnout file=`), fa tsy nandeha tany amin'ny runner tena izy. Raha misy safidy tsy fantatry ny dikan-teny ankehitriny, jereo ny `./fastchess --help` ao amin'ny log ary ovao ao amin'ny `Play games`. Rehefa mandeha tsara dia apetraho ao amin'ny `FASTCHESS_REF` ny tag voafaritra.
- Ny runner dia mizara VM: miovaova ny hafainganam-pandehan'ny CPU. Mandeha miaraka ao anaty job iray ny roa engine mba hiharan'ny tabataba mitovy, ary 2 lalao ihany miaraka isaky ny job (runner 4 vCPU ho an'ny repo public).
- Repo private: manana minitra voafetra isam-bolana ny plan maimaim-poana, ka mety tsy ampy ny SPRT lava. Raha repo public, tsy voafetra ny runner mahazatra.
- Ny version an'ny actions (`checkout@v4`, `upload/download-artifact@v4`) dia voasokajy amin'ny version lehibe: hamarino ny voaray vaovao raha misy fampitandremana.
- Tsy ampiasaina `-march=native` mba tsy hiova ny binary arakaraka ny CPU an'ny runner.

## Averina amboarina ny openings
```
g++ -std=c++17 -O2 -pthread -o joro JORO.cpp
python3 tools/make_openings.py --engine ./joro --count 800 --plies 6 --depth 8 --max-cp 60 --seed 2024 --out openings.epd
```
