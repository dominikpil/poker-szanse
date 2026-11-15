# Szanse przy stole

Aplikacja na Androida: zdjęcie stołu pokerowego (Texas Hold'em) → odczyt odkrytych kart → procenty wygranej dla każdego gracza, z podglądem etapów (preflop, flop, turn, river).

Odczyt kart działa w telefonie, bez internetu i bez opłat.

## Skąd wziąć plik APK

Po każdej zmianie w gałęzi `main` GitHub sam buduje aplikację. Gotowy plik `szanse-przy-stole.apk` jest w zakładce **Releases** tego repozytorium.

## Z czego się składa

- `www/index.html` – ekran aplikacji
- `www/engine.js` – ocena układów i liczenie szans
- `www/detect.js` – odczyt kart: kafelkowanie zdjęcia, łączenie wykryć, podział na graczy i karty wspólne
- `www/model.onnx` – model wykrywający karty
- `www/ort/` – ONNX Runtime Web (MIT)

## Model kart

`www/model.onnx` pochodzi z https://huggingface.co/sroot/lgd-cards-gen3 (licencja AGPL-3.0, dostrojony Ultralytics YOLO11s). Przy udostępnianiu aplikacji innym obowiązują warunki tej licencji.
