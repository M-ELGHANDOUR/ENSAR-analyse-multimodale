"""Télécharge les modèles OpenCV de super-résolution (optionnels) dans `models/`.

Usage :
    python scripts/download_models.py            # FSRCNN + ESPCN (légers, ~0,5 Mo au total)
    python scripts/download_models.py --all      # + LapSRN (~3 Mo/modèle) et EDSR (~38 Mo/modèle, lent)

Les modèles apparaissent ensuite dans les menus « Interpolation » / « Méthode d'agrandissement »
de la page Images. Sources (dépôts publics des auteurs, référencés par la documentation OpenCV) :
- FSRCNN : github.com/Saafke/FSRCNN_Tensorflow   - ESPCN  : github.com/fannymonori/TF-ESPCN
- LapSRN : github.com/fannymonori/TF-LapSRN      - EDSR   : github.com/Saafke/EDSR_Tensorflow
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

LIGHT = {
    "FSRCNN_x2.pb": "https://raw.githubusercontent.com/Saafke/FSRCNN_Tensorflow/master/models/FSRCNN_x2.pb",
    "FSRCNN_x3.pb": "https://raw.githubusercontent.com/Saafke/FSRCNN_Tensorflow/master/models/FSRCNN_x3.pb",
    "FSRCNN_x4.pb": "https://raw.githubusercontent.com/Saafke/FSRCNN_Tensorflow/master/models/FSRCNN_x4.pb",
    "ESPCN_x2.pb": "https://raw.githubusercontent.com/fannymonori/TF-ESPCN/master/export/ESPCN_x2.pb",
    "ESPCN_x3.pb": "https://raw.githubusercontent.com/fannymonori/TF-ESPCN/master/export/ESPCN_x3.pb",
    "ESPCN_x4.pb": "https://raw.githubusercontent.com/fannymonori/TF-ESPCN/master/export/ESPCN_x4.pb",
}
HEAVY = {
    "LapSRN_x2.pb": "https://raw.githubusercontent.com/fannymonori/TF-LapSRN/master/export/LapSRN_x2.pb",
    "LapSRN_x4.pb": "https://raw.githubusercontent.com/fannymonori/TF-LapSRN/master/export/LapSRN_x4.pb",
    "LapSRN_x8.pb": "https://raw.githubusercontent.com/fannymonori/TF-LapSRN/master/export/LapSRN_x8.pb",
    "EDSR_x2.pb": "https://raw.githubusercontent.com/Saafke/EDSR_Tensorflow/master/models/EDSR_x2.pb",
    "EDSR_x4.pb": "https://raw.githubusercontent.com/Saafke/EDSR_Tensorflow/master/models/EDSR_x4.pb",
}


def download(name: str, url: str) -> None:
    target = MODELS_DIR / name
    if target.exists() and target.stat().st_size > 0:
        print(f"déjà présent : {name}")
        return
    tmp = target.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as fh:  # URL fixe en https
        fh.write(response.read())
    tmp.rename(target)
    print(f"téléchargé  : {name} ({target.stat().st_size / 1024:.0f} Ko)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true", help="inclure LapSRN et EDSR (volumineux)")
    args = parser.parse_args()
    MODELS_DIR.mkdir(exist_ok=True)
    for name, url in {**LIGHT, **(HEAVY if args.all else {})}.items():
        try:
            download(name, url)
        except OSError as exc:
            print(f"échec      : {name} ({exc})")


if __name__ == "__main__":
    main()
