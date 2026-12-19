# Modèles de super-résolution (optionnels)

Lancez `python scripts/download_models.py` pour télécharger FSRCNN et ESPCN (~0,5 Mo au total),
ou `--all` pour ajouter LapSRN et EDSR (EDSR : ~38 Mo par modèle, très lent sur CPU).

Les fichiers `*.pb` sont ignorés par Git (voir `.gitignore`). Sur Streamlit Community Cloud,
FSRCNN/ESPCN peuvent être versionnés (petits) en retirant la ligne `models/*.pb` du `.gitignore`.
