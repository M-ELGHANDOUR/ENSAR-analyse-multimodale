# Analyse multimodale avec Streamlit — CSV · Texte · Images

Projet de groupe — **Science des données, ENSAR**
Équipe : **M.E · L.C · Y.O** — Date limite : lundi 7 janvier 2027

Application Streamlit d'analyse de données **tabulaires (CSV)**, **textuelles** et **visuelles (images)**,
construite avec une architecture propre (logique métier testable séparée de l'interface) et les bonnes
pratiques de la data science (évaluation honnête, traçabilité, reproductibilité, accessibilité).

---

## 1. Démarrage rapide

Python 3.11 à 3.13. Ouvrir un terminal **dans le dossier du projet**, puis :

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Si PowerShell refuse l'activation (« l'exécution de scripts est désactivée »), lancer d'abord
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` (valable pour cette fenêtre uniquement),
puis recommencer l'activation. On peut aussi sauter l'environnement virtuel : les deux dernières commandes
suffisent.

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

L'application s'ouvre sur http://localhost:8501 (Ctrl+C dans le terminal pour l'arrêter).
Utiliser `python -m streamlit` plutôt que `streamlit` évite l'erreur « streamlit n'est pas reconnu »
quand le dossier des scripts Python n'est pas dans le PATH (fréquent sous Windows).

Chaque page propose un bouton **« Charger l'exemple »** pour une démonstration immédiate.

Optionnel : `python scripts/download_models.py` active la super-résolution par IA (FSRCNN/ESPCN, ~0,5 Mo).

---

## 2. Correspondance avec le cahier des charges

| Exigence | Où dans l'application | Comment |
|---|---|---|
| **CSV** — Import | Données CSV › import | Détection auto de l'encodage (UTF-8, Windows-1252), du séparateur (`,` `;` tab `\|`) et de la décimale (`3,14`) |
| Validation (manquants, doublons, types) | onglet *Qualité & nettoyage* | Score qualité /100, problèmes classés par gravité, variantes de casse, types mélangés, colonnes constantes |
| Statistiques descriptives | onglet *Statistiques* | + CV, asymétrie, aplatissement, entropie des modalités |
| Visualisations (histogrammes, boxplots, corrélations) | onglet *Visualisations* | + nuage de points avec tendance, série temporelle, p-values, V de Cramér |
| Filtres (numériques, catégoriels, dates) | panneau *Filtres interactifs* | + filtre texte ; s'appliquent à tous les onglets |
| **Texte** — Import brut ou .txt | Texte › *Texte unique* | Saisie, fichier .txt (encodage détecté) ou exemple |
| Nettoyage (lowercase, ponctuation, stopwords) | *Options de nettoyage* | + élisions françaises, URLs, nombres, accents, racinisation, mots vides personnalisés, **négations conservées** |
| Statistiques textuelles | *Texte unique* | Mots, phrases, caractères, mots uniques, hapax, diversité lexicale, lisibilité, n-grammes, nuage de mots |
| Analyse de sentiment simple | *Texte unique* + *Lot de commentaires* | **5 niveaux** : Très positif, Positif, Neutre, Négatif, **Critique** |
| **Images** — Import jpg/png | Images | + webp, bmp, tiff ; import multiple |
| Affichage et métadonnées | *Aperçu & métadonnées* | Dimensions, DPI, EXIF, **GPS (avec alerte vie privée)**, SHA-256, histogrammes RGB, couleurs dominantes |
| Transformations (gris, resize, pivoter…) | *Transformations* | + miroir, recadrage, luminosité/contraste/saturation, sépia, négatif, flou, Canny, Otsu, CLAHE |
| **Contraintes** — Python + Streamlit | tout le projet | Streamlit ≥ 1.50, navigation multipage |
| **Livrables** — Dépôt Git | ce dépôt | `.gitignore`, CI GitHub Actions, tests |

### Fonctionnalités supplémentaires (demandées par l'équipe)

- **Commentaires en lot** : sentiment de chaque commentaire, répartition, sentiment par catégorie, évolution
  hebdomadaire, liste des commentaires **critiques à traiter en priorité**, export CSV/Excel.
- **Classification des messages** (demande, paiement, explication, commentaire, compréhension d'outil, retour…) :
  1. *Règles par mots-clés* modifiables dans l'interface (aucune donnée étiquetée nécessaire) ;
  2. *Apprentissage supervisé* TF-IDF + régression logistique, évalué en validation croisée et comparé à un modèle naïf ;
  3. *Découverte de thèmes* (NMF) quand on ne connaît pas encore les catégories.
- **Images floues** : diagnostic de lot (quelles images sont floues ?), débruitage, déconvolution (flou de mise au
  point ou de bougé), comparateur avant/après, métriques chiffrées.
- **Zoom** : exploration à la souris et zoom de région ×1,5 à ×16 (plus proche voisin, bicubique, Lanczos, IA).
- **Authenticité (réelle / IA / retouchée)** : métadonnées (Stable Diffusion, ComfyUI, IPTC, C2PA, logiciel),
  détection de **copier-coller** (SIFT), ELA, carte de bruit, spectre de Fourier — présentés comme des **indices**.
- **CSV avancé** : nettoyage traçable, détection d'anomalies (IQR, z-score robuste, Isolation Forest), analyse
  croisée, **modèle prédictif** (classification/régression) avec importance des variables.

---

## 3. Architecture

```
app.py                        point d'entrée : navigation multipage, logo, pied de page équipe
src/
├── config.py                 constantes : équipe, chemins, limites, palette de couleurs
├── core/                     logique métier PURE (aucun import Streamlit → testable)
│   ├── exceptions.py         erreurs métier avec messages lisibles
│   ├── utils.py              journalisation, décorateur @timed, normalisation Unicode
│   ├── tabular/              loader · quality · stats · filters · outliers · modeling
│   ├── text/                 preprocessing · stats · sentiment · classification · language
│   └── image/                io · metadata · transforms · quality · forensics
└── ui/
    ├── theme.py              gabarit Plotly + CSS
    ├── components.py         en-tête, logo, téléchargements, garde-fou d'erreurs
    ├── navigation.py         registre des pages
    └── views/                une vue par page (home, csv_view, text_view, image_view, about)
tests/                        60 tests pytest (cœur + interface via streamlit.testing.AppTest)
scripts/                      génération des exemples, téléchargement des modèles optionnels
data/samples/                 jeux de démonstration (CSV, commentaires, texte, images)
```

Concepts Python mobilisés : `dataclasses` (immuables, `slots`), `Enum`/`StrEnum`, `Protocol` (filtres),
décorateurs (`@timed`, `@register` des transformations, `@safe_run`), patron *Strategy* (moteur de sentiment
par langue), *Registry* + *Pipeline* (transformations d'images), `functools.lru_cache`, `ParamSpec`,
typage complet, gestion d'exceptions hiérarchisée, cache Streamlit (`cache_data`/`cache_resource`).

---

## 4. Choix méthodologiques (et pourquoi)

### CSV
- **Lecture en texte puis inférence contrôlée** : évite qu'un code postal `01000` devienne `1000`, reconnaît
  `1 234,50`, les dates `jj/mm/aaaa` (formats testés explicitement, pas de devinette ambiguë), `oui/non`.
- **Pas de fuite de données** : l'imputation et l'encodage sont *dans* le pipeline scikit-learn, appris sur
  l'entraînement seulement. Le nettoyage manuel reste disponible pour l'exploration.
- **Évaluation honnête** : validation croisée stratifiée + jeu de test + **modèle naïf de référence**.
  Exemple pédagogique : sur `montant` (très asymétrique), R² = −1,7 sans transformation, **0,93 avec log(1+y)**.
- **Spearman** et **z-score robuste (médiane/MAD)** proposés car insensibles aux valeurs extrêmes.

### Texte
- **Sentiment FR** : VADER-FR (lexique ~9 000 entrées) testé puis **corrigé** après analyse d'erreurs :
  - la négation « pas » débordait au-delà des virgules → découpage en propositions ;
  - expressions idiomatiques (« pas terrible », « pas mal », « sans plus », « pas mal de bugs ») ;
  - **faux-amis** du lexique traduit de l'anglais neutralisés (*prix* = prize +2,3 ; *frais* = fresh ; *sur* = sure…) ;
  - questions : positivité lexicale atténuée (une question est surtout une demande d'information) ;
  - pondération « mais » (×1,5 après, ×0,5 avant) ; lexique métier service client.
  Exemple : « Le paiement ne passe pas, c'est inadmissible ! » passait de +0,42 (positif !) à **Critique**.
- **Critique** = score ≤ −0,6 **ou** message négatif/neutre contenant un terme d'escalade
  (arnaque, plainte, avocat, inadmissible, plus jamais…) : la catégorie utile pour prioriser.
- Le sentiment est calculé sur le **texte brut** (ponctuation, majuscules et négations portent du sens).
- Classification supervisée : les mots vides **ne sont pas retirés** (« comment », « pourquoi » sont décisifs).

### Images
- **Netteté** : variance du *Laplacien de Gaussienne* plutôt que du Laplacien simple. Mesure faite par l'équipe :
  le Laplacien simple donne 726 à une image *floue et bruitée* contre 438 à une image nette (piégé par le bruit) ;
  le LoG sépare correctement (nettes 21–62, floues 3–9).
- **Bruit** : méthode d'Immerkær restreinte aux zones plates (σ réel 5 → estimé 5,5 ; σ 10 → 10,4).
- **Amélioration** : débruiter *avant* de déflouter, débruitage léger (sinon effet « aquarelle »), peu d'itérations.
- **Authenticité** : il n'existe **pas** de détecteur universel fiable ; l'application réunit des indices de
  force différente et formule un verdict prudent. La détection de copier-coller a été validée : zone clonée
  retrouvée sur l'exemple retouché, **aucun faux positif** sur les originaux.
- **Confidentialité** : tous les exports d'images sont **sans EXIF/GPS**.

### Visualisation
Palette catégorielle à ordre fixe **validée pour le daltonisme** (script de validation), couleur liée à
l'entité et jamais au rang, un seul axe Y par graphique, divergent bleu ↔ rouge à milieu gris pour les
corrélations, libellés en plus des couleurs.

---

## 5. Déploiement sur Streamlit Community Cloud (gratuit)

1. Créer un dépôt GitHub (par ex. `ensar-analyse-multimodale`) et y pousser le projet :
   ```bash
   git init && git add . && git commit -m "Application d'analyse multimodale"
   git branch -M main
   git remote add origin https://github.com/<votre-compte>/ensar-analyse-multimodale.git
   git push -u origin main
   ```
2. Aller sur **share.streamlit.io**, se connecter avec le compte GitHub d'un membre de l'équipe.
3. **Create app** → choisir le dépôt, la branche `main`, le fichier `app.py`.
4. *Advanced settings* → Python **3.12** → **Deploy**. L'URL publique (`https://<nom>.streamlit.app`) peut être
   personnalisée dans les réglages de l'application.
5. Ajouter les deux autres membres comme collaborateurs du dépôt GitHub : ils pourront aussi gérer l'app.

---

## 6. Travail en équipe avec Git (suggestion, à adapter)

| Membre | Proposition de périmètre |
|---|---|
| M.E | Module CSV (`src/core/tabular`, `csv_view.py`) |
| L.C | Module Texte (`src/core/text`, `text_view.py`) |
| Y.O | Module Images (`src/core/image`, `image_view.py`) |
| Tous | Tests, README, présentation |

Une branche par fonctionnalité (`feature/csv-filtres`…), *pull request* relue par un autre membre,
CI verte avant fusion. Messages de commit explicites.

---

## 7. Qualité logicielle

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q          # 60 tests : cœur métier + rendu de chaque page (AppTest)
python -m ruff check .
```
La CI GitHub Actions (`.github/workflows/ci.yml`) exécute lint et tests à chaque *push*.

Régénérer les données d'exemple : `python -m scripts.generate_samples` (graine fixe → reproductible).

---

## 8. Limites assumées

- Sentiment lexical : ironie et sarcasme mal détectés ; un **modèle supervisé entraîné sur vos commentaires
  étiquetés** (onglet Classification) fera mieux. Piste : modèle Transformer français (CamemBERT), plus lourd.
- Règles de classification : leur score sur l'exemple est **optimiste** (règles et données rédigées par les mêmes
  personnes). À valider sur de vraies données.
- Amélioration d'image : aucun algorithme ne recrée une information perdue ; la super-résolution IA *invente*.
- Authenticité : indices, jamais preuves ; capture d'écran et recompression effacent la plupart des traces.

---

## 9. Scénario de démonstration (oral ou vidéo, ~7 min)

1. **Accueil** (30 s) : objectif, équipe, architecture.
2. **CSV** (2 min) : charger l'exemple → format français détecté → *Qualité* (doublons, « sud »/« Sud ») →
   nettoyage → corrélations Pearson vs Spearman → filtre par région → *Modèle* : `montant` sans puis avec log.
3. **Texte** (2 min) : texte d'exemple (stats, nuage de mots) → 72 commentaires : 5 niveaux, critiques prioritaires,
   sentiment par catégorie → classification par règles puis supervisée (comparaison au modèle naïf).
4. **Images** (2 min) : diagnostic de lot (image floue détectée) → amélioration + comparateur → zoom ×8 →
   *Authenticité* sur `cafe_retouche.jpg` (zone clonée retrouvée) et message de prudence.
5. **Conclusion** (30 s) : bonnes pratiques, tests, limites, perspectives.

---

## 10. Crédits et licences

- Photos d'exemple : *coffee* (Rachel Michetti) et *chelsea* (Stefan van der Walt), **CC0**, via scikit-image.
- VADER (Hutto & Gilbert, 2014) et VADER-FR (7 Lieues Technologies) : licence MIT.
- Commentaires, texte et ventes d'exemple : rédigés/générés pour ce projet (fictifs).
- Le badge « ENSAR » affiché par défaut est un **simple texte provisoire**, pas le logo officiel :
  déposez le logo officiel dans `assets/logo_ensar.png`.
