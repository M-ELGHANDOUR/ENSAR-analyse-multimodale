"""Génère les jeux de données d'exemple (reproductibles, graine fixe).

Usage :  python -m scripts.generate_samples

- ventes_exemple.csv       : export « Excel français » (séparateur ;, décimale virgule, dates jj/mm/aaaa)
                             avec défauts volontaires (manquants, doublons, valeurs extrêmes).
- commentaires_clients.csv : commentaires rédigés pour la démo, étiquetés (catégorie) + note.
- texte_exemple.txt        : texte libre en français.
- images                   : photos CC0 de scikit-image (café : R. Michetti ; chat : S. van der Walt),
                             une version floutée/bruitée et une version retouchée par copier-coller.
"""

from __future__ import annotations

import csv
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from skimage import data as skdata

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "data" / "samples"
RNG = np.random.default_rng(42)


# --------------------------------------------------------------------------- #
# CSV de ventes
# --------------------------------------------------------------------------- #
def make_sales(n: int = 600) -> pd.DataFrame:
    categories = {"Électronique": 189.0, "Maison": 64.0, "Sport": 48.0, "Livres": 17.5, "Beauté": 29.0}
    regions = ["Nord", "Sud", "Est", "Ouest", "Centre"]
    canaux = ["Web", "Magasin", "Mobile"]
    dates = pd.Timestamp("2025-01-01") + pd.to_timedelta(RNG.integers(0, 365, n), unit="D")
    # Saisonnalité : plus de commandes en fin d'année.
    dates = dates.where(RNG.random(n) > 0.25, pd.Timestamp("2025-11-15") + pd.to_timedelta(RNG.integers(0, 45, n), unit="D"))
    cat = RNG.choice(list(categories), n, p=[0.2, 0.25, 0.2, 0.2, 0.15])
    prix = np.array([categories[c] for c in cat]) * RNG.lognormal(0, 0.25, n)
    qte = RNG.poisson(2, n) + 1
    remise = RNG.choice([0, 0, 0, 5, 10, 15, 20], n)
    montant = prix * qte * (1 - remise / 100)
    age = np.clip(RNG.normal(38, 12, n).round(), 18, 80).astype(int)
    satisfaction = np.clip(np.round(4.1 - 0.02 * remise + RNG.normal(0, 0.9, n)), 1, 5).astype(int)
    p_retour = 1 / (1 + np.exp(-(-2.6 + 2.6 * (satisfaction <= 2) + 1.1 * (cat == "Électronique") + 0.04 * remise)))
    retour = np.where(RNG.random(n) < p_retour, "oui", "non")
    fidele = np.where(RNG.random(n) < 0.4, "oui", "non")
    cp = [f"{RNG.integers(1, 96):02d}{RNG.integers(0, 999):03d}" for _ in range(n)]

    df = pd.DataFrame(
        {
            "id_commande": [f"CMD-{i:05d}" for i in range(1, n + 1)],
            "date_commande": dates.strftime("%d/%m/%Y"),
            "region": RNG.choice(regions, n),
            "code_postal": cp,
            "canal": RNG.choice(canaux, n, p=[0.5, 0.3, 0.2]),
            "categorie": cat,
            "prix_unitaire": prix.round(2),
            "quantite": qte,
            "remise_pct": remise,
            "montant": montant.round(2),
            "age_client": age,
            "client_fidele": fidele,
            "satisfaction": satisfaction,
            "retour_produit": retour,
        }
    )
    # Défauts volontaires pour la démo de validation.
    for col, rate in (("age_client", 0.06), ("satisfaction", 0.04), ("canal", 0.03), ("prix_unitaire", 0.02)):
        df.loc[RNG.random(n) < rate, col] = np.nan
    df.loc[RNG.choice(n, 4, replace=False), "montant"] *= 25  # valeurs extrêmes
    df.loc[RNG.choice(n, 6, replace=False), "region"] = df["region"].str.lower()  # casse incohérente
    df = df.astype({"age_client": "Int64", "satisfaction": "Int64"})
    dupes = df.sample(12, random_state=1)
    return pd.concat([df, dupes], ignore_index=True)


def write_french_csv(df: pd.DataFrame, path: Path) -> None:
    buf = io.StringIO()
    df.to_csv(buf, sep=";", decimal=",", index=False, quoting=csv.QUOTE_MINIMAL)
    path.write_text(buf.getvalue(), encoding="utf-8-sig")  # BOM : Excel ouvre correctement les accents


# --------------------------------------------------------------------------- #
# Commentaires clients (rédigés pour la démonstration)
# --------------------------------------------------------------------------- #
COMMENTS: dict[str, list[str]] = {
    "Demande": [
        "Bonjour, je voudrais recevoir un devis pour 3 licences supplémentaires.",
        "Pouvez-vous m'envoyer la copie de mon contrat s'il vous plaît ?",
        "J'aimerais changer l'adresse de livraison de ma commande en cours.",
        "Est-il possible d'avoir un rendez-vous avec un conseiller cette semaine ?",
        "Je souhaite ajouter un utilisateur à notre compte entreprise.",
        "Merci de me rappeler au numéro indiqué dans mon dossier.",
        "Serait-il possible d'obtenir une attestation pour ma mutuelle ?",
        "Je souhaite résilier mon abonnement à la fin du mois.",
        "Pourriez-vous activer l'option premium sur mon compte ?",
        "Could you please send me the invoice in English?",
        "J'ai besoin d'un duplicata de ma carte membre, merci.",
        "Je voudrais modifier mon rendez-vous de jeudi, est-ce possible ?",
    ],
    "Paiement": [
        "Le paiement par carte bancaire ne passe pas, c'est inadmissible !",
        "J'ai été prélevé deux fois ce mois-ci, je demande un remboursement.",
        "Ma facture de mars indique un montant erroné.",
        "Le virement a bien été effectué hier, merci de confirmer la réception.",
        "Pourquoi le prix de l'abonnement a augmenté sans prévenir ?",
        "Paiement accepté rapidement, rien à redire.",
        "Toujours pas remboursé après trois semaines, c'est scandaleux.",
        "Le prélèvement automatique a échoué, que dois-je faire ?",
        "Je n'arrive pas à télécharger ma facture depuis l'espace client.",
        "I was charged twice for the same order, please refund me.",
        "Le tarif étudiant n'a pas été appliqué sur ma commande.",
        "Remboursement reçu en 48 h, service impeccable.",
    ],
    "Explication": [
        "Pourquoi ma commande est-elle encore en préparation après dix jours ?",
        "Je ne comprends pas pourquoi mon compte a été suspendu.",
        "Pouvez-vous m'expliquer la différence entre les deux offres ?",
        "Que signifie le statut « en attente de validation » ?",
        "J'aimerais une explication sur les frais de dossier.",
        "Pourquoi le délai de livraison est-il passé de 2 à 7 jours ?",
        "Merci pour l'explication claire de votre conseillère, tout est réglé.",
        "Je ne comprends pas la raison du refus de ma demande.",
        "Pouvez-vous préciser ce que couvre la garantie exactement ?",
        "Why was my account locked without any notice?",
        "C'est quoi exactement l'option « sérénité » ?",
        "Pourquoi n'ai-je reçu aucune réponse à mon dernier message ?",
    ],
    "Compréhension d'outil": [
        "Comment utiliser la fonction d'export en Excel ?",
        "Je n'arrive pas à me connecter, le mot de passe n'est pas reconnu.",
        "L'application ne fonctionne plus depuis la mise à jour.",
        "Où se trouve le bouton pour partager un tableau de bord ?",
        "Interface claire et intuitive, bravo à l'équipe.",
        "Comment configurer les notifications par e-mail ?",
        "Le logiciel plante dès que j'importe un fichier volumineux.",
        "Existe-t-il un tutoriel pour paramétrer les droits des utilisateurs ?",
        "Le menu des paramètres est vraiment compliqué à trouver.",
        "How do I reset my password from the mobile app?",
        "L'outil est très lent depuis ce matin, c'est inutilisable.",
        "Comment faire pour importer mes contacts depuis un CSV ?",
    ],
    "Retour": [
        "Le colis est arrivé cassé, je veux le retourner.",
        "Comment renvoyer un article qui ne me convient pas ?",
        "J'ai reçu la mauvaise taille, je souhaite un échange.",
        "Produit défectueux dès la première utilisation, très déçu.",
        "L'étiquette de retour n'était pas dans le colis.",
        "Retour accepté sans difficulté, merci pour votre réactivité.",
        "L'article reçu est abîmé, je demande un échange.",
        "Je n'ai toujours pas reçu le remboursement de mon retour.",
        "Puis-je retourner un produit acheté en magasin sur le site ?",
        "The item arrived damaged, how can I return it?",
        "Échange effectué rapidement, parfait.",
        "Arnaque totale : article défectueux et retour refusé, je porte plainte.",
    ],
    "Commentaire": [
        "Super expérience, je recommande vivement !",
        "Service client très réactif et aimable, merci beaucoup.",
        "Pas terrible, assez décevant par rapport au prix.",
        "Très bon produit mais livraison trop lente.",
        "C'est correct sans plus.",
        "Équipe au top, toujours à l'écoute.",
        "Expérience catastrophique, plus jamais chez vous.",
        "Bof, rien d'exceptionnel.",
        "Ce n'est pas mal du tout, je suis agréablement surpris.",
        "Great service, I love this app!",
        "Je suis satisfait de mon achat, conforme à la description.",
        "Le service client est nul, aucune réponse depuis deux semaines.",
    ],
}


def make_comments() -> pd.DataFrame:
    rows = []
    canaux = ["E-mail", "Chat", "Formulaire", "Réseaux sociaux"]
    i = 1
    for cat, texts in COMMENTS.items():
        for t in texts:
            rows.append({"id": i, "categorie": cat, "commentaire": t})
            i += 1
    df = pd.DataFrame(rows).sample(frac=1, random_state=7).reset_index(drop=True)
    df.insert(
        1,
        "date",
        (pd.Timestamp("2025-10-01") + pd.to_timedelta(RNG.integers(0, 60, len(df)), unit="D")).strftime("%Y-%m-%d"),
    )
    df.insert(2, "canal", RNG.choice(canaux, len(df)))
    df["id"] = range(1, len(df) + 1)
    return df[["id", "date", "canal", "commentaire", "categorie"]]


TEXT = """La science des données au service de la décision

La science des données réunit la statistique, l'informatique et la connaissance du métier. Son objectif est simple à énoncer : transformer des données brutes en informations utiles pour décider. Dans la pratique, le travail commence presque toujours par une étape ingrate mais essentielle, le nettoyage. Des valeurs manquantes, des doublons ou des formats incohérents suffisent à fausser une analyse entière.

Vient ensuite l'exploration. Les statistiques descriptives et les visualisations permettent de comprendre la distribution des variables, de repérer des valeurs aberrantes et de formuler des hypothèses. Un bon graphique vaut souvent mieux qu'un long tableau, à condition d'être lisible et honnête.

La modélisation n'arrive qu'après. Un modèle n'est utile que s'il est évalué correctement : validation croisée, jeu de test séparé et comparaison avec une référence naïve. Sans cela, on risque de présenter comme une réussite ce qui n'est qu'un hasard.

Enfin, la communication des résultats compte autant que le reste. Une application interactive, comme celle-ci, permet aux décideurs d'explorer eux-mêmes les données. C'est passionnant, exigeant, et parfois frustrant lorsque les données sont de mauvaise qualité. Mais c'est aussi ce qui rend ce métier si stimulant !
"""


# --------------------------------------------------------------------------- #
# Images
# --------------------------------------------------------------------------- #
def make_images() -> None:
    coffee = Image.fromarray(skdata.coffee())
    cat = Image.fromarray(skdata.chelsea())
    coffee.save(OUT / "cafe.jpg", "JPEG", quality=92)
    cat.save(OUT / "chat.jpg", "JPEG", quality=92)

    # Version floue + bruitée (mise au point ratée en basse lumière).
    import cv2

    arr = cv2.GaussianBlur(np.asarray(cat), (0, 0), 2.2).astype(np.float32)
    arr += RNG.normal(0, 6, arr.shape)
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(OUT / "chat_flou.jpg", "JPEG", quality=88)

    # Retouche par copier-coller : une région texturée est dupliquée ailleurs.
    edited = np.asarray(coffee).copy()
    patch = edited[150:250, 380:500].copy()
    edited[260:360, 60:180] = patch
    exif = Image.Exif()
    exif[0x0131] = "OpenCV + Pillow (retouche de demonstration)"  # tag Software (ASCII), véridique
    Image.fromarray(edited).save(OUT / "cafe_retouche.jpg", "JPEG", quality=90, exif=exif)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    write_french_csv(make_sales(), OUT / "ventes_exemple.csv")
    make_comments().to_csv(OUT / "commentaires_clients.csv", index=False, encoding="utf-8")
    (OUT / "texte_exemple.txt").write_text(TEXT, encoding="utf-8")
    make_images()
    for p in sorted(OUT.iterdir()):
        print(f"{p.name:32s} {p.stat().st_size / 1024:8.1f} Ko")


if __name__ == "__main__":
    main()
