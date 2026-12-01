# KalanDoc

**Vérification intelligente de dossiers étudiants** : qualité, classification, OCR et extraction par LLM local.

**Statut : hébergé au CIAR-Mali et fonctionnel.**

> *Kalan* signifie « apprendre, étudier » en bambara (*kalanden* : l'élève, l'étudiant).
> KalanDoc s'occupe des papiers, pour que l'étudiant et l'administration se concentrent sur le reste.

---

## Sommaire

- [Contexte et origine du projet](#contexte-et-origine-du-projet)
- [Le problème](#le-problème)
- [La solution](#la-solution)
- [Documents pris en charge](#documents-pris-en-charge)
- [Choix techniques](#choix-techniques)
- [Confidentialité et modèles](#confidentialité-et-modèles)
- [API](#api)
- [Structure du projet](#structure-du-projet)
- [Jeu de données et résultats](#jeu-de-données-et-résultats)
- [Notebooks d'entraînement](#notebooks-dentraînement)
- [Limites connues et pistes d'amélioration](#limites-connues-et-pistes-damélioration)
- [Auteur](#auteur)

---

## Contexte et origine du projet

Ce projet a été réalisé au **CIAR-Mali** (Centre d'Intelligence Artificielle et de Robotique du Mali)
lors d'un **stage pratique, de novembre 2024 à avril 2025**. Il est aujourd'hui **hébergé au CIAR-Mali
et fonctionnel**.

La transformation numérique des services publics et universitaires est devenue une nécessité pour
améliorer l'efficacité administrative et l'accès aux services. Pourtant, dans de nombreuses
institutions, les inscriptions restent très largement manuelles : les équipes consacrent un temps
considérable à vérifier les pièces, à trier les documents et à repérer les erreurs ou les fraudes.
Cela entraîne des délais importants, des incohérences dans les bases de données et une charge de
travail élevée pour le personnel.

KalanDoc s'inscrit dans cette dynamique. Il montre comment l'intelligence artificielle peut
automatiser des tâches répétitives et sensibles, améliorer la qualité des données et alléger le
travail administratif, tout en assurant une validation fiable des documents fournis par les étudiants.

## Le problème

Constituer le dossier d'un étudiant suppose de réunir et de vérifier plusieurs pièces
administratives : attestation de réussite au baccalauréat, relevé de notes, acte de naissance,
certificat de nationalité et photo d'identité.

Traitées à la main, ces vérifications posent plusieurs difficultés :

- **Des pièces inexploitables** : photos floues, trop sombres, coupées ou mal cadrées, qu'on ne
  découvre qu'au moment du traitement, parfois des semaines plus tard.
- **Des pièces au mauvais endroit** : un document envoyé à la place d'un autre, ou un fichier sans
  rapport avec la demande.
- **Une saisie manuelle lente et source d'erreurs** : recopier nom, prénom, dates et séries pour
  chaque dossier.
- **Des documents hétérogènes** : formats, mises en page et qualités de scan très variables, ce
  qui rend inefficaces les approches fondées sur des positions fixes dans la page.

## La solution

KalanDoc analyse chaque pièce déposée et répond immédiatement : le document est-il utilisable,
de quel type est-il, et quelles informations contient-il ?

```mermaid
flowchart LR
    A["Image envoyée"] --> B{"Qualité<br/>VGG binaire"}
    B -- "mauvaise" --> X1["Rejet : qualité insuffisante"]
    B -- "bonne" --> C{"Type de document<br/>VGG multiclasse + seuil"}
    C -- "non reconnu" --> X2["Rejet : type inconnu"]
    C -- "reconnu" --> D["OCR<br/>PaddleOCR"]
    D --> E["Extraction<br/>LLM local + schéma Pydantic"]
    E --> F["Validation<br/>règles métier"]
    F --> G["Résultat JSON"]
```

1. **Contrôle qualité** : un classifieur binaire (VGG, transfert d'apprentissage) écarte les images inexploitables.
2. **Classification** : un classifieur multiclasse identifie le type de document. Un **seuil de confiance** rejette
   les images qui ne ressemblent à aucune classe connue, au lieu de renvoyer une classe au hasard.
3. **OCR** : PaddleOCR lit le texte ; le texte est reconstruit **ligne par ligne** à partir des positions des mots.
4. **Extraction** : un LLM local (Ollama) remplit un **schéma Pydantic propre à chaque type de document**.
   Il ne dépend plus de la position des informations dans la page, contrairement à la première version du projet.
5. **Validation** : contrôle des champs obligatoires, des formats de date et de la plage de la moyenne.

## Documents pris en charge

| Document | Qualité | Classification | Extraction |
|---|:---:|:---:|:---:|
| Attestation de baccalauréat | ✅ | ✅ | ✅ |
| Relevé de notes | ✅ | ✅ | ✅ |
| Acte de naissance | ✅ | ✅ | ✅ |
| Certificat de nationalité | ✅ | ✅ | ❌ écriture manuscrite |

✅ pris en charge · ❌ non pris en charge

L'extraction du certificat de nationalité n'est pas prise en charge : le document est rempli à la
main, et PaddleOCR lit mal l'écriture manuscrite (voir [Limites connues](#limites-connues-et-pistes-damélioration)).

La **photo d'identité** est validée séparément, par un modèle dédié (route `/upload/`).

## Choix techniques

| Choix | Raison |
|---|---|
| **Transfert d'apprentissage (VGG)** | On réutilise des représentations visuelles pré-entraînées : entraînement plus rapide et moins coûteux qu'un modèle appris de zéro. |
| **Seuil de confiance à la classification** | Un softmax renvoie toujours une classe, même pour une image hors sujet. Le seuil évite les faux positifs. |
| **PaddleOCR** | Bon compromis précision / vitesse sur CPU, avec un modèle français, entièrement local. |
| **LLM local (Ollama)** | Les documents contiennent des **données personnelles** : rien ne sort de la machine, pas de coût par requête. |
| **Sortie structurée (LangChain + Pydantic)** | Le LLM est contraint de produire un JSON conforme au schéma du document ; un seul schéma par type, facile à étendre. |
| **Reconstruction du texte par lignes** | Un LLM comprend bien mieux « Nom : DIARRA Awa » sur une ligne que des fragments dans l'ordre de détection. |
| **FastAPI** | Documentation interactive automatique, validation, exécution des routes dans un pool de threads. |
| **Architecture en services** | Chaque étape (qualité, classification, OCR, extraction, validation) est isolée, testable et remplaçable. |

## Confidentialité et modèles

> ⚠️ **Les modèles entraînés et les jeux de données ne sont pas publiés.**

Ils ont été créés au CIAR-Mali à partir de documents réels contenant des données personnelles d'étudiants.
Ce dépôt contient le **code de l'application** et les **notebooks d'entraînement** (sans sorties d'exécution).

- Le dossier [`models/`](models/README.md) décrit précisément les fichiers attendus, leur format d'entrée et de sortie.
  Vous pouvez y brancher vos propres modèles.
- Le traitement est **100 % local** : aucune image ni aucun texte n'est envoyé à un service externe.
- Les captures d'écran de ce dépôt n'utilisent que des **données fictives**.

## API

| Méthode | Route | Rôle |
|---|---|---|
| `POST` | `/checkdoc/` | Pipeline complet : qualité → type → OCR → extraction → validation |
| `POST` | `/upload/` | Validation d'une photo d'identité |
| `GET` | `/health` | Vérification de disponibilité |

```bash
curl -X POST -F "file=@releve.jpg" http://127.0.0.1:5000/checkdoc/
```

Exemple de réponse (**données fictives**) :

```json
{
  "quality": "good",
  "quality_score": 0.97,
  "type": "Attestation de baccalauréat",
  "classification_confidence": 0.99,
  "data": {
    "nom": "DIARRA",
    "prenom": "Awa",
    "date_naissance": null,
    "lieu_naissance": null,
    "mention": "Bien",
    "serie": "TSE",
    "annee_obtention": "2022"
  },
  "validation": { "is_valid": false, "errors": ["Champ manquant : date_naissance"] },
  "timings_ms": { "quality": 120, "classification": 95, "ocr": 4200, "extraction": 9800 }
}
```

Si l'image est refusée, la réponse l'indique : `"quality": "bad"`, ou `"type": "inconnu"` avec
`best_guess` (meilleure hypothèse du classifieur, utile pour calibrer le seuil).

## Structure du projet

```
kalandoc/
├── app.py                  # Application FastAPI, chargement des services au démarrage
├── config.py               # Configuration (chemins, seuils, Ollama)
├── api/routes.py           # Routes HTTP
├── core/document_processor.py   # Orchestrateur du pipeline
├── services/
│   ├── model_service.py          # Chargement et inférence des modèles Keras
│   ├── quality_service.py        # Contrôle qualité
│   ├── classification_service.py # Type de document + seuil de rejet
│   ├── id_photo_service.py       # Validité de la photo d'identité
│   ├── ocr_service.py            # PaddleOCR
│   ├── extraction_service.py     # Texte OCR → champs structurés
│   └── validation_service.py     # Règles de validation
├── chains/extraction_chain.py    # Chaîne LangChain (LCEL) + Ollama
├── prompts/extraction.py         # Prompt d'extraction
├── schemas/                      # Un schéma Pydantic par type de document
├── utils/image_utils.py          # Préparation des images
├── models/                       # Modèles (non publiés) + description du contrat
└── notebooks/                    # Notebooks d'entraînement
```

**Activer l'extraction pour un type de document** : les classes sont déjà déclarées dans
`DOCUMENT_TYPES` (`config.py`). Il suffit de créer son schéma dans `schemas/` puis de
l'enregistrer dans `schemas/registry.py`.

## Jeu de données et résultats

**Constitution du jeu de données.** Plus de 10 000 fichiers ont d'abord été traités avec l'appui des
étudiants de la FST de Bamako. Ils ont ensuite été nettoyés et dédoublonnés, puis organisés de deux
façons selon la tâche :

| Tâche | Organisation des données |
|---|---|
| Classification du type de document | 4 catégories, correspondant aux 4 natures de document |
| Contrôle qualité | 2 classes : `good` et `bad` |

**Résultats des modèles**, mesurés sur le jeu de test.

| Modèle | Précision | Exactitude |
|---|:---:|:---:|
| Qualité (binaire : `good` / `bad`) | 81,6 % | 94,4 % |
| Type de document (4 classes) | 100 % | 74,4 % |

Ces données contiennent des informations personnelles : elles ne sont pas publiées (voir
[Confidentialité et modèles](#confidentialité-et-modèles)).

## Notebooks d'entraînement

Le dossier [`notebooks/`](notebooks/) contient les deux notebooks qui ont servi à créer les modèles :

| Notebook | Objectif |
|---|---|
| [`01_qualite_documents_vgg.ipynb`](notebooks/) | Classification binaire de la qualité des documents |
| [`02_classification_documents_vgg.ipynb`](notebooks/) | Classification multiclasse du type de document |

## Limites connues et pistes d'amélioration

- **Latence sur CPU** : le LLM est l'étape la plus lente. L'API traite un document à la fois ;
  une file de tâches asynchrone serait la suite logique pour un usage multi-utilisateurs.
- **Classification du type de document** : l'exactitude est de 74,4 %. Pistes : davantage d'exemples
  par classe, augmentation de données, réglage plus fin du transfert d'apprentissage. En attendant,
  le seuil de confiance écarte les prédictions incertaines au lieu de les renvoyer.
- **Écriture manuscrite** : PaddleOCR reconnaît mal le manuscrit, ce qui limite l'extraction aux
  documents imprimés (d'où l'absence d'extraction pour le certificat de nationalité).
- **Évaluation** : constituer un jeu annoté pour mesurer l'exactitude champ par champ et comparer
  OCR et LLM (3B, 7B...) de façon objective.
- **Contrôle croisé d'identité** : comparer nom, prénom et date de naissance entre les pièces d'un
  même dossier (agent LangGraph).
- **RAG sur les règles de conformité** : expliquer à l'étudiant pourquoi son dossier est incomplet,
  en citant la règle applicable.
- **Modèle vision-langage** : remplacer OCR + LLM par un modèle capable de lire directement le document,
  y compris le manuscrit.

## Auteur

**Modibo Khane Sissoko**

Projet réalisé au **CIAR-Mali**. Merci à l'équipe pour son accompagnement.
