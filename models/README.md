# Modèles

Les modèles entraînés **ne sont pas publiés** : ils ont été développés au CIAR-Mali sur des
documents réels contenant des données personnelles. Les notebooks qui ont servi à les créer
sont fournis dans [`../notebooks/`](../notebooks/).

## Fichiers attendus

Place ces trois fichiers (format Keras 3, `.keras`) dans ce dossier avant de lancer l'API :

| Fichier | Rôle | Sortie |
|---|---|---|
| `doc_quality1.keras` | Qualité du document (bonne / mauvaise) | 1 sigmoïde : `>= 0.5` → bonne qualité |
| `doc_category1.keras` | Type de document | softmax sur 4 classes (voir ci-dessous) |
| `valid_id1.keras` | Validité de la photo d'identité | 1 sigmoïde : `< 0.5` → photo valide |

## Contrat d'entrée (commun aux trois modèles)

- Image **RGB**, redimensionnée en **256 × 256** (interpolation bilinéaire)
- Valeurs normalisées dans **[0, 1]** (division par 255)
- Tenseur de forme `(1, 256, 256, 3)`, type `float32`

## Ordre des classes de `doc_category1.keras`

Il doit correspondre à `DOCUMENT_TYPES` dans `config.py` :

| Indice | Classe |
|---|---|
| 0 | acte de naissance |
| 1 | Attestation de baccalauréat |
| 2 | Certificat de nationalité |
| 3 | Relevé de notes |

Au démarrage, l'application vérifie que le nombre de sorties du modèle correspond au nombre de
classes déclarées.

## Utiliser vos propres modèles

Entraînez-les en suivant les notebooks, respectez le contrat ci-dessus, puis déposez les fichiers
ici. Si vous changez les classes, mettez à jour `DOCUMENT_TYPES` (`config.py`) et, pour activer
l'extraction d'un nouveau type, ajoutez un schéma dans `schemas/` et dans `schemas/registry.py`.
