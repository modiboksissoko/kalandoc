# Notebooks d'entraînement

Ces notebooks documentent la création des modèles de classification d'images utilisés par
l'API (transfert d'apprentissage à partir de VGG).

| Notebook | Objectif |
|---|---|
| `01_qualite_documents_vgg.ipynb` | Classification binaire : le document est-il de qualité suffisante (net, lisible, complet) ? |
| `02_classification_documents_vgg.ipynb` | Classification multiclasse : de quel type de document s'agit-il ? |

> Les jeux de données (documents réels d'étudiants) et les modèles entraînés ne sont **pas**
> publiés pour des raisons de confidentialité. Les notebooks sont fournis **sans sorties
> d'exécution** : pour les rejouer, utilisez votre propre jeu de documents.

## Rejouer un notebook

1. Rassemblez vos images dans des dossiers par classe (voir la première cellule de chaque notebook).
2. Adaptez le chemin vers vos données.
3. Exécutez les cellules ; le modèle est exporté au format `.keras` (à placer dans `../models/`).
