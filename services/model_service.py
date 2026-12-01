import logging

import keras
import numpy as np

from config import (
    QUALITY_MODEL_PATH,
    CATEGORY_MODEL_PATH,
    VALID_ID_MODEL_PATH,
    DOCUMENT_TYPES
)

logger = logging.getLogger(__name__)


class ModelService:

    def __init__(self):

        self.quality_model = None
        self.category_model = None
        self.valid_id_model = None

    def _load(self, path):

        if not path.exists():
            raise FileNotFoundError(f"Modèle introuvable : {path}")

        # compile=False : inutile pour l'inférence, chargement plus rapide
        return keras.models.load_model(path, compile=False)

    def load_models(self):

        self.quality_model = self._load(QUALITY_MODEL_PATH)

        self.category_model = self._load(CATEGORY_MODEL_PATH)

        self.valid_id_model = self._load(VALID_ID_MODEL_PATH)

        # Sécurité : DOCUMENT_TYPES doit correspondre au modèle
        n_outputs = self.category_model.output_shape[-1]

        if n_outputs != len(DOCUMENT_TYPES):
            raise ValueError(
                f"Le modèle de catégorie a {n_outputs} sorties mais "
                f"DOCUMENT_TYPES en liste {len(DOCUMENT_TYPES)} (config.py)."
            )

        #self._warmup()

    def _warmup(self):
        """Une première prédiction à vide : la 1re requête réelle ne la paie pas."""

        dummy = np.zeros((1, 256, 256, 3), dtype="float32")

        for model in (
            self.quality_model,
            self.category_model,
            self.valid_id_model
        ):
            model(dummy, training=False)

        logger.info("Modèles Keras chargés")

    # model(x) est plus rapide que model.predict(x) pour une seule image
    def predict_quality(self, image):

        return np.asarray(
            self.quality_model(image, training=False)
        )

    def predict_category(self, image):

        return np.asarray(
            self.category_model(image, training=False)
        )

    def predict_validity(self, image):

        return np.asarray(
            self.valid_id_model(image, training=False)
        )
