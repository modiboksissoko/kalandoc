import numpy as np

from config import (
    DOCUMENT_TYPES,
    CLASSIFICATION_THRESHOLD
)


class ClassificationService:

    def __init__(self, model_service):
        self.model_service = model_service

    def classify(self, image):

        prediction = self.model_service.predict_category(image)

        probabilities = prediction[0]

        class_index = int(np.argmax(probabilities))

        confidence = float(probabilities[class_index])

        # Vérification du seuil
        if confidence < CLASSIFICATION_THRESHOLD:

            return {
                "document_type": "inconnu",
                "confidence": confidence,
                "recognized": False,
                "best_guess": DOCUMENT_TYPES[class_index]
            }

        return {
            "document_type": DOCUMENT_TYPES[class_index],
            "confidence": confidence,
            "recognized": True
        }
