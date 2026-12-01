from config import ID_PHOTO_THRESHOLD


class IdPhotoService:

    def __init__(self, model_service):
        self.model_service = model_service

    def check_validity(self, image):

        prediction = self.model_service.predict_validity(image)

        score = float(prediction[0][0])

        # Convention du modèle d'origine : sortie < seuil = photo valide
        return {
            "is_valid": score < ID_PHOTO_THRESHOLD,
            "score": score
        }
