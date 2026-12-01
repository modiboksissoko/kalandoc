from config import QUALITY_THRESHOLD


class QualityService:

    def __init__(self, model_service):
        self.model_service = model_service

    def check_quality(self, image):

        prediction = self.model_service.predict_quality(
            image
        )

        score = float(prediction[0][0])

        return {
            "is_good": score >= QUALITY_THRESHOLD,
            "score": score
        }