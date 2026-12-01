from datetime import datetime


class ValidationService:

    DATE_FORMATS = [
        "%d/%m/%Y",
        "%Y-%m-%d",
        "%d-%m-%Y"
    ]

    def validate_date(self, value):

        if not value:
            return False

        for date_format in self.DATE_FORMATS:

            try:
                datetime.strptime(value, date_format)
                return True

            except ValueError:
                continue

        return False

    def validate(self, document_data):

        errors = []

        # Champs d'identité indispensables
        for field in ("nom", "prenom"):

            if not document_data.get(field):

                errors.append(f"Champ manquant : {field}")

        # Vérification de la moyenne
        moyenne = document_data.get("moyenne_generale")

        if moyenne is not None:

            if not 0 <= moyenne <= 20:

                errors.append(
                    "La moyenne doit être comprise entre 0 et 20"
                )

        # Vérification des dates
        date_fields = [
            "date_naissance",
            "date_delivrance",
            "date_expiration"
        ]

        for field in date_fields:

            value = document_data.get(field)

            if value and not self.validate_date(value):

                errors.append(
                    f"Format de date invalide pour {field}"
                )

        return {
            "is_valid": len(errors) == 0,
            "errors": errors
        }
