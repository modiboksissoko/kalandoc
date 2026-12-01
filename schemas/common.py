from pydantic import BaseModel, Field
from typing import Optional


class CommonFields(BaseModel):

    nom: Optional[str] = Field(
        default=None,
        description="Nom de famille de la personne"
    )

    prenom: Optional[str] = Field(
        default=None,
        description="Prénom ou ensemble des prénoms"
    )

    date_naissance: Optional[str] = Field(
        default=None,
        description="Date de naissance"
    )

    lieu_naissance: Optional[str] = Field(
        default=None,
        description="Lieu de naissance"
    )