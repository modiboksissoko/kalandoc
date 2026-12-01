from typing import Optional
from pydantic import Field
from schemas.common import CommonFields


class Transcript(CommonFields):

    moyenne_generale: Optional[float] = Field(
        default=None,
        description="Moyenne générale de l'étudiant"
    )

    mention: Optional[str] = Field(
        default=None,
        description="Mention obtenue"
    )

    annee_scolaire: Optional[str] = Field(
        default=None,
        description="Année scolaire du relevé"
    )