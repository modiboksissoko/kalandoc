import logging

from langchain_core.exceptions import OutputParserException
from langchain_ollama import ChatOllama
from pydantic import ValidationError

from config import (
    OLLAMA_MODEL,
    OLLAMA_BASE_URL,
    OLLAMA_NUM_CTX,
    OLLAMA_NUM_PREDICT,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_TIMEOUT
)

from prompts.extraction import EXTRACTION_PROMPT

logger = logging.getLogger(__name__)


class ExtractionChain:

    def __init__(self):

        self.llm = ChatOllama(

            model=OLLAMA_MODEL,

            base_url=OLLAMA_BASE_URL,

            temperature=0,

            num_ctx=OLLAMA_NUM_CTX,

            # Limite la sortie : sur CPU, chaque token coûte cher
            num_predict=OLLAMA_NUM_PREDICT,

            # Garde le modèle en mémoire entre deux requêtes
            keep_alive=OLLAMA_KEEP_ALIVE,

            client_kwargs={"timeout": OLLAMA_TIMEOUT}

        )

        # Une chaîne par schéma, construite une seule fois
        self._chains = {}

    # Cette fonction construit les chaines en fonction du schemas choisit (attestation de bac ou relévé de note)
    def build_chain(self, schema):

        if schema not in self._chains:

            structured_llm = self.llm.with_structured_output(
                schema,
                method="json_schema"
            )

            #On fait un seul essaie d'extration si la reponse est invalide
            self._chains[schema] = (
                EXTRACTION_PROMPT | structured_llm
            ).with_retry(
                retry_if_exception_type=(
                    OutputParserException,
                    ValidationError
                ),
                stop_after_attempt=2
            )

        return self._chains[schema]


    #Cette fonction extrait l'information correspondant au type de document grace à la construction dynamique des chaines
    def extract(self, document_type, ocr_text, schema):

        chain = self.build_chain(schema)

        result = chain.invoke({

            "document_type": document_type,

            "ocr_text": ocr_text

        })

        return result

    
    """Cette fonction charge le modèle en mémoire pour que la 1re requête soit rapide."""
    def warmup(self):
        
        try:
            self.llm.invoke("Réponds uniquement : OK")
            logger.info("Modèle Ollama %s prêt", OLLAMA_MODEL)

        except Exception:
            logger.warning(
                "Ollama injoignable ou modèle absent (%s). "
                "Lance `ollama pull %s`.",
                OLLAMA_BASE_URL,
                OLLAMA_MODEL
            )
