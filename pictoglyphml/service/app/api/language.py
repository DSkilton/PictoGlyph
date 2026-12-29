import logging
import os
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI, HTTPException, Request

from app.schemas.language import LanguagePrediction, LanguageRequest
from app.services.language_embedding import InvalidImage
from app.services.language_index import NoNeighbours
from app.services.language_store import LanguageStore

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.language_model = None
    if os.environ.get("PICTOGLYPH_LANGUAGE_INDEX"):
        try:
            app.state.language_model = LanguageStore.configured().load()
        except Exception:
            logger.exception("Language index unavailable")
    yield
    app.state.language_model = None


router = APIRouter(tags=["language-prediction"], lifespan=lifespan)


@router.post("/predict/language")
def predict_language(payload: LanguageRequest, request: Request) -> LanguagePrediction:
    model = getattr(request.app.state, "language_model", None)
    if model is None:
        raise HTTPException(503, "Language index unavailable")
    try:
        return model.predict(payload)
    except FileNotFoundError as error:
        raise HTTPException(404, "Image file not found") from error
    except InvalidImage as error:
        raise HTTPException(422, str(error)) from error
    except NoNeighbours as error:
        raise HTTPException(409, str(error)) from error
