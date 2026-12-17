from typing import Annotated

from fastapi import APIRouter, HTTPException, Path

from app.schemas.symbol_similarity import SymbolSimilarityRequest, SymbolSimilarityResponse
from app.services.symbol_similarity_service import SymbolSimilarityService

router = APIRouter(tags=["symbol-similarity"])
symbol_similarity_service = SymbolSimilarityService()


@router.post("/symbols/{symbol_id}/similar", response_model=SymbolSimilarityResponse, response_model_by_alias=True)
def find_similar_symbols(symbol_id: Annotated[int, Path(gt=0)], request: SymbolSimilarityRequest) -> SymbolSimilarityResponse:
    try:
        return symbol_similarity_service.find_similar_symbols(symbol_id, request)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error