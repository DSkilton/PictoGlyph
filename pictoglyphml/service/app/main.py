from fastapi import FastAPI

from app.api.language import router as language_router
from app.api.processing import router as processing_router
from app.api.similarity import router as similarity_router

app = FastAPI(title="PictoGlyph ML Service")
app.include_router(processing_router)
app.include_router(similarity_router)
app.include_router(language_router)


@app.get("/")
def root() -> dict[str, str]:
    return {"service": "PictoGlyph ML Service", "status": "running"}


@app.get("/health")
def health_check():
    return {"status": "ok"}