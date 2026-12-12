from app.main import app
from app.api.observation_embedding import router

app.include_router(router)
