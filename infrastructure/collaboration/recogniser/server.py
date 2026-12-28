import asyncio
import json
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from PIL import Image
from starlette.concurrency import run_in_threadpool

from recogniser_model import Classifier, LIMIT


def build_app(directory):
    @asynccontextmanager
    async def startup(app):
        app.state.model = Classifier(directory)
        app.state.busy = asyncio.Lock()
        yield

    app = FastAPI(lifespan=startup, openapi_url=None, docs_url=None, redoc_url=None)

    def answer(data, status=200):
        return JSONResponse(data, status_code=status, headers={'Cache-Control':'no-store'})

    @app.get('/model')
    async def info():
        model = app.state.model
        metadata = dict(model.identity, ready=True, classes=len(model.labels))
        if len(json.dumps(model.labels).encode()) <= 15 * 1024:
            metadata['labels'] = model.labels
        return answer(metadata)

    @app.post('/predict')
    async def predict(request: Request):
        if request.headers.get('content-type', '').split(';', 1)[0].strip().lower() != 'image/jpeg':
            return answer({'error':'A JPEG crop is required.'}, 415)
        payload = bytearray()
        async for part in request.stream():
            if len(payload) + len(part) > LIMIT:
                return answer({'error':'The JPEG exceeds 220 KiB.'}, 413)
            payload.extend(part)
        if app.state.busy.locked():
            return answer({'error':'Recognition is busy. Please retry.'}, 503)
        async with app.state.busy:
            try:
                result = await run_in_threadpool(app.state.model.predict, payload)
            except (ValueError, OSError, SyntaxError, Image.DecompressionBombError):
                return answer({'error':'Choose a clear square JPEG crop between 64 and 1024 pixels.'}, 422)
            return answer(result)

    return app


app = build_app(os.environ.get('MODEL_DIR', '/model'))
