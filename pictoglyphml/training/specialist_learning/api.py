from pictoglyphml.configuration import learning as C
import os
import secrets
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

from pictoglyphml.training.visual_research.data import image_path
from pictoglyphml.training.specialist_learning.evidence import append_review, connect


def create_app(graph, root, token):
    if not token or len(token) < 24:
        raise ValueError('Set a local review token of at least 24 characters')
    app = FastAPI(title='PictoGlyph specialist learning')
    app.add_middleware(CORSMiddleware, allow_origins=['http://127.0.0.1:3000', 'http://localhost:3000'], allow_methods=['GET', 'POST'], allow_headers=['X-Review-Token', 'Content-Type'])

    def authorised(x_review_token: str = Header(default='')):
        if not secrets.compare_digest(x_review_token.encode(), token.encode()):
            raise HTTPException(401, 'Invalid local review token')

    class Review(BaseModel):
        reviewer: str = Field(min_length=1, max_length=200)
        decision: str
        corrected_label: str | None = Field(default=None, max_length=200)
        evidence: str = Field(min_length=1, max_length=4000)

    @app.get('/runs', dependencies=[Depends(authorised)])
    def runs():
        import json
        with connect(graph) as db:
            rows = db.execute('SELECT * FROM run ORDER BY rowid DESC LIMIT 100').fetchall()
        return [{'id':r['id'], 'configuration':json.loads(r['configuration']), 'metrics':json.loads(r['metrics'])} for r in rows]

    @app.get('/queue', dependencies=[Depends(authorised)])
    def queue(after: int = Query(0, ge=0), limit: int = Query(30, ge=1, le=100)):
        with connect(graph) as db:
            rows = db.execute('SELECT p.* FROM prediction p WHERE p.id>? AND NOT EXISTS(SELECT 1 FROM review r WHERE r.prediction_id=p.id) ORDER BY p.id LIMIT ?', (after, limit)).fetchall()
        return [{k:r[k] for k in ('id','run_id','sample_id','expected','predicted','score','release_hash','crop_hash')} for r in rows]

    @app.get('/crop/{prediction_id}', dependencies=[Depends(authorised)])
    def crop(prediction_id: int):
        import hashlib
        import io
        from PIL import Image
        with connect(graph) as db:
            row = db.execute('SELECT image_path,crop_hash FROM prediction WHERE id=?', (prediction_id,)).fetchone()
        if not row:
            raise HTTPException(404, 'Prediction not found')
        try:
            path = image_path(root, row['image_path'])
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != row['crop_hash']:
                raise HTTPException(409, 'Crop checksum changed')
            with Image.open(io.BytesIO(content)) as source:
                if source.width * source.height > C.MAX_IMAGE_PIXELS:
                    raise HTTPException(413, 'Crop too large')
                source.thumbnail((C.REVIEW_IMAGE_SIZE,C.REVIEW_IMAGE_SIZE)); buffer = io.BytesIO(); source.convert('RGB').save(buffer, format='PNG')
            return Response(buffer.getvalue(), media_type='image/png', headers={'Cache-Control':'no-store'})
        except (OSError, ValueError):
            raise HTTPException(404, 'Crop unavailable')

    @app.get('/history/{prediction_id}', dependencies=[Depends(authorised)])
    def history(prediction_id: int):
        with connect(graph) as db:
            return [dict(r) for r in db.execute('SELECT * FROM review WHERE prediction_id=? ORDER BY id', (prediction_id,))]

    @app.post('/review/{prediction_id}', dependencies=[Depends(authorised)])
    def review(prediction_id: int, value: Review):
        try:
            review_id = append_review(graph, prediction_id, **value.model_dump())
        except KeyError:
            raise HTTPException(404, 'Prediction not found')
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        return {'review_id':review_id}

    @app.get('/graph', dependencies=[Depends(authorised)])
    def edges(limit: int = Query(100, ge=1, le=1000)):
        with connect(graph) as db:
            return [dict(r) for r in db.execute('SELECT * FROM graph_edges LIMIT ?', (limit,))]
    return app


def main():
    import argparse
    import uvicorn
    p = argparse.ArgumentParser()
    p.add_argument('--graph', type=Path, default=C.output_root()/C.GRAPH_DIRECTORY/C.GRAPH_FILENAME); p.add_argument('--image-root', type=Path, required=True)
    args = p.parse_args()
    uvicorn.run(create_app(args.graph, args.image_root, os.environ.get(C.REVIEW_TOKEN_ENV)), host=C.REVIEW_API_HOST, port=C.REVIEW_API_PORT)


if __name__ == '__main__':
    main()
