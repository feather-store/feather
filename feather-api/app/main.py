"""
Feather DB Cloud API — FastAPI application.

Architecture: multi-tenant via DBManager.
Each namespace (brand, org, tenant) gets an isolated .feather file.

Endpoints:
  GET  /health
  GET  /v1/namespaces
  GET  /v1/namespaces/{namespace}/stats

  POST /v1/{namespace}/vectors          — add a vector
  POST /v1/{namespace}/search           — search
  GET  /v1/{namespace}/records/{id}     — get metadata
  PUT  /v1/{namespace}/records/{id}     — update full metadata
  PUT  /v1/{namespace}/records/{id}/importance  — update importance
  POST /v1/{namespace}/records/{id}/link        — link two records
  POST /v1/{namespace}/batch            — several records, atomically
  POST /v1/{namespace}/save             — flush to disk

Record writes take `Idempotency-Key` (a retry gets the first response), and
PUTs take `If-Match: <version>` (a stale write is a 412): see app/writes.py.

Authentication: X-API-Key header (set FEATHER_API_KEY env var).
Startup fails if FEATHER_API_KEY is unset. To run without auth locally, set
FEATHER_DEV_MODE=1 explicitly — never on a reachable host.
"""

import math
import os
import time
import asyncio
import functools
import hashlib
import logging
import pathlib
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Optional, List, Tuple, Dict

from fastapi import FastAPI, HTTPException, Depends, Header, Query, Request, UploadFile, File, Form
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles

import feather_db
from feather_db import Metadata, ContextType, ScoringConfig
from feather_db.core import SearchFilter

from .db_manager import (AS_OF, AsOfError, DBManager, InvalidNamespaceError, NamespaceAliasError,
                         NamespaceHeldError, NamespaceLoadingError, NotOwnedError, RECOVER_RETRY_S,
                         write_error)
from . import errors
from .admission import Admission, classify as admission_class
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from .metrics import METRICS, classify, namespace_from_path
from . import writes
from .writes import Idem, Op
from .embedding import EMBEDDING, EMBED_BATCHER, SUPPORTED_MODELS, UpstreamError
from . import describe
from .fastparse import (parse_body, SearchBody, HybridBody, KeywordBody,
                        ContextChainBody, AddVectorBody, ImportBody)

from fastapi.responses import Response

try:                                    # orjson: several x faster JSON encoding
    import orjson

    def FastJSONResponse(payload) -> Response:
        return Response(orjson.dumps(payload), media_type="application/json")
except ImportError:                     # pragma: no cover
    FastJSONResponse = JSONResponse
from .models import (
    AddVectorRequest, SearchRequest, SearchResponse, SearchResultItem,
    KeywordSearchRequest, HybridSearchRequest,
    LinkRequest, UpdateImportanceRequest, UpdateMetadataRequest, PurgeRequest, EraseRequest, ByKeysRequest, HeatSelectRequest,
    BatchDeleteRequest, BatchWriteRequest, GetManyRequest, TouchManyRequest, AutoLinkRequest, EngineSettings, PlacementUpdate,
    MetadataOut, NamespaceStats, HealthResponse, AdminOverview,
    SeedRequest, ContextChainRequest, EdgesResponse, EdgeOut, IncomingEdgeOut,
    ContextChainNode, ContextChainEdge, ContextChainResponse,
    CreateNamespaceRequest, NamespaceSchema, SchemaAttribute,
    TopRecalledItem, OpsTimeseriesResponse, OpsTimeseriesPoint,
    ConnectionInfo, EmbeddingConfig, EmbeddingConfigUpdate,
    ImportRequest, ImportResponse, IngestTextRequest, MetadataIn,
    HierarchyNode, HierarchyResponse,
    AutoCompactRequest, QuantizeRequest, IndexStatsResponse, TagRequest,
)
import numpy as np
import json
import random


_PROCESS_START = time.time()

# ─────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("feather-api")

# ─────────────────────────────────────────────
# App lifecycle
# ─────────────────────────────────────────────
manager: Optional[DBManager] = None

# ── Background checkpointer ──────────────────────────────────────────────
# A full save rewrites the whole namespace file. Every mutation is already
# durable in the WAL, so saves are checkpoints, not a durability step: they run
# here, off the request path, when a namespace's WAL passes
# FEATHER_CHECKPOINT_WAL_MB or has been dirty for FEATHER_CHECKPOINT_MAX_AGE_S.
# (Before 0.19 a single DELETE rewrote the whole file — measured 15 deletes/s.)
_CKPT_WAL_BYTES = int(float(os.getenv("FEATHER_CHECKPOINT_WAL_MB", "64")) * 1024 * 1024)
_CKPT_MAX_AGE_S = float(os.getenv("FEATHER_CHECKPOINT_MAX_AGE_S", "300"))
_CKPT_POLL_S = float(os.getenv("FEATHER_CHECKPOINT_POLL_S", "5"))


def _checkpoint_pass():
    """One pass over the open namespaces. Runs on the write pool: a save, a
    reopen and even the WAL stat are disk work the event loop must not wait
    on."""
    for ns in list(manager.open_namespaces()):
        db = manager.peek(ns)
        if db is None:
            continue
        try:
            if write_error(db) is not None:
                # Never checkpoint a handle whose write failed: reopen it,
                # which replays the WAL that reached the disk.
                manager.recover(ns)
                continue
            wal = db.wal_size()
            if wal == 0:
                _last_save[ns] = time.time()
                continue
            age = time.time() - _last_save.setdefault(ns, time.time())
            if wal >= _CKPT_WAL_BYTES or age >= _CKPT_MAX_AGE_S:
                db.save()
                _last_save[ns] = time.time()
        except Exception:  # noqa: BLE001  (closed/deleted meanwhile, disk error)
            logger.exception("checkpoint of namespace %s failed", ns)


async def _checkpointer():
    while True:
        await asyncio.sleep(_CKPT_POLL_S)
        try:
            await asyncio.get_running_loop().run_in_executor(_WRITE_POOL, _checkpoint_pass)
        except Exception:  # noqa: BLE001
            logger.exception("checkpoint pass failed")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global manager
    logger.info("Starting Feather DB Cloud API...")
    # Opening every namespace is disk work: off the loop, like every other load.
    manager = await run_in_threadpool(DBManager)
    logger.info(f"Loaded namespaces: {manager.list_namespaces()}")
    EMBED_BATCHER.start()
    ckpt = asyncio.get_running_loop().create_task(_checkpointer())
    yield
    ckpt.cancel()
    await EMBED_BATCHER.stop()
    await EMBEDDING.aclose()
    logger.info("Shutting down — checkpointing and closing all DBs...")
    await run_in_threadpool(manager.close_all)

app = FastAPI(
    title="Feather DB Cloud API",
    description="REST API for Feather DB — embedded vector database with living context.",
    version=feather_db.__version__,
    lifespan=lifespan,
)


class _MetricsMiddleware:
    """Pure ASGI middleware. @app.middleware("http") wraps every request in
    Starlette's BaseHTTPMiddleware, which adds a task and a body-streaming
    layer per request; this only observes the response status."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope.get("path", "")
        if path.startswith("/admin") or path.startswith("/static") or path.startswith("/app"):
            return await self.app(scope, receive, send)   # don't count static asset hits
        t0 = time.perf_counter()
        status = {"code": 500}

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            METRICS.record(
                op=classify(scope.get("method", "GET"), path),
                latency_ms=(time.perf_counter() - t0) * 1000,
                namespace=namespace_from_path(path),
                status=status["code"],
            )


class _IdempotencyGuard:
    """Refuse an Idempotency-Key on a write route that cannot honour it
    (writes.key_unsupported): the caller is relying on it, and ignoring it
    would apply a retried import twice."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and writes.key_unsupported(scope.get("method", ""), scope.get("path", "")):
            if any(k.lower() == b"idempotency-key" for k, _ in scope.get("headers", [])):
                resp = JSONResponse(status_code=400, content={
                    "detail": f"{scope['method']} {scope['path']} does not support Idempotency-Key"})
                return await resp(scope, receive, send)
        return await self.app(scope, receive, send)


class _AsOfScope:
    """`X-Feather-As-Of: time:<unix s> | generation:<n> | tag:<name>` serves a
    read from the namespace as it was at that commit (DB.open(..., as_of=)):
    DBManager.get() returns a read-only handle at it for this request. A
    write carrying it is refused: the past is read-only, and applying the
    write to the live namespace instead would be worse."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        value = None
        for k, v in scope.get("headers", []):
            if k.lower() == b"x-feather-as-of":
                value = v.decode("latin-1").strip()
                break
        if value is None:
            return await self.app(scope, receive, send)
        if admission_class(scope.get("method", "GET"), scope.get("path", "")) != "read":
            resp = JSONResponse(status_code=400, content=errors.body(
                400, f"{scope.get('method')} {scope.get('path')}: a request with X-Feather-As-Of "
                "reads the past and cannot write", "read_only"))
            return await resp(scope, receive, send)
        token = AS_OF.set(value)
        try:
            await self.app(scope, receive, send)
        finally:
            AS_OF.reset(token)


# Last added = outermost: metrics sees every response, 429s included;
# admission refuses before any body is read or any work is queued.
app.add_middleware(_AsOfScope)
app.add_middleware(_IdempotencyGuard)
app.add_middleware(Admission)
app.add_middleware(_MetricsMiddleware)

_default_openapi = app.openapi


def _openapi_with_body_schemas():
    if app.openapi_schema:
        return app.openapi_schema
    schema = _default_openapi()
    comps = schema.setdefault("components", {}).setdefault("schemas", {})
    for name, sub in _EXTRA_SCHEMAS.items():
        comps.setdefault(name, sub)
    return schema


app.openapi = _openapi_with_body_schemas


@app.exception_handler(NotOwnedError)
async def _not_owned(request: Request, exc: NotOwnedError):
    # Sharded deployment: this process doesn't own the namespace. 421 tells the
    # gateway (or a misconfigured client) where it lives instead of opening the
    # file here — two owners would corrupt it (the engine's file lock would
    # refuse anyway).
    # Not retryable HERE: the request is fine, but only the owner can serve it.
    return JSONResponse(status_code=421, content=errors.body(
        421, f"namespace '{exc.namespace}' is owned by shard {exc.owner}",
        namespace=exc.namespace, owner_shard=exc.owner, this_shard=exc.this_shard))


ClosedError = getattr(feather_db, "ClosedError", None)


_CLOSED_ATTEMPTS = 5


def _retry_closed(fn, *args, **kwargs):
    """Run a route body; if a namespace it used was closed under it (idle
    close, a placement move), run it again on a fresh handle. Safe:
    ClosedError is raised before the engine call does anything, and the
    closer takes the namespace's write lock, so no write is ever half done.
    More than one retry: with a short FEATHER_IDLE_CLOSE_S a loaded host can
    lose the reopened handle too (seen in CI at 1 ms)."""
    for attempt in range(_CLOSED_ATTEMPTS):
        try:
            return fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001
            if ClosedError is None or not isinstance(e, ClosedError) or attempt == _CLOSED_ATTEMPTS - 1:
                raise


if ClosedError is not None:
    @app.exception_handler(ClosedError)
    async def _closed(request: Request, exc: Exception):
        # Closed on every attempt under the same request: let the client retry.
        return JSONResponse(status_code=503, headers={"Retry-After": "1"},
                            content=errors.body(503, f"namespace reopening: {exc}", "namespace_reopening"))


@app.exception_handler(NamespaceLoadingError)
async def _namespace_loading(request: Request, exc: NamespaceLoadingError):
    # An upload of this namespace is being loaded. Nothing is wrong with the
    # request; it will succeed once the load finishes.
    return JSONResponse(status_code=503, headers={"Retry-After": "1"},
                        content=errors.body(503, str(exc), "namespace_loading", namespace=exc.namespace))


@app.exception_handler(AsOfError)
async def _as_of_unavailable(request: Request, exc: AsOfError):
    # No such commit, tag or history (ValueError from DB.open(..., as_of=)).
    return JSONResponse(status_code=400, content=errors.body(400, str(exc), "as_of_unavailable"))


@app.exception_handler(NamespaceHeldError)
async def _namespace_held(request: Request, exc: NamespaceHeldError):
    # A placement move's source still holds the file until its checkpoint ends.
    return JSONResponse(status_code=503, headers={"Retry-After": "1"},
                        content=errors.body(503, str(exc), "namespace_held", namespace=exc.namespace))


@app.exception_handler(StarletteHTTPException)
async def _http_error(request: Request, exc: StarletteHTTPException):
    return JSONResponse(status_code=exc.status_code, content=errors.of(exc),
                        headers=getattr(exc, "headers", None))


@app.exception_handler(RequestValidationError)
async def _validation_error(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content=errors.body(422, jsonable_encoder(exc.errors())))


@app.exception_handler(InvalidNamespaceError)
async def _invalid_namespace(request: Request, exc: InvalidNamespaceError):
    # Used to be a silent rewrite (`ni.ke` -> `nike`, sharing its file) or,
    # when nothing was left, an unhandled ValueError -> 500. A name the
    # filesystem folds onto an open namespace is a conflict, not a typo.
    alias = isinstance(exc, NamespaceAliasError)
    return JSONResponse(status_code=409 if alias else 400, content=errors.body(
        409 if alias else 400, str(exc), "namespace_alias" if alias else "invalid_namespace"))


async def _write_failed(request: Request, exc: Exception):
    # A WAL write or fsync failed: this write was NOT acknowledged, and the
    # namespace refuses writes until DBManager reopens it (next request or
    # checkpointer pass). Retryable, so 503 rather than an opaque 500.
    return JSONResponse(
        status_code=503,
        headers={"Retry-After": str(max(1, int(RECOVER_RETRY_S)))},
        content=errors.body(503, f"write not saved: {exc}", "write_failed"))


# Registered only when the engine has it: this app must still start on a
# feather-db wheel from before the write-failure handling.
if getattr(feather_db, "WriteFailedError", None) is not None:
    app.add_exception_handler(feather_db.WriteFailedError, _write_failed)


# ── Write pool ───────────────────────────────────────────────────────────
# Every sync route shares ONE AnyIO thread pool (40 threads). Writes block —
# on the namespace lock, the engine's exclusive lock and the WAL fsync — so a
# burst of them used to occupy the whole pool and queue searches behind them
# (measured: 64 ingest clients cut search throughput 85%). Write routes run on
# this separate bounded pool instead; searches keep the shared one.
_WRITE_POOL = ThreadPoolExecutor(
    max_workers=max(1, int(os.getenv("FEATHER_WRITE_THREADS", "8"))),
    thread_name_prefix="feather-write")


async def _in_write_pool(fn, *args):
    return await asyncio.get_running_loop().run_in_executor(
        _WRITE_POOL, functools.partial(_retry_closed, fn, *args))


def _metadata_in(data) -> MetadataIn:
    """Strict metadata validation (unknown keys -> 422) for msgspec-decoded bodies."""
    try:
        return MetadataIn.model_validate(data)
    except ValidationError as direct:
        # Re-validate as the nested field it used to be, so `detail` (type,
        # msg, loc) is exactly what pydantic reported before the msgspec path.
        errors = [{**err, "loc": ["body", "metadata", *err["loc"]]}
                  for err in direct.errors(include_url=False)]
        try:
            AddVectorRequest.model_validate({"id": 0, "vector": [0.0], "metadata": data}, from_attributes=True)
        except ValidationError as nested:
            errors = [{**err, "loc": ["body", *err["loc"]]}
                      for err in nested.errors(include_url=False) if err["loc"][:1] == ("metadata",)] or errors
        raise HTTPException(422, jsonable_encoder(errors))


# Hot routes decode their bodies with msgspec (app/fastparse.py) instead of
# pydantic. The pydantic models remain the documented request schemas: this
# puts them in the OpenAPI output exactly as FastAPI would have.
_EXTRA_SCHEMAS: Dict[str, dict] = {}


def _body_doc(model) -> dict:
    schema = model.model_json_schema(ref_template="#/components/schemas/{model}")
    for name, sub in schema.pop("$defs", {}).items():
        _EXTRA_SCHEMAS.setdefault(name, sub)
    _EXTRA_SCHEMAS.setdefault(model.__name__, schema)
    return {"requestBody": {"required": True, "content": {"application/json": {
        "schema": {"$ref": f"#/components/schemas/{model.__name__}"}}}}}


def _write_route(fn):
    """Run a (sync) route body on the write pool. FastAPI still sees the
    original signature through functools.wraps."""
    @functools.wraps(fn)
    async def wrapper(*args, **kwargs):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(_WRITE_POOL, functools.partial(_retry_closed, fn, *args, **kwargs))
    return wrapper

# ─────────────────────────────────────────────
# Mount Atlas-style admin SPA at /admin (static).
# Custom route for /admin/ serves index.html with no-cache headers so a fresh
# deploy is always picked up by the browser (was: aggressive caching of old JS
# left users stuck on stale state after a deploy).
# /dashboard redirects to /admin so old links keep working.
# ─────────────────────────────────────────────
from fastapi.responses import FileResponse, HTMLResponse

_STATIC_DIR = pathlib.Path(__file__).parent.parent / "static" / "admin"
_INDEX_HTML = _STATIC_DIR / "index.html"

# Under FEATHER_DEV_MODE with no FEATHER_API_KEY the server does not check the
# key at all (see verify_api_key), but the console still gates on one being
# present in localStorage, so a local dev box asked for a token it would then
# ignore. Seed it. This only ever runs on the configuration that has already
# disabled authentication and logged a warning about it — it grants nothing
# that was not already open, and the branch cannot be reached once
# FEATHER_API_KEY is set.
_DEV_UNLOCK = (
    "<script>/* FEATHER_DEV_MODE: auth is off server-side; seed the key the "
    "console gates on so it boots straight in. */"
    "try{localStorage.setItem('feather_admin_key','dev-mode');}catch(e){}</script>"
)


@app.get("/admin", include_in_schema=False)
@app.get("/admin/", include_in_schema=False)
def _admin_index():
    if not _INDEX_HTML.is_file():
        raise HTTPException(404, "admin SPA not deployed")
    headers = {"Cache-Control": "no-cache, no-store, must-revalidate"}
    if DEV_MODE and not API_KEY:
        html = _INDEX_HTML.read_text(encoding="utf-8")
        if "<head>" in html:
            html = html.replace("<head>", "<head>" + _DEV_UNLOCK, 1)
            return HTMLResponse(html, headers=headers)
    return FileResponse(
        str(_INDEX_HTML),
        media_type="text/html",
        headers=headers,
    )

if _STATIC_DIR.is_dir():
    # any other static subpath (we don't have any today, but safe to keep)
    app.mount("/admin/static", StaticFiles(directory=str(_STATIC_DIR)), name="admin_static")
else:
    logger.warning("admin static dir not found at %s", _STATIC_DIR)

# ─────────────────────────────────────────────
# Feather Desk at /app — the context workspace, distinct from /admin.
# /admin is an operator console: namespaces, index stats, compaction. /app is
# for the person whose memory this is — scopes as a working surface, trust and
# belief shown rather than flattened into rows. Served same-origin so the page
# never needs CORS or a second credential path.
# ─────────────────────────────────────────────
_WEB_DIR = pathlib.Path(__file__).parent.parent.parent / "feather-web"
_WEB_INDEX = _WEB_DIR / "index.html"

@app.get("/app", include_in_schema=False)
@app.get("/app/", include_in_schema=False)
def _web_index():
    if not _WEB_INDEX.is_file():
        raise HTTPException(404, "Feather Desk not deployed")
    return FileResponse(
        str(_WEB_INDEX),
        media_type="text/html",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )

if _WEB_DIR.is_dir():
    app.mount("/app/static", StaticFiles(directory=str(_WEB_DIR)), name="web_static")


@app.get("/dashboard", include_in_schema=False)
@app.get("/dashboard/", include_in_schema=False)
def _dashboard_redirect():
    return RedirectResponse(url="/admin/", status_code=308)

@app.get("/", include_in_schema=False)
def _root():
    return RedirectResponse(url="/admin/", status_code=308)

# ─────────────────────────────────────────────
# Auth middleware
# ─────────────────────────────────────────────
API_KEY  = os.getenv("FEATHER_API_KEY", "")
DEV_MODE = os.getenv("FEATHER_DEV_MODE", "").lower() in ("1", "true", "yes")

# Fail closed. Running without a key leaves every namespace readable AND
# deletable by anyone who can reach the port — so an unset key is a startup
# error, not a silent downgrade to open access. Opting out has to be explicit
# and has to be visible in the process environment, which is why it's a
# separate variable rather than an empty-key sentinel: the official container
# image ships FEATHER_API_KEY="" by default, and that default must not be
# the thing that decides whether auth is on.
if not API_KEY and not DEV_MODE:
    raise RuntimeError(
        "FEATHER_API_KEY is not set — refusing to start with authentication "
        "disabled.\n"
        "  Production:  set FEATHER_API_KEY=<a strong random key>\n"
        "  Local dev:   set FEATHER_DEV_MODE=1 to run without auth "
        "(never do this on a reachable host)."
    )

if DEV_MODE and not API_KEY:
    logger.warning(
        "FEATHER_DEV_MODE=1 and no FEATHER_API_KEY: authentication is DISABLED. "
        "Every endpoint, including delete and purge, is open to anyone who can "
        "reach this port."
    )


def verify_api_key(x_api_key: str = Header(default="")):
    if not API_KEY:
        return   # dev mode — explicitly opted in via FEATHER_DEV_MODE
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")

# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
# The accepted top-level metadata schema. Anything else is rejected rather than
# silently discarded — see the import path and MetadataIn.model_config.
_METADATA_KEYS = {
    "timestamp", "importance", "type", "source", "content", "tags_json",
    "namespace_id", "entity_id", "attributes", "confidence", "ttl", "valid_at",
    # accepted on input and ignored (server-owned), but not an error to send back
    "recall_count", "last_recalled_at", "links",
}


def _meta_from_model(m_in, default_ns: str = "") -> Metadata:
    """A field the request omits (null) takes the API's default; a value it
    gives — 0 and "" included — is stored as given, exactly as embedded
    Feather stores it. (0 and "" used to be read as "omitted", so the same
    Metadata written over HTTP and in-process came back different.)"""
    meta = Metadata()
    meta.timestamp       = m_in.timestamp if m_in.timestamp is not None else int(time.time())
    meta.importance      = m_in.importance
    meta.type            = ContextType(int(m_in.type))
    meta.source          = m_in.source
    meta.content         = m_in.content
    meta.tags_json       = m_in.tags_json
    meta.namespace_id    = m_in.namespace_id if m_in.namespace_id is not None else default_ns
    meta.entity_id       = m_in.entity_id
    meta.confidence      = m_in.confidence
    meta.ttl             = m_in.ttl
    meta.valid_at        = getattr(m_in, "valid_at", None) or 0
    if getattr(m_in, "key", None):
        meta.key = m_in.key
    if getattr(m_in, "recall_count", None) is not None:
        meta.recall_count = m_in.recall_count
    if getattr(m_in, "last_recalled_at", None) is not None:
        meta.last_recalled_at = m_in.last_recalled_at
    if getattr(m_in, "edges", None):
        meta.edges = [feather_db.Edge(e.target_id, e.rel_type, e.weight) for e in m_in.edges]
    for k, v in m_in.attributes.items():
        meta.set_attribute(k, v)
    return meta


def _keep_identity(meta: Metadata, m_in, old) -> None:
    """For a replacing write (PUT, batch update): the request's edges and key
    when it gives them, else the record's — they are not content, and the
    common PUT that only means to change content must not unlink it."""
    if _is_dead_meta(old):
        return
    if m_in is None or m_in.edges is None:
        meta.edges = list(old.edges)
    if m_in is None or m_in.key is None:
        meta.key = getattr(old, "key", "")
    if m_in is None or getattr(m_in, "valid_at", None) is None:
        meta.valid_at = getattr(old, "valid_at", 0)


def _with_version(response: Response, body: dict, result) -> dict:
    """A single-record write's response: the new `version`, also as the ETag
    the next If-Match sends back."""
    out = writes.respond(response, body, result, lambda r: {"version": r.versions[-1]})
    if result is not None and response is not None:
        response.headers["ETag"] = writes.etag(result.versions[-1])
    return out


def _meta_to_model(meta: Metadata) -> MetadataOut:
    return MetadataOut(
        timestamp       = meta.timestamp,
        importance      = meta.importance,
        type            = int(meta.type),
        source          = meta.source,
        content         = meta.content,
        tags_json       = meta.tags_json,
        namespace_id    = meta.namespace_id,
        entity_id       = meta.entity_id,
        attributes      = dict(meta.attributes),
        confidence      = meta.confidence,
        ttl             = meta.ttl,
        valid_at        = meta.valid_at,
        recall_count    = meta.recall_count,
        last_recalled_at= meta.last_recalled_at,
        links           = list(meta.links),
        version         = getattr(meta, "version", 0),
        key             = getattr(meta, "key", ""),
        edges           = [{"target_id": e.target_id, "rel_type": e.rel_type, "weight": e.weight}
                           for e in meta.edges],
    )


def _build_filter(req: SearchRequest) -> Optional[SearchFilter]:
    has_filter = any([
        req.namespace_id, getattr(req, "namespace_prefix", None), getattr(req, "types", None),
        req.entity_id, req.attributes_match,
        req.source, req.source_prefix, req.importance_gte,
        req.tags_contains, req.timestamp_after, req.timestamp_before,
        getattr(req, "valid_after", None) is not None,
        getattr(req, "valid_before", None) is not None,
        getattr(req, "confidence_gte", None) is not None,
    ])
    if not has_filter:
        return None

    f = SearchFilter()
    if req.namespace_id:      f.namespace_id    = req.namespace_id
    if getattr(req, "namespace_prefix", None):
        f.namespace_prefix = req.namespace_prefix
    if getattr(req, "types", None):
        f.types = [ContextType(int(t)) for t in req.types]
    if req.entity_id:         f.entity_id       = req.entity_id
    if req.attributes_match:  f.attributes_match = req.attributes_match
    if req.source:            f.source          = req.source
    if req.source_prefix:     f.source_prefix   = req.source_prefix
    if req.importance_gte is not None: f.importance_gte = req.importance_gte
    if getattr(req, "confidence_gte", None) is not None:
        f.confidence_gte = req.confidence_gte
    if req.tags_contains:     f.tags_contains   = req.tags_contains
    if req.timestamp_after:   f.timestamp_after = req.timestamp_after
    if req.timestamp_before:  f.timestamp_before = req.timestamp_before
    if getattr(req, "valid_after", None) is not None:
        f.valid_after = req.valid_after
    if getattr(req, "valid_before", None) is not None:
        f.valid_before = req.valid_before
    return f


def _build_scoring(req: SearchRequest) -> Optional[ScoringConfig]:
    if req.scoring_half_life is None and req.scoring_weight is None:
        return None
    # `is None`, not `or`: weight 0 (no recency) and floor 0 (plain cosine)
    # are values, and `or` turned them into the defaults.
    def given(v, default):
        return default if v is None else v
    return ScoringConfig(
        half_life       = given(req.scoring_half_life, 30.0),
        weight          = given(req.scoring_weight, 0.3),
        min             = given(req.scoring_min, 0.0),
        relevance_floor = given(getattr(req, "scoring_relevance_floor", None), -1.0),
    )


def _established_dim(db, modality: str = "text"):
    """The dim of `modality`'s index IF it already exists, else None.

    A namespace has no fixed dimension until its first vector lands — the engine
    adopts that vector's length (vec.size()). An empty namespace's db.dim() only
    reports the server default (768); treating that as the real dim is exactly
    what silently forced every non-768 embedding to be padded or rejected. So we
    enforce a dim ONLY once the index actually exists; otherwise the first
    inserted vector is free to define any dimension."""
    try:
        if modality in set(db.modality_names()):
            return db.dim(modality)
    except Exception:
        pass
    return None


def _check_query_dim(db, vector, modality: str):
    """Reject a query whose length doesn't match an *established* index dim,
    with a clean 400 instead of letting the C++ HNSW read out of bounds."""
    expected = _established_dim(db, modality)
    if expected and len(vector) != expected:
        raise HTTPException(
            400,
            f"Query vector dim {len(vector)} != index dim {expected} "
            f"for modality '{modality}'",
        )
    # A zero vector has no direction, so its similarity to anything is undefined
    # — but the engine ranks by L2 and will happily return confident-looking
    # rows (measured: top score 0.500 against an all-zero query). An empty
    # string embeds to exactly this, so it is a plausible client bug rather than
    # a hypothetical, and a UI will present the result as genuine matches.
    if vector is not None and len(vector):
        arr = np.asarray(vector, dtype=np.float32)
        if not np.any(arr):
            raise HTTPException(
                400,
                "Query vector is all zeros: a zero-norm vector has no direction, "
                "so similarity against it is undefined. This usually means an "
                "empty string was embedded.",
            )


# Bounded thread pool so a large auto-embed import fires provider calls
# concurrently instead of one-at-a-time (each EMBEDDING.embed is a blocking HTTP
# call; the config lock is only held briefly, so concurrent calls are safe).
_EMBED_WORKERS = max(1, int(os.getenv("FEATHER_EMBED_CONCURRENCY", "8")))


def _embed_many(texts: List[str]) -> List[Tuple[Optional[list], Optional[str]]]:
    """Embed many strings concurrently, preserving order. Returns one
    (vector, error) tuple per input — never raises for a single bad item."""
    if not texts:
        return []
    out: List[Tuple[Optional[list], Optional[str]]] = [(None, None)] * len(texts)
    CHUNK = 96   # provider-side batch: one HTTP request embeds up to 96 texts
    chunks = [list(range(s, min(len(texts), s + CHUNK))) for s in range(0, len(texts), CHUNK)]

    def work(idx: List[int]):
        try:
            vecs = EMBEDDING.embed_many([texts[i] for i in idx])
            return [(i, v, None) for i, v in zip(idx, vecs)]
        except Exception:  # noqa: BLE001 — isolate the failing item(s)
            res = []
            for i in idx:
                try:
                    res.append((i, EMBEDDING.embed(texts[i]), None))
                except Exception as e:  # noqa: BLE001
                    res.append((i, None, str(e)))
            return res

    workers = min(_EMBED_WORKERS, len(chunks))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(work, chunks):
            for i, vec, err in res:
                out[i] = (vec, err)
    return out


# Throttled save. A single db.save() rewrites the WHOLE namespace file (and the
# persisted HNSW graph). Calling it on every import batch makes incremental bulk
# loading O(batches × filesize) — the file is re-serialized in full each call, so
# it gets slower as the namespace grows. add_batch is WAL-logged, so data is
# durable WITHOUT a full save (the WAL is replayed on load; save() clears it).
# We therefore save at most once per FEATHER_IMPORT_SAVE_INTERVAL_S per namespace,
# plus an explicit flush and the shutdown save_all().
_IMPORT_SAVE_INTERVAL_S = float(os.getenv("FEATHER_IMPORT_SAVE_INTERVAL_S", "30"))
_last_save: Dict[str, float] = {}


def _throttled_save(namespace: str, db, force: bool = False) -> bool:
    """Checkpoint on the request path only when explicitly asked (flush=true).
    Everything else is left to the background checkpointer (see lifespan):
    the WAL already makes each write durable."""
    if force:
        db.save()
        _last_save[namespace] = time.time()
        return True
    return False

# ─────────────────────────────────────────────
# Routes — health & meta
# ─────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health():
    return HealthResponse(
        status="ok",
        version=feather_db.__version__,
        namespaces_loaded=len(manager.open_namespaces()),
        namespaces_known=len(manager.list_namespaces()),
        admission=Admission.stats(),
    )

@app.get("/v1/namespaces", tags=["meta"], dependencies=[Depends(verify_api_key)])
def list_namespaces():
    return {"namespaces": manager.list_namespaces()}


@app.post("/v1/namespaces", status_code=201, tags=["meta"],
          dependencies=[Depends(verify_api_key)])
def create_namespace(req: CreateNamespaceRequest):
    """Create an empty namespace (a new .feather file on disk).

    A namespace has no fixed dimension until its first vector — pass an optional
    `dim` to pin it up front (so the dashboard shows the right dimension and
    clients get an early 400 on mismatch). With no data yet this is only a
    reported default; the first inserted vector is what truly fixes the dim."""
    db = manager.get(req.name, dim=req.dim)
    db.save()
    return {"name": req.name, "dim": db.dim(), "created": True}


@app.delete("/v1/namespaces/{namespace}", tags=["meta"],
            dependencies=[Depends(verify_api_key)])
def delete_namespace(namespace: str):
    """Hard-delete a namespace. Drops in-memory state + removes .feather + .wal from disk."""
    if namespace not in manager.list_namespaces():
        raise HTTPException(404, f"Namespace '{namespace}' not found")
    removed = manager.delete(namespace)
    return {"namespace": namespace, "deleted": bool(removed)}


def _is_dead_meta(meta) -> bool:
    """THE definition of "this record no longer exists". Use it everywhere.

    A record can be dead in two different ways and both must always be checked:
      * `db.forget()` (what DELETE /records/{id} calls) blanks the content and
        sets source="_forgotten" — it does NOT touch attributes.
      * The API's soft-delete path sets the "_deleted" attribute.

    Endpoints previously repeated these conditions inline, and one of them
    (list_records) checked only "_deleted". Deleted records kept appearing in
    listings forever while every other endpoint 404'd on them. Keep this as the
    single definition so the endpoints cannot drift apart again.
    """
    if meta is None:
        return True
    if meta.source == "_forgotten":
        return True
    if meta.get_attribute("_deleted") == "true":
        return True
    return False


def _get_meta(db, rec_id: int, include_dead: bool = False):
    """get_metadata(), with tombstones when asked — on a wheel older than
    include_dead (0.22), get_metadata() returns them anyway."""
    try:
        return db.get_metadata(rec_id, include_dead=include_dead)
    except TypeError:
        return db.get_metadata(rec_id)


def _is_dead_record(db, rec_id: int) -> bool:
    """True if a record is missing, forgotten, or soft-deleted."""
    return _is_dead_meta(db.get_metadata(rec_id))


def _prune_edges_to(db, dead_id: int) -> int:
    """Cascade: remove every edge in every record that points to `dead_id`.
    Called whenever a record is deleted so graph state stays consistent.
    Returns the number of edges removed.
    """
    # The engine's reverse index names exactly the records that point at
    # dead_id: O(in-degree). This used to fetch the metadata of EVERY record in
    # Python (O(N) per delete), and only walked "text"-modality ids, so edges
    # from records stored under another modality were never pruned.
    return _prune_edges_to_set(db, [dead_id])


def _prune_edges_to_set(db, dead_ids) -> int:
    """One-pass cascade for a *batch* delete: remove every edge pointing at any
    id in `dead_ids`. Unlike calling _prune_edges_to per id (O(deleted × records)),
    this sweeps all records exactly once."""
    ops, removed = _prune_ops(db, dead_ids)
    writes.apply(db, ops)
    return removed


def _prune_ops(db, dead_ids):
    """The writes that remove every edge pointing at an id in `dead_ids`, and
    how many edges they remove. Returned rather than applied, so a delete can
    put them in the same atomic batch as its forgets."""
    dead = set(dead_ids)
    sources = set()
    for d in dead:
        for inc in db.get_incoming(d):
            if inc.source_id not in dead:
                sources.add(inc.source_id)
    ops, removed = [], 0
    for rec_id in sorted(sources):
        meta = db.get_metadata(rec_id)
        if meta is None:
            continue
        current = list(meta.edges)
        kept = [e for e in current if e.target_id not in dead]
        if len(kept) != len(current):
            meta.edges = kept
            ops.append(Op("update", rec_id, meta))
            removed += len(current) - len(kept)
    return ops, removed


def _prune_dead_edges(db) -> int:
    """Sweep every record's edges and drop ones pointing at deleted / forgotten /
    missing records. Returns the number of dead edges removed.
    """
    all_ids = set(db.get_all_ids(modality="text"))
    # cache liveness so we don't re-fetch metadata per edge
    live: dict[int, bool] = {}
    def is_live(rid: int) -> bool:
        if rid in live:
            return live[rid]
        live[rid] = (rid in all_ids) and not _is_dead_record(db, rid)
        return live[rid]
    removed = 0
    for rec_id in all_ids:
        if not is_live(rec_id):
            continue
        meta = db.get_metadata(rec_id)
        if meta is None:
            continue
        current = list(meta.edges)
        kept    = [e for e in current if is_live(e.target_id)]
        if len(kept) != len(current):
            meta.edges = kept
            db.update_metadata(rec_id, meta)
            removed += len(current) - len(kept)
    return removed


def _all_record_ids(db) -> list:
    """Every id that has metadata, regardless of which modality holds its
    vector. Falls back to the "text" index on older cores without all_ids()."""
    try:
        return db.all_ids()
    except AttributeError:
        return db.get_all_ids(modality="text")


def _modalities(db) -> list:
    """Actual modality names present (e.g. a pipeline may name them
    "embeddings"); falls back to ["text"] on older cores or empty DBs."""
    try:
        names = list(db.modality_names())
    except AttributeError:
        names = []
    return names or ["text"]


def _primary_modality(db) -> str:
    mods = _modalities(db)
    return "text" if "text" in mods else mods[0]


def _primary_dim(db) -> int:
    try:
        return db.dim(_primary_modality(db))
    except Exception:
        try:
            return db.dim()
        except Exception:
            return 0


def _live_record_count(db) -> int:
    """Walk metadata, skipping soft-deleted ones."""
    n = 0
    for record_id in _all_record_ids(db):
        meta = db.get_metadata(record_id)
        if _is_dead_meta(meta):
            continue
        n += 1
    return n


@app.get("/v1/namespaces/{namespace}/stats", response_model=NamespaceStats,
         tags=["meta"], dependencies=[Depends(verify_api_key)])
def namespace_stats(namespace: str):
    try:
        db = manager.get(namespace, create=False)
    except KeyError:
        raise HTTPException(404, f"Namespace '{namespace}' not found")
    return NamespaceStats(
        namespace  = namespace,
        db_path    = f"{namespace}.feather",
        dim        = _primary_dim(db),
        modalities = _modalities(db),
        records    = _live_record_count(db),
    )


@app.get("/v1/admin/placement", tags=["admin"], dependencies=[Depends(verify_api_key)])
def get_placement(namespace: Optional[str] = None):
    """This shard's placement table, and (with `namespace`) whether this
    shard owns it, has it open, and can see its file — what a move checks
    before handing a namespace over."""
    out = manager.placement.state()
    if namespace is not None:
        out["namespace"] = {
            "name": namespace, "owner": manager.placement.owner(namespace),
            "open": namespace in manager.open_namespaces(),
            "has_file": os.path.exists(os.path.join(manager.data_dir(), f"{namespace}.feather"))}
    return out


@app.put("/v1/admin/placement", tags=["admin"], dependencies=[Depends(verify_api_key)])
@_write_route
def put_placement(req: PlacementUpdate):
    """Adopt a newer placement table (an older epoch is ignored), and hand
    over every open namespace this shard no longer owns: drained, checkpointed
    and closed, so the new owner can open it."""
    try:
        return manager.adopt_placement(req.epoch, req.overrides)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/v1/admin/overview", response_model=AdminOverview,
         tags=["meta"], dependencies=[Depends(verify_api_key)])
def admin_overview():
    """Aggregate stats for the dashboard overview screen."""
    items = []
    total = 0
    open_now = set(manager.open_namespaces())
    for name in manager.list_namespaces():
        try:
            if name in open_now:
                db = manager.get(name, create=False)
                n = _live_record_count(db)
                items.append({"name": name, "dim": _primary_dim(db),
                              "modalities": _modalities(db), "records": n, "open": True})
            else:
                # Not opened just to count it: what it held when last closed.
                st = manager.stats_of(name) or {}
                n = int(st.get("records") or 0)
                items.append({"name": name, "dim": st.get("dim"), "modalities": st.get("modalities", []),
                              "records": n, "open": False, "closed_at": st.get("closed_at")})
            total += n
        except Exception:
            continue
    items.sort(key=lambda x: x["records"], reverse=True)

    return AdminOverview(
        version       = feather_db.__version__,
        uptime        = int(time.time() - _PROCESS_START),
        dim           = int(os.getenv("FEATHER_DB_DIM", "768")),
        nsCount       = len(items),
        totalRecords  = total,
        topNamespaces = items[:10],
    )


# Max size for an uploaded .feather. Streamed to disk in 1 MiB chunks so we never
# hold the whole file in RAM — but the file IS loaded into the in-RAM HNSW index
# on adopt, so the cap also bounds peak memory on the (small) prod VM. Tune with
# FEATHER_MAX_UPLOAD_MB.
MAX_UPLOAD_BYTES = int(os.getenv("FEATHER_MAX_UPLOAD_MB", "256")) * 1024 * 1024


@app.post("/v1/admin/upload", tags=["meta"], dependencies=[Depends(verify_api_key)])
async def upload_feather(
    file: UploadFile = File(...),
    namespace: str = Form(...),
    overwrite: bool = Form(False),
):
    """Adopt a locally-built `.feather` file as a cloud namespace.

    Stream the upload straight into the data dir, validate its magic+version,
    atomically move it into place, and serve it — so it shows up in the
    dashboard immediately. This is the "push my local DB to the cloud" path:
    the graph, attributes and persisted HNSW index come over intact (no
    re-embedding, no per-record API calls).
    """
    namespace = (namespace or "").strip()
    if not namespace:
        raise HTTPException(400, "namespace is required")

    # Everything below is disk work and a database load, so none of it runs
    # on the event loop: one 256 MB upload used to stall every other request
    # on this worker for the whole copy and the whole load.
    staged, size = await run_in_threadpool(_stage_upload, file.file)
    try:
        db = await run_in_threadpool(manager.adopt, namespace, staged, overwrite)
    except FileExistsError:
        raise errors.APIError(
            409, f"Namespace '{namespace}' already exists. "
                 f"Re-send with overwrite=true to replace it.", "namespace_exists")
    except InvalidNamespaceError:
        raise                            # 400 / 409 via _invalid_namespace
    except ValueError as e:
        raise HTTPException(400, str(e))
    finally:
        # adopt() consumes the staged file on success and cleans it up on its
        # own errors, but NotOwnedError (sharding) and NamespaceLoadingError
        # are raised before that — leaving up to FEATHER_MAX_UPLOAD_MB behind.
        _remove_quietly(staged)

    records, dim = await run_in_threadpool(lambda: (_live_record_count(db), db.dim()))
    return {
        "namespace": namespace,
        "records": records,
        "dim": dim,
        "bytes": size,
        "imported": True,
    }


def _remove_quietly(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _stage_upload(src) -> Tuple[str, int]:
    """Copy the received upload into a temp file in the data dir, so the final
    move is an atomic same-filesystem rename and a huge upload never lands in
    RAM. Runs on a worker thread."""
    fd, staged = tempfile.mkstemp(suffix=".upload", dir=manager.data_dir())
    size = 0
    try:
        with os.fdopen(fd, "wb") as out:
            while True:
                chunk = src.read(1 << 20)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        413, f"file exceeds {MAX_UPLOAD_BYTES // (1024*1024)} MB limit")
                out.write(chunk)
    except BaseException:
        _remove_quietly(staged)
        raise
    return staged, size


# ─────────────────────────────────────────────
# Routes — vector operations
# ─────────────────────────────────────────────
@app.post("/v1/{namespace}/vectors", status_code=201, tags=["vectors"],
          dependencies=[Depends(verify_api_key)], openapi_extra=_body_doc(AddVectorRequest))
async def add_vector(namespace: str, request: Request, response: Response,
                     idem: Idem = Depends(writes.idempotency)):
    req = await parse_body(request, AddVectorBody)
    return await _in_write_pool(_add_vector_impl, namespace, req, idem, response)


def _kept_metadata(db, rid: int, namespace: str):
    """A put that carries no metadata writes the vector only: a live record
    keeps its metadata (DB.add without meta). Called under the namespace lock."""
    existing = db.get_metadata(int(rid))
    if existing is not None:
        return existing
    meta = Metadata()
    meta.namespace_id = namespace
    return meta


def _add_vector_impl(namespace: str, req, idem: Idem = Idem(), response: Optional[Response] = None):
    db = manager.get(namespace)
    # `is not None`, not truthiness: `"metadata": {}` was a MetadataIn() before
    # the msgspec path, which stamps timestamp=now; a bare Metadata() is 1970.
    meta = (_meta_from_model(_metadata_in(req.metadata), namespace)
            if req.metadata is not None else None)       # None: the vector only
    vec = req.vector_array()

    # Reject a mismatch only against an *established* dim. On an empty namespace
    # the first vector defines the dim (any dimension allowed), so we never
    # coerce it to the server default.
    ns_dim = _established_dim(db, req.modality)
    if ns_dim and len(vec) != ns_dim:
        raise HTTPException(
            400,
            f"vector dim {len(vec)} != index dim {ns_dim} "
            f"for modality '{req.modality}'",
        )

    body = {"id": req.id, "namespace": namespace, "modality": req.modality}
    with manager.lock(namespace):
        if meta is None:
            meta = _kept_metadata(db, req.id, namespace)
        r = writes.prior(db, idem) or writes.apply(
            db, [Op("put", req.id, meta, vec, req.modality)], idem, body)
    return _with_version(response, body, r)


@app.post("/v1/{namespace}/search", response_model=SearchResponse, tags=["search"],
          dependencies=[Depends(verify_api_key)], openapi_extra=_body_doc(SearchRequest))
async def search_vectors(namespace: str, request: Request):
    req = await parse_body(request, SearchBody)
    return await run_in_threadpool(_retry_closed, _search_impl, namespace, req)


def _search_impl(namespace: str, req):
    try:
        db = manager.get(namespace, create=False)
    except KeyError:
        raise HTTPException(404, f"Namespace '{namespace}' not found")

    sf = _build_filter(req)
    sc = _build_scoring(req)
    q = req.vector_array()
    _check_query_dim(db, q, req.modality)

    # track=false keeps evaluation and monitoring traffic from mutating the
    # salience counters it is measuring. raw_score: the default score is a
    # ranking number, not a similarity (1/(1+L2^2)), so the engine computes the
    # exact cosine against the stored vector for the returned hits.
    raw = db.search(q, k=req.k, filter=sf, scoring=sc, modality=req.modality,
                    record_salience=req.track, with_cosine=req.raw_score)
    return _results_response(raw, req.include_metadata)


def _results_response(raw, include_metadata: bool = True):
    """Serialise hits straight from C++ dicts via orjson. Returning a Response
    skips FastAPI's response_model validation; the declared model still
    documents the shape (metadata additionally carries ttl/confidence)."""
    results = [r.to_dict(include_metadata) for r in raw]
    return FastJSONResponse({"results": results, "count": len(results)})


# No response_model: the route returns the flat metadata fields (unchanged, so
# existing callers keep working) PLUS `id`, a `metadata` mirror and an optional
# `vector`. A MetadataOut model would strip exactly those additions.
@app.get("/v1/{namespace}/records/{record_id}",
         tags=["records"], dependencies=[Depends(verify_api_key)])
def get_record(namespace: str, record_id: int, response: Response, include_vector: bool = False,
               modality: str = "text", include_deleted: bool = False):
    """Fetch one record.

    `include_vector=true` returns the stored vector. Without it there was no way
    to get a vector back out, so "find records like this one" and any offline
    clustering had to RE-EMBED text that had already been embedded — an API call
    and a cost per lookup, and only correct if the exact embedded text happened
    to be kept in `content`.

    The response also carries `id` and a `metadata` mirror so it can be read the
    same way as a search hit or a listing row; those nest under `metadata` while
    this route returned the metadata object bare, and client code written for one
    shape silently returned nothing on the other.
    """
    try:
        db = manager.get(namespace, create=False)
    except KeyError:
        raise HTTPException(404, f"Namespace '{namespace}' not found")

    meta = _get_meta(db, record_id, include_deleted)
    if meta is None or (_is_dead_meta(meta) and not include_deleted):
        raise HTTPException(404, f"Record {record_id} not found in namespace '{namespace}'")

    model = _meta_to_model(meta)
    body = model.model_dump() if hasattr(model, "model_dump") else model.dict()
    # Additive, not a replacement: the flat fields stay so existing callers keep
    # working, and `metadata` is added so the shape matches every other route.
    out = dict(body)
    out["id"] = record_id
    out["metadata"] = body
    if out.get("version"):
        response.headers["ETag"] = writes.etag(out["version"])
    if include_vector:
        try:
            vec = db.get_vector(record_id, modality)
            out["vector"] = [float(x) for x in vec] if vec is not None and len(vec) else None
        except Exception:
            out["vector"] = None
    return out


@app.put("/v1/{namespace}/records/{record_id}", tags=["records"],
         dependencies=[Depends(verify_api_key)])
@_write_route
def update_record_metadata(namespace: str, record_id: int, req: UpdateMetadataRequest,
                           response: Response, idem: Idem = Depends(writes.idempotency),
                           if_match: Optional[str] = Header(default=None)):
    """Replace a record's metadata. Its edges are kept: they belong to /link.
    With `If-Match: <version>` the write is refused (412) if the record changed
    since that version was read, instead of overwriting the change."""
    try:
        db = manager.get(namespace, create=False)
    except KeyError:
        raise HTTPException(404, f"Namespace '{namespace}' not found")

    # namespace_id omitted -> the URL's, as POST /vectors does. Without it a
    # PUT that did not repeat the namespace moved the record out of it.
    meta = _meta_from_model(req.metadata, namespace)
    expected = writes.if_match_version(if_match)
    body = {"id": record_id, "updated": True}
    with manager.lock(namespace):
        r = writes.prior(db, idem)
        if r is None:
            # update_metadata() replaces the whole record, edges and key
            # included: a PUT that omits them keeps the record's (it used to
            # unlink the record on every PUT). Read under the lock so a
            # concurrent link() is not overwritten; a forgotten record starts
            # fresh, as a re-add does.
            _keep_identity(meta, req.metadata, db.get_metadata(record_id))
            try:
                r = writes.apply(db, [Op("update", record_id, meta, expected=expected)], idem, body)
            except HTTPException as e:
                raise writes.precondition_failed(e)
    return _with_version(response, body, r)


@app.put("/v1/{namespace}/records/{record_id}/importance", tags=["records"],
         dependencies=[Depends(verify_api_key)])
@_write_route
def update_importance(namespace: str, record_id: int, req: UpdateImportanceRequest,
                      response: Response, idem: Idem = Depends(writes.idempotency),
                      if_match: Optional[str] = Header(default=None)):
    try:
        db = manager.get(namespace, create=False)
    except KeyError:
        raise HTTPException(404, f"Namespace '{namespace}' not found")

    expected = writes.if_match_version(if_match)
    body = {"id": record_id, "importance": req.importance}
    with manager.lock(namespace):
        r = writes.prior(db, idem)
        if r is None:
            meta = db.get_metadata(record_id)
            if _is_dead_meta(meta):
                raise HTTPException(404, f"Record {record_id} not found")
            meta.importance = req.importance
            try:
                r = writes.apply(db, [Op("update", record_id, meta, expected=expected)], idem, body)
            except HTTPException as e:
                raise writes.precondition_failed(e)
    return _with_version(response, body, r)


@app.post("/v1/{namespace}/records/get_many", tags=["records"],
          dependencies=[Depends(verify_api_key)])
async def get_many_records(namespace: str, req: GetManyRequest):
    """Read many records in one request: `records[i]` is `ids[i]`'s
    {id, metadata}, or null where GET /records/{id} would 404. An agent
    loading its working set reads every record in scope; one GET each was one
    round trip each."""
    return await run_in_threadpool(_retry_closed, _get_many_impl, namespace, req)


def _get_many_impl(namespace: str, req):
    try:
        db = manager.get(namespace, create=False)
    except KeyError:
        raise HTTPException(404, f"Namespace '{namespace}' not found")
    metas = db.get_metadata_many(req.ids, include_dead=req.include_deleted)
    return {"records": [
        None if m is None or (_is_dead_meta(m) and not req.include_deleted)
        else {"id": rid, "metadata": m.to_dict()}
        for rid, m in zip(req.ids, metas)]}


@app.post("/v1/{namespace}/records/{record_id}/link", tags=["records"],
          dependencies=[Depends(verify_api_key)])
@_write_route
def link_records(namespace: str, record_id: int, req: LinkRequest,
                 response: Response, idem: Idem = Depends(writes.idempotency)):
    """Link a record to another. As embedded link(): the source must exist
    (404 otherwise — this used to answer 200 "linked" without linking
    anything); the target may be a forward reference. A /batch link
    requires both."""
    try:
        db = manager.get(namespace, create=False)
    except KeyError:
        raise HTTPException(404, f"Namespace '{namespace}' not found")

    body = {"from_id": record_id, "to_id": req.to_id, "linked": True}
    with manager.lock(namespace):
        r = writes.prior(db, idem)
        if r is None:
            # As embedded link(): the source must be live (an edge from a
            # forgotten record would vanish); the target may not exist yet.
            if _is_dead_meta(db.get_metadata(record_id)):
                raise HTTPException(404, f"Record {record_id} not found")
            r = writes.apply(db, [Op("link", record_id, to_id=req.to_id, rel_type=req.rel_type,
                                     weight=req.weight, require_target=False)], idem, body)
    return _with_version(response, body, r)


@app.delete("/v1/{namespace}/records/{record_id}", tags=["records"],
            dependencies=[Depends(verify_api_key)])
@_write_route
def delete_record(namespace: str, record_id: int, response: Response,
                  idem: Idem = Depends(writes.idempotency), cascade: bool = True):
    try:
        db = manager.get(namespace, create=False)
    except KeyError:
        raise HTTPException(404, f"Namespace '{namespace}' not found")

    body = {}
    with manager.lock(namespace):
        # Before the existence check: a retry of a delete that succeeded finds
        # no record, and must get the first answer, not a 404.
        r = writes.prior(db, idem)
        if r is None:
            if _is_dead_meta(db.get_metadata(record_id)):
                raise HTTPException(404, f"Record {record_id} not found")
            # Cascade: drop any edges pointing at this id so the graph isn't
            # left with dangling pointers to a deleted record — in the same
            # atomic write as the forget, so a crash cannot leave them behind.
            prune, edges_pruned = _prune_ops(db, [record_id]) if cascade else ([], 0)
            body = {"id": record_id, "deleted": True, "edges_pruned": edges_pruned}
            r = writes.apply(db, [Op("forget", record_id)] + prune, idem, body)
            # No save(): the batch is WAL-logged, and the background
            # checkpointer folds it into the file.
    return writes.respond(response, body, r)


@app.post("/v1/{namespace}/records/batch_delete", tags=["records"],
          dependencies=[Depends(verify_api_key)])
@_write_route
def batch_delete(namespace: str, req: BatchDeleteRequest, response: Response,
                 idem: Idem = Depends(writes.idempotency)):
    """Delete many records in ONE pass: take the namespace lock once and forget
    every id. Every forget is WAL-logged (one fsync for the batch is shared via
    group commit); the background checkpointer folds them into the file.

    Targets = `ids` ∪ (all records with `entity_id`). `cascade` (default off)
    prunes graph edges to the deleted ids in a single sweep.
    """
    try:
        db = manager.get(namespace, create=False)
    except KeyError:
        raise HTTPException(404, f"Namespace '{namespace}' not found")
    prior = writes.prior(db, idem)        # before the checks a retry would fail
    if prior is not None:
        return writes.respond(response, {}, prior)

    ids = set(int(i) for i in (req.ids or []))
    if req.entity_id:
        try:
            ids |= set(db.ids_for_entity(req.entity_id))
        except Exception:
            pass
    if not ids:
        raise HTTPException(400, "provide 'ids' and/or 'entity_id' to delete")
    if len(ids) > 100_000:
        raise HTTPException(413, f"too many ids ({len(ids)}); cap is 100000 per call")

    ops = []
    not_found = 0
    with manager.lock(namespace):
        r = writes.prior(db, idem)
        if r is None:
            for rid in sorted(ids):
                if _is_dead_meta(db.get_metadata(rid)):
                    not_found += 1
                else:
                    ops.append(Op("forget", rid))
            deleted = len(ops)
            edges_pruned = 0
            if req.cascade and deleted:
                prune, edges_pruned = _prune_ops(db, ids)
                ops += prune
            body = {"namespace": namespace, "requested": len(ids), "deleted": deleted,
                    "not_found": not_found, "edges_pruned": edges_pruned,
                    "hint": "run POST /compact to reclaim space" if deleted else None}
            # One atomic batch: every forget and every pruned edge, or none.
            r = writes.apply(db, ops, idem, body)
        else:
            body = {}
    return writes.respond(response, body, r)


@app.delete("/v1/{namespace}/records/{from_id}/link/{to_id}", tags=["records"],
            dependencies=[Depends(verify_api_key)])
@_write_route
def unlink_records(namespace: str, from_id: int, to_id: int, response: Response,
                   idem: Idem = Depends(writes.idempotency)):
    """Remove a single edge from `from_id` to `to_id`. Returns the number of
    edges removed (0 if the edge didn't exist, 1+ if multiple rel_types matched).
    """
    try:
        db = manager.get(namespace, create=False)
    except KeyError:
        raise HTTPException(404, f"Namespace '{namespace}' not found")
    with manager.lock(namespace):
        r = writes.prior(db, idem)
        if r is not None:
            return writes.respond(response, {}, r)
        # Read under the lock: read outside it, a link() landing in between
        # was overwritten by the write-back below.
        meta = db.get_metadata(from_id)
        if meta is None:
            raise HTTPException(404, f"Record {from_id} not found")
        current = list(meta.edges)
        kept    = [e for e in current if e.target_id != to_id]
        removed = len(current) - len(kept)
        body = {"from_id": from_id, "to_id": to_id, "removed": removed}
        meta.edges = kept
        r = writes.apply(db, [Op("update", from_id, meta)] if removed else [], idem, body)
    return writes.respond(response, body, r)


@app.post("/v1/{namespace}/batch", tags=["records"], dependencies=[Depends(verify_api_key)])
@_write_route
def write_batch(namespace: str, req: BatchWriteRequest, response: Response,
                idem: Idem = Depends(writes.idempotency)):
    """Write several records atomically: every op is applied, or none.

    For an extracted fact, its entity links and its provenance — a crash, a
    failed check or a concurrent reader never sees half of them. Ops are
    `put` (vector + metadata, as POST /vectors), `update` (metadata, as PUT
    /records: edges are kept), `link` (both ends must exist once the ops
    before it are applied) and `forget`. Each takes `expected_version` for
    compare-and-set (0 = must not exist yet); every check runs before
    anything is written, against the state before the batch, and a conflict
    is a 409 naming the record. Send `Idempotency-Key` to make a retry safe.
    """
    if not writes.HAS_BATCH:
        raise HTTPException(501, "atomic batches need feather-db >= 0.22 on the server")
    db = manager.get(namespace)
    with manager.lock(namespace):
        r = writes.prior(db, idem)
        if r is None:
            ops = []
            for i, o in enumerate(req.ops):
                if o.metadata is not None:
                    meta = _meta_from_model(o.metadata, namespace)
                elif o.op == "put" and o.id is not None:
                    meta = _kept_metadata(db, o.id, namespace)   # the vector only
                else:
                    meta = Metadata()
                    meta.namespace_id = namespace
                ref = (o.key_namespace, o.key) if o.key is not None else None
                if o.op not in ("put", "upsert") and ref is None and o.id is None:
                    raise HTTPException(400, f"ops[{i}]: give id or key")
                vec = np.asarray(o.vector, dtype=np.float32) if o.vector else None
                if o.op == "put":
                    if vec is None or o.id is None:
                        raise HTTPException(400, f"ops[{i}]: put needs id and vector")
                    ops.append(Op("put", o.id, meta, vec, o.modality, expected=o.expected_version))
                elif o.op == "upsert":
                    if not meta.key:
                        raise HTTPException(400, f"ops[{i}]: upsert needs metadata.key")
                    ops.append(Op("upsert", 0, meta, vec, o.modality, expected=o.expected_version))
                elif o.op == "update":
                    if o.metadata is None:
                        raise HTTPException(400, f"ops[{i}]: update needs metadata")
                    rid = o.id if ref is None else db.id_for(o.key, o.key_namespace)
                    if rid is not None:               # edges and key kept, as PUT /records
                        _keep_identity(meta, o.metadata, db.get_metadata(rid))
                    ops.append(Op("update", o.id or 0, meta, expected=o.expected_version, ref=ref))
                elif o.op == "link":
                    to_ref = (o.to_key_namespace, o.to_key) if o.to_key is not None else None
                    if o.to_id is None and to_ref is None:
                        raise HTTPException(400, f"ops[{i}]: link needs to_id or to_key")
                    ops.append(Op("link", o.id or 0, to_id=o.to_id or 0, rel_type=o.rel_type,
                                  weight=o.weight, expected=o.expected_version, ref=ref,
                                  to_ref=to_ref, require_target=o.require_target))
                else:
                    ops.append(Op("forget", o.id or 0, expected=o.expected_version, ref=ref))
            r = writes.apply(db, ops, idem, {})
    return writes.respond(response, {}, r, lambda r: {
        "results": [{"id": i, "version": v} for i, v in zip(r.ids, r.versions)]})


# ─────────────────────────────────────────────
# Engine parity — the rest of embedded Feather, over HTTP
# ─────────────────────────────────────────────
# Every public DB method has a route (or an explicit reason it has none):
# feather_db/remote.py's PARITY maps one to the other, and
# tests/test_parity.py fails when a method is added to the engine without
# one. The same contract suite runs against embedded and remote
# (tests/test_contracts.py), so the API cannot drift from the engine.

def _db_or_404(namespace: str):
    try:
        return manager.get(namespace, create=False)
    except KeyError:
        raise HTTPException(404, f"Namespace '{namespace}' not found")


@app.get("/v1/{namespace}/by_key", tags=["records"], dependencies=[Depends(verify_api_key)])
def get_by_key(namespace: str, key: str, key_namespace: str = ""):
    """The live record holding `key` in metadata namespace `key_namespace`."""
    db = _db_or_404(namespace)
    rid = db.id_for(key, key_namespace)
    meta = db.get_metadata(rid) if rid is not None else None
    if meta is None:
        raise HTTPException(404, f"no record has key '{key}' in '{key_namespace}'")
    body = _meta_to_model(meta)
    body = body.model_dump() if hasattr(body, "model_dump") else body.dict()
    return {**body, "id": rid, "metadata": body}


@app.post("/v1/{namespace}/by_keys", tags=["records"], dependencies=[Depends(verify_api_key)])
def ids_for_keys(namespace: str, req: ByKeysRequest):
    """Ids of the live records holding each (key_namespace, key) in `refs`
    (null where none): many keys in one request."""
    if len(req.refs) > 10_000:
        raise HTTPException(413, "at most 10,000 keys per request")
    db = _db_or_404(namespace)
    return {"ids": db.ids_for_many([(ns, k) for ns, k in req.refs])}


@app.post("/v1/{namespace}/heat_select", tags=["records"], dependencies=[Depends(verify_api_key)])
def heat_select(namespace: str, req: HeatSelectRequest):
    """An agent's working set (Pocket.hot()), chosen in the engine:
    [[id, depth, heat, tokens], ...] in rank order."""
    db = _db_or_404(namespace)
    picks = db.heat_select(**req.model_dump())
    return {"picks": [[str(i), d, h, t] for i, d, h, t in picks]}


@app.get("/v1/{namespace}/newest", tags=["records"], dependencies=[Depends(verify_api_key)])
def newest(namespace: str, metadata_namespace: str = "", limit: int = 10, prefix: bool = False,
           before_ts: Optional[int] = None, before_id: Optional[int] = None,
           by_valid: bool = False):
    """Ids of the `limit` newest live records, newest first by (timestamp, id),
    or with `by_valid` by (valid time, id). `before_ts` (+ `before_id`) pages
    from the last record of a previous page."""
    db = _db_or_404(namespace)
    before = None if before_ts is None else ((before_ts, before_id) if before_id is not None else before_ts)
    return {"ids": db.newest(metadata_namespace, max(0, min(limit, 10_000)), prefix=prefix,
                             before=before, by_valid=by_valid)}


@app.get("/v1/{namespace}/count_live", tags=["records"], dependencies=[Depends(verify_api_key)])
def count_live(namespace: str, metadata_namespace: str = "", prefix: bool = False,
               exclude_source: List[str] = Query(default=[])):
    """How many live, unexpired records `metadata_namespace` holds (with
    `prefix`, under it too), leaving out the sources named by
    `exclude_source` (repeatable). Only the count crosses the network."""
    db = _db_or_404(namespace)
    return {"count": db.count_live(metadata_namespace, prefix=prefix, exclude_sources=exclude_source)}


@app.get("/v1/{namespace}/ids", tags=["records"], dependencies=[Depends(verify_api_key)])
def list_ids(namespace: str, metadata_namespace: Optional[str] = None, entity_id: Optional[str] = None,
             attr_key: Optional[str] = None, attr_value: Optional[str] = None,
             modality: Optional[str] = None, prefix: bool = False):
    """Live record ids: in a metadata namespace (`prefix`: and every one
    under it), for an entity, with an attribute, or (only `modality`) with a
    vector there; none: every record."""
    db = _db_or_404(namespace)
    if metadata_namespace is not None:
        ids = db.ids_in_namespace(metadata_namespace, prefix=prefix)
    elif entity_id is not None:
        ids = db.ids_for_entity(entity_id)
    elif attr_key is not None:
        ids = db.ids_with_attribute(attr_key, attr_value or "")
    elif modality is not None:
        ids = db.get_all_ids(modality)
    else:
        ids = db.all_ids()
    return {"ids": list(ids)}


@app.get("/v1/{namespace}/metadata_namespaces", tags=["meta"], dependencies=[Depends(verify_api_key)])
def metadata_namespaces(namespace: str):
    """Every metadata namespace with live records, and how many."""
    db = _db_or_404(namespace)
    return {"namespaces": [{"id": n, "size": db.namespace_size(n)} for n in db.list_namespaces()]}


@app.post("/v1/{namespace}/records/{record_id}/touch", tags=["records"],
          dependencies=[Depends(verify_api_key)])
def touch_record(namespace: str, record_id: int):
    """Count a recall without a search (salience, adaptive decay)."""
    db = _db_or_404(namespace)
    db.touch(record_id)
    return {"id": record_id, "touched": True}


@app.post("/v1/{namespace}/normalize_vectors", tags=["admin"],
          dependencies=[Depends(verify_api_key)])
@_write_route
def normalize_vectors(namespace: str, modality: str = "text"):
    """Rescale the namespace's vectors to unit length, once, and save: a
    Matryoshka-cut vector (Gemini at 768-d) is ~0.59 long, and search ranks
    by L2 distance."""
    db = _db_or_404(namespace)
    try:
        n = db.normalize_vectors(modality)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if n:
        manager.save(namespace)
    return {"normalized": n}


@app.post("/v1/{namespace}/records/touch_many", tags=["records"],
          dependencies=[Depends(verify_api_key)])
def touch_many_records(namespace: str, req: TouchManyRequest):
    """touch for many records in one request: Pocket.promote after a recall
    was one request per returned memory."""
    db = _db_or_404(namespace)
    db.touch_many(req.ids)
    return {"touched": len(req.ids)}


@app.post("/v1/{namespace}/forget_expired", tags=["records"], dependencies=[Depends(verify_api_key)])
@_write_route
def forget_expired(namespace: str):
    db = _db_or_404(namespace)
    with manager.lock(namespace):
        return {"forgotten": db.forget_expired()}


@app.post("/v1/{namespace}/auto_link", tags=["graph"], dependencies=[Depends(verify_api_key)])
@_write_route
def auto_link(namespace: str, req: AutoLinkRequest):
    db = _db_or_404(namespace)
    with manager.lock(namespace):
        n = db.auto_link(modality=req.modality, threshold=req.threshold,
                         rel_type=req.rel_type, candidates=req.candidates)
    return {"links_created": n}


@app.post("/v1/{namespace}/vacuum", tags=["admin"], dependencies=[Depends(verify_api_key)])
@_write_route
def vacuum(namespace: str):
    """Rewrite the file now, dropping superseded bytes."""
    db = _db_or_404(namespace)
    with manager.lock(namespace):
        db.vacuum()
    return {"vacuumed": True}


def _retention_json(seconds: float):
    return None if math.isinf(seconds) else seconds   # JSON has no infinity: null = keep everything


@app.get("/v1/{namespace}/history", tags=["history"], dependencies=[Depends(verify_api_key)])
def history(namespace: str):
    """Every commit X-Feather-As-Of can reach (oldest first), the tags, and the
    retention (`retention_s` null = everything is kept)."""
    db = _db_or_404(namespace)
    return {"commits": db.history(), "tags": db.tags(),
            "retention_s": _retention_json(db.history_retention())}


@app.post("/v1/{namespace}/tags", tags=["history"], dependencies=[Depends(verify_api_key)])
@_write_route
def tag_commit(namespace: str, req: TagRequest):
    """Commit now and name the commit (DB.tag)."""
    db = _db_or_404(namespace)
    with manager.lock(namespace):
        db.tag(req.name)
        return {"tag": req.name, "generation": db.tags()[req.name]}


@app.delete("/v1/{namespace}/tags/{name}", tags=["history"], dependencies=[Depends(verify_api_key)])
@_write_route
def untag_commit(namespace: str, name: str):
    """Drop a tag (DB.untag)."""
    db = _db_or_404(namespace)
    with manager.lock(namespace):
        db.untag(name)
    return {"untagged": name}


@app.get("/v1/{namespace}/as_of", tags=["history"], dependencies=[Depends(verify_api_key)])
def as_of_state(namespace: str):
    """The commit this request reads (DB.as_of): null without X-Feather-As-Of."""
    db = _db_or_404(namespace)
    return {"as_of": db.as_of(), "now": db.now()}


@app.get("/v1/{namespace}/record_versions", tags=["history"], dependencies=[Depends(verify_api_key)])
def record_versions(namespace: str, namespace_prefix: str = ""):
    """[[id, version], ...] of the live records under a namespace prefix: two of
    these (now and X-Feather-As-Of) diff two states (feather_db.diff)."""
    db = _db_or_404(namespace)
    return {"versions": [[int(i), int(v)] for i, v in db.record_versions(namespace_prefix).items()]}


@app.get("/v1/{namespace}/admin/engine", tags=["admin"], dependencies=[Depends(verify_api_key)])
def engine_state(namespace: str):
    """Everything embedded Feather reports about itself, for this namespace."""
    db = _db_or_404(namespace)
    modalities = {}
    for name in db.modality_names():
        modalities[name] = {"dim": db.dim(name), "ef": db.get_ef(name),
                            "quantized": db.is_quantized(name), "int8_ram": db.is_int8_ram(name),
                            "int8": db.int8_info(name),
                            "background_cosine": db.background_cosine(name)}
    return {"size": db.size(), "dim": db.dim(), "modalities": modalities,
            "auto_compact": db.get_auto_compact(), "compacting": db.is_compacting(),
            "namespace_ann": db.namespace_ann_info(), "storage": db.storage_stats(),
            "wal_size": db.wal_size(), "wal_fsync_count": db.wal_fsync_count()}


@app.put("/v1/{namespace}/admin/settings", tags=["admin"], dependencies=[Depends(verify_api_key)])
@_write_route
def engine_settings(namespace: str, req: EngineSettings):
    """Set any engine knob. Only the fields given change."""
    db = _db_or_404(namespace)
    with manager.lock(namespace):
        if req.ef is not None:
            db.set_ef(req.ef, req.ef_modality)
        if req.auto_compact is not None:
            db.set_auto_compact(req.auto_compact)
        if req.namespace_ann_min is not None:
            db.set_namespace_ann_min(req.namespace_ann_min)
        for modality, on in (req.quantized or {}).items():
            db.set_quantized(modality, on)
        for modality, cfg in (req.int8_ram or {}).items():
            refine = cfg.get("refine")
            db.set_int8_ram(modality, cfg.get("max_abs"), refine=2 if refine is None else int(refine))
        if req.history_retention_s is not None:
            r = req.history_retention_s
            db.set_history_retention(math.inf if r == "inf" else float(r))
    return engine_state(namespace)


@app.post("/v1/{namespace}/purge", tags=["records"],
          dependencies=[Depends(verify_api_key)])
@_write_route
def purge_namespace(namespace: str, req: PurgeRequest):
    """Hard-delete all records whose metadata.namespace_id matches req.namespace_id.
    Removes from HNSW indices, metadata store, and reverse edge index. Returns count removed.
    """
    try:
        db = manager.get(namespace, create=False)
    except KeyError:
        raise HTTPException(404, f"Namespace '{namespace}' not found")

    with manager.lock(namespace):
        removed = db.purge(req.namespace_id)   # WAL-logged since 0.19
    return {"namespace": namespace, "namespace_id": req.namespace_id, "removed": removed}


@app.post("/v1/{namespace}/erase", tags=["records"],
          dependencies=[Depends(verify_api_key)])
@_write_route
def erase_records(namespace: str, req: EraseRequest):
    """Erase records so that nothing of them remains: those named, and every
    record derived from or citing them. Hard-deletes, cuts their graph nodes
    and vectors out, rewrites the file and rotates the WAL away; returns the
    receipt. Unlike DELETE (a
    forget), nothing is left for a vacuum. `dry_run` only plans."""
    if not (req.ids or req.namespace_id or req.entity_id):
        raise HTTPException(422, "erase needs ids, a namespace_id or an entity_id")
    try:
        db = manager.get(namespace, create=False)
    except KeyError:
        raise HTTPException(404, f"Namespace '{namespace}' not found")
    with manager.lock(namespace):
        receipt = db.erase(ids=req.ids, namespace=req.namespace_id, entity=req.entity_id,
                           prefix=req.prefix, cites=req.cites, feeds=req.feeds,
                           dry_run=req.dry_run)
    if not req.dry_run:
        manager.drop_as_of(namespace)   # an erased record must not be served from the past
        EMBEDDING.clear_cache()         # nor from the server's embeddings of its text
    return receipt


@app.post("/v1/{namespace}/compact", tags=["records"],
          dependencies=[Depends(verify_api_key)])
@_write_route
def compact_namespace(namespace: str, prune_dead_edges: bool = True):
    """Rebuild HNSW indices, physically dropping any soft-deleted records.
    By default also sweeps every record's outgoing edges and drops those that
    point at a deleted / forgotten / missing record (set `?prune_dead_edges=false`
    to skip). Returns counts for both reclamations.
    """
    try:
        db = manager.get(namespace, create=False)
    except KeyError:
        raise HTTPException(404, f"Namespace '{namespace}' not found")

    edges_pruned = 0
    with manager.lock(namespace):
        reclaimed = db.compact()
        if prune_dead_edges:
            edges_pruned = _prune_dead_edges(db)
        db.save()
    return {"namespace": namespace, "reclaimed": reclaimed, "edges_pruned": edges_pruned}


# ── Index maintenance / stats (Phase 7–8 capabilities) ──────────────
@app.get("/v1/{namespace}/admin/index_stats", response_model=IndexStatsResponse,
         tags=["admin"], dependencies=[Depends(verify_api_key)])
def index_stats(namespace: str):
    """Operational index health: record count, dim, on-disk quantization state,
    auto-compaction threshold, and the per-namespace secondary-index sizes."""
    try:
        db = manager.get(namespace, create=False)
    except KeyError:
        raise HTTPException(404, f"Namespace '{namespace}' not found")
    mns = [{"id": n, "size": db.namespace_size(n)} for n in db.list_namespaces()]
    mns.sort(key=lambda x: -x["size"])
    pm = _primary_modality(db)
    try:
        pquant = db.is_quantized(pm)
    except Exception:
        pquant = False
    return IndexStatsResponse(
        namespace=namespace,
        record_count=db.size(),
        dim=_primary_dim(db),
        text_quantized=pquant,
        auto_compact_ratio=db.get_auto_compact(),
        metadata_namespaces=mns[:50],
    )


@app.put("/v1/{namespace}/admin/auto_compact", tags=["admin"],
         dependencies=[Depends(verify_api_key)])
def set_auto_compact(namespace: str, req: AutoCompactRequest):
    """Enable/adjust incremental auto-compaction (rebuild a modality once its
    deleted/total ratio crosses `ratio`). 0 disables."""
    try:
        db = manager.get(namespace, create=False)
    except KeyError:
        raise HTTPException(404, f"Namespace '{namespace}' not found")
    with manager.lock(namespace):
        db.set_auto_compact(req.ratio)
    return {"namespace": namespace, "auto_compact_ratio": db.get_auto_compact()}


@app.put("/v1/{namespace}/admin/quantize", tags=["admin"],
         dependencies=[Depends(verify_api_key)])
def set_quantize(namespace: str, req: QuantizeRequest):
    """Toggle on-disk int8 quantization for a modality (~3x smaller .feather).
    Takes effect on save, which we do immediately so it's persisted now."""
    try:
        db = manager.get(namespace, create=False)
    except KeyError:
        raise HTTPException(404, f"Namespace '{namespace}' not found")
    with manager.lock(namespace):
        db.set_quantized(req.modality, req.on)
        db.save()
    return {"namespace": namespace, "modality": req.modality,
            "quantized": db.is_quantized(req.modality)}


@app.get("/v1/{namespace}/records", tags=["records"],
         dependencies=[Depends(verify_api_key)])
def list_records(namespace: str, limit: int = 50, after: int = -1,
                 modality: str = "text", include_deleted: bool = False):
    """Cursor-based record listing. Returns up to `limit` LIVE records with
    id > `after`. Default after=-1 so a record with id 0 appears on the first page.

    Pass include_deleted=true to see tombstones as well; they carry
    `"deleted": true` in the response so callers never have to recognise the
    internal sentinel.
    """
    try:
        db = manager.get(namespace, create=False)
    except KeyError:
        raise HTTPException(404, f"Namespace '{namespace}' not found")

    # List by metadata id (not a single modality index) so records whose
    # vectors live under a non-"text" modality still show up.
    all_ids = sorted(_all_record_ids(db))

    # Filter BEFORE truncating, never after. Slicing to `limit` first and then
    # dropping the dead rows means a page that happens to be all tombstones
    # comes back EMPTY — the caller reads zero rows and concludes the namespace
    # is empty. Measured on 47 live records behind 127 tombstones: limit=10, 50
    # and 100 each returned 0 rows, and only limit=174 (a full over-fetch)
    # returned all 47. Tombstones must cost the caller neither page slots nor
    # whole pages, so the scan walks past them and keeps going until it has
    # `limit` live records or runs out of ids.
    results = []
    last_seen = after
    for record_id in all_ids:
        if record_id <= after:
            continue
        last_seen = record_id
        meta = _get_meta(db, record_id, include_deleted)
        if meta is None:
            continue
        # Must match _is_dead_record() exactly. DELETE /records/{id} calls
        # db.forget(), which marks a record by setting source="_forgotten";
        # a listing that checked only the "_deleted" attribute kept showing
        # tombstones forever while every other endpoint 404'd them.
        dead = _is_dead_meta(meta)
        if dead and not include_deleted:
            continue
        # Metadata.to_dict() is the SearchResultItem row, built in C++ in one
        # call: a pydantic model per record read ~17 bound properties each and
        # cost most of a page.
        row = {"id": record_id, "score": float(meta.importance), "cosine": None,
               "metadata": meta.to_dict()}
        results.append((row, dead))
        if len(results) >= limit:
            break

    has_more = bool(all_ids) and all_ids[-1] > last_seen
    payload = []
    for row, dead in results:
        # An explicit boolean, so no client has to know the "_forgotten" string.
        if include_deleted:
            row["deleted"] = dead
        payload.append(row)

    return {
        "results": payload,
        "count": len(payload),
        "next_cursor": last_seen,
        "has_more": has_more,
    }


@app.post("/v1/{namespace}/keyword_search", response_model=SearchResponse, tags=["search"],
          dependencies=[Depends(verify_api_key)], openapi_extra=_body_doc(KeywordSearchRequest))
async def keyword_search(namespace: str, request: Request):
    req = await parse_body(request, KeywordBody)
    return await run_in_threadpool(_retry_closed, _keyword_search_impl, namespace, req)


def _keyword_search_impl(namespace: str, req):
    try:
        db = manager.get(namespace, create=False)
    except KeyError:
        raise HTTPException(404, f"Namespace '{namespace}' not found")

    sf = _build_filter(req)
    raw = db.keyword_search(req.query, k=req.k, filter=sf, record_salience=req.track)
    return _results_response(raw, req.include_metadata)


@app.post("/v1/{namespace}/hybrid_search", response_model=SearchResponse, tags=["search"],
          dependencies=[Depends(verify_api_key)], openapi_extra=_body_doc(HybridSearchRequest))
async def hybrid_search(namespace: str, request: Request):
    """With no `vector`, the server embeds `query` with the configured
    provider: the same model that embedded /ingest_text and /ingest_file
    records, so a client needs no embedding model of its own to search them."""
    req = await parse_body(request, HybridBody)
    q = None
    if not req.has_vector():
        if not req.query.strip():
            raise HTTPException(422, "give `vector`, or a non-empty `query` to embed")
        q = await _embed_or_raise(req.query)
    return await run_in_threadpool(_retry_closed, _hybrid_search_impl, namespace, req, q)


def _hybrid_search_impl(namespace: str, req, q=None):
    try:
        db = manager.get(namespace, create=False)
    except KeyError:
        raise HTTPException(404, f"Namespace '{namespace}' not found")

    sf = _build_filter(req)
    sc = _build_scoring(req)
    q = req.vector_array() if q is None else np.asarray(q, dtype=np.float32)
    _check_query_dim(db, q, req.modality)
    raw = db.hybrid_search(q, req.query, k=req.k,
                            rrf_k=req.rrf_k, filter=sf, scoring=sc,
                            modality=req.modality, fusion=req.fusion)
    return _results_response(raw, req.include_metadata)


@app.post("/v1/{namespace}/save", tags=["admin"], dependencies=[Depends(verify_api_key)])
def save_namespace(namespace: str):
    try:
        manager.save(namespace)
    except Exception as e:
        raise HTTPException(500, str(e))
    return {"namespace": namespace, "saved": True}


# ─────────────────────────────────────────────
# Bulk seeder — generates N records with random vectors
# ─────────────────────────────────────────────
@app.post("/v1/{namespace}/seed", tags=["admin"], dependencies=[Depends(verify_api_key)])
def seed_namespace(namespace: str, req: SeedRequest):
    db = manager.get(namespace)
    rng = np.random.default_rng(req.seed)
    dim = db.dim()
    ns_tag = req.namespace_id or namespace

    inserted = []
    with manager.lock(namespace):
        for i in range(req.count):
            # Cap random IDs at 2^53 - 1 so the dashboard (JavaScript) can address
            # them precisely. Larger IDs lose precision on round-trip and can't be
            # individually viewed/deleted.
            rec_id = (req.base_id + i + 1) if req.base_id else int(rng.integers(1, 2**53))
            meta = Metadata()
            meta.timestamp    = int(time.time())
            meta.importance   = 1.0
            meta.type         = ContextType.FACT
            meta.namespace_id = ns_tag
            meta.entity_id    = f"seed_{rec_id}"
            meta.content      = req.content_template.replace("{i}", str(i + 1))
            vec = rng.random(dim).astype(np.float32)
            db.add(id=rec_id, vec=vec, meta=meta, modality="text")
            inserted.append(rec_id)
        db.save()
    return {"namespace": namespace, "inserted": len(inserted),
            "first_id": inserted[0] if inserted else None,
            "last_id":  inserted[-1] if inserted else None}


# ─────────────────────────────────────────────
# Edges — read outgoing + incoming for a record
# ─────────────────────────────────────────────
@app.get("/v1/{namespace}/records/{record_id}/edges",
         response_model=EdgesResponse, tags=["graph"],
         dependencies=[Depends(verify_api_key)])
def get_record_edges(namespace: str, record_id: int):
    try:
        db = manager.get(namespace, create=False)
    except KeyError:
        raise HTTPException(404, f"Namespace '{namespace}' not found")
    out = [EdgeOut(target_id=e.target_id, rel_type=e.rel_type, weight=e.weight)
           for e in db.get_edges(record_id)]
    inc = [IncomingEdgeOut(source_id=e.source_id, rel_type=e.rel_type, weight=e.weight)
           for e in db.get_incoming(record_id)]
    return EdgesResponse(id=record_id, outgoing=out, incoming=inc)


# ─────────────────────────────────────────────
# Context chain — vector search + BFS expansion
# ─────────────────────────────────────────────
@app.post("/v1/{namespace}/context_chain", response_model=ContextChainResponse,
          tags=["graph"], dependencies=[Depends(verify_api_key)],
          openapi_extra=_body_doc(ContextChainRequest))
async def context_chain(namespace: str, request: Request):
    req = await parse_body(request, ContextChainBody)
    return await run_in_threadpool(_retry_closed, _context_chain_impl, namespace, req)


def _context_chain_impl(namespace: str, req):
    try:
        db = manager.get(namespace, create=False)
    except KeyError:
        raise HTTPException(404, f"Namespace '{namespace}' not found")

    if req.has_vector():
        vec = req.vector_array()
        _check_query_dim(db, vec, req.modality)
    else:
        rng = np.random.default_rng(req.seed)
        vec = rng.random(db.dim()).astype(np.float32)

    result = db.context_chain(q=vec, k=req.k, hops=req.hops, modality=req.modality)
    nodes = [ContextChainNode(
                id=n.id, score=float(n.score), similarity=float(n.similarity),
                hop_distance=int(n.hop),
                metadata=_meta_to_model(n.metadata) if n.metadata else None)
             for n in result.nodes]
    edges = [ContextChainEdge(
                source_id=e.source, target_id=e.target,
                rel_type=e.rel_type, weight=float(e.weight))
             for e in result.edges]
    return ContextChainResponse(nodes=nodes, edges=edges)


# ─────────────────────────────────────────────
# Graph export — D3-friendly nodes + links JSON
# ─────────────────────────────────────────────
GRAPH_NODE_LIMIT = int(os.getenv("FEATHER_GRAPH_NODE_LIMIT", "4000"))


@app.get("/v1/{namespace}/graph", tags=["graph"],
         dependencies=[Depends(verify_api_key)])
def export_graph(namespace: str, ns_filter: str = "", entity_filter: str = "", full: bool = False):
    try:
        db = manager.get(namespace, create=False)
    except KeyError:
        raise HTTPException(404, f"Namespace '{namespace}' not found")

    # A browser force-graph can't render hundreds of thousands of nodes, and
    # serializing them all is pointless. If the namespace is large and the
    # caller didn't narrow it down, return a friendly guard instead of trying
    # (and either freezing the tab or crashing on dirty bytes — see below).
    if not ns_filter and not entity_filter and not full:
        try:
            total = db.size()
        except Exception:
            total = 0
        if total > GRAPH_NODE_LIMIT:
            return {
                "nodes": [], "links": [], "truncated": True, "total": total,
                "note": (f"{total:,} records — too large to render as a graph. "
                         f"Filter by namespace_id or entity to view a subgraph "
                         f"(limit {GRAPH_NODE_LIMIT:,})."),
            }

    # export_graph_json builds one big JSON string in C++; pybind11 decodes it
    # as strict UTF-8. A single record with non-UTF-8 bytes (latin-1, truncated
    # multibyte) anywhere in the namespace makes that decode throw. Never let
    # that 500 the endpoint — degrade to an empty graph with a clear note.
    try:
        raw = db.export_graph_json(ns_filter, entity_filter)
    except (UnicodeDecodeError, ValueError) as e:
        return {
            "nodes": [], "links": [], "dirty": True,
            "note": ("graph contains non-UTF-8 text in at least one record and "
                     "can't be rendered; filter to a clean subset. "
                     f"({type(e).__name__})"),
        }
    try:
        return json.loads(raw)
    except Exception:
        raise HTTPException(500, "graph export returned invalid JSON")


# ─────────────────────────────────────────────
# Admin metrics + activity feed
# ─────────────────────────────────────────────
# ─────────────────────────────────────────────
# Schema discovery — distinct attribute keys + value frequencies
# ─────────────────────────────────────────────
@app.get("/v1/{namespace}/schema", response_model=NamespaceSchema, tags=["meta"],
         dependencies=[Depends(verify_api_key)])
def namespace_schema(namespace: str, sample_limit: int = 8):
    """Walk live records, tally attributes + value samples + type inference."""
    try:
        db = manager.get(namespace, create=False)
    except KeyError:
        raise HTTPException(404, f"Namespace '{namespace}' not found")

    from collections import Counter, defaultdict
    attr_count: Counter = Counter()
    attr_values: dict = defaultdict(set)
    namespace_ids: Counter = Counter()
    entity_ids: list = []
    sources: Counter = Counter()
    n = 0
    for record_id in db.get_all_ids(modality="text"):
        meta = db.get_metadata(record_id)
        if _is_dead_meta(meta):
            continue
        n += 1
        if meta.namespace_id:
            namespace_ids[meta.namespace_id] += 1
        if meta.entity_id and len(entity_ids) < 20:
            entity_ids.append(meta.entity_id)
        if meta.source:
            sources[meta.source] += 1
        for k, v in dict(meta.attributes).items():
            if k.startswith("_"):
                continue
            attr_count[k] += 1
            if len(attr_values[k]) < 64:
                attr_values[k].add(v)

    def infer(values: set) -> str:
        types = set()
        for v in list(values)[:32]:
            if isinstance(v, bool): types.add("bool"); continue
            try: int(v); types.add("int"); continue
            except (TypeError, ValueError): pass
            try: float(v); types.add("float"); continue
            except (TypeError, ValueError): pass
            if v in ("true", "false", "True", "False"):
                types.add("bool"); continue
            types.add("str")
        if len(types) == 1:
            return next(iter(types))
        return "mixed" if types else "str"

    attrs = []
    for k, c in attr_count.most_common():
        vals = list(attr_values[k])
        attrs.append(SchemaAttribute(
            key=k, count=c, distinct=len(vals),
            sample_values=sorted(map(str, vals))[:sample_limit],
            type=infer(vals),
        ))

    return NamespaceSchema(
        namespace=namespace,
        record_count=n,
        attributes=attrs,
        namespace_ids=[k for k, _ in namespace_ids.most_common(20)],
        entity_ids_sample=entity_ids,
        sources=[k for k, _ in sources.most_common(10)],
    )


@app.get("/v1/admin/metrics", tags=["meta"], dependencies=[Depends(verify_api_key)])
def admin_metrics(window: int = 3600):
    return METRICS.snapshot(since_seconds=float(window))


@app.get("/v1/admin/activity", tags=["meta"], dependencies=[Depends(verify_api_key)])
def admin_activity(limit: int = 50):
    return {"events": METRICS.activity(limit=limit)}


# ─────────────────────────────────────────────
# v0.10.0 — Hawky edition: monitoring, connection info, hierarchy, embedding, import
# ─────────────────────────────────────────────
@app.get("/v1/admin/ops_timeseries", response_model=OpsTimeseriesResponse,
         tags=["meta"], dependencies=[Depends(verify_api_key)])
def ops_timeseries(window: int = 3600, bucket_seconds: int = 60):
    pts = METRICS.bucketed(bucket_seconds=bucket_seconds, since_seconds=float(window))
    return OpsTimeseriesResponse(
        bucketSeconds=bucket_seconds,
        points=[OpsTimeseriesPoint(**p) for p in pts],
    )


@app.get("/v1/{namespace}/top_recalled", response_model=List[TopRecalledItem],
         tags=["meta"], dependencies=[Depends(verify_api_key)])
def top_recalled(namespace: str, limit: int = 10):
    """Records sorted by recall_count desc — what's actually being used."""
    try:
        db = manager.get(namespace, create=False)
    except KeyError:
        raise HTTPException(404, f"Namespace '{namespace}' not found")
    rows = []
    for record_id in db.get_all_ids(modality="text"):
        meta = db.get_metadata(record_id)
        if _is_dead_meta(meta):
            continue
        rows.append(TopRecalledItem(
            id=record_id,
            recall_count=int(meta.recall_count),
            last_recalled_at=int(meta.last_recalled_at),
            importance=float(meta.importance),
            content=(meta.content or "")[:200],
            namespace_id=meta.namespace_id or "",
        ))
    rows.sort(key=lambda r: (-r.recall_count, -r.last_recalled_at))
    return rows[:limit]


@app.get("/v1/admin/connection_info", response_model=ConnectionInfo,
         tags=["meta"], dependencies=[Depends(verify_api_key)])
def connection_info(request: Request):
    """Returns the canonical API base URL + ready-to-paste code samples."""
    base = str(request.base_url).rstrip("/")
    key_placeholder = "<YOUR_API_KEY>"
    sample_curl = (
        f'curl -X POST "{base}/v1/my_brand/search" \\\n'
        f'  -H "X-API-Key: {key_placeholder}" -H "Content-Type: application/json" \\\n'
        f'  -d \'{{"vector":[/* {EMBEDDING.snapshot()["dim"]} floats */],"k":10}}\''
    )
    sample_python = (
        "import requests\n"
        f'r = requests.post("{base}/v1/my_brand/search",\n'
        f'                  headers={{"X-API-Key": "{key_placeholder}"}},\n'
        '                  json={"vector": [...], "k": 10})\n'
        "print(r.json())"
    )
    sample_js = (
        f"await fetch('{base}/v1/my_brand/search', {{\n"
        "  method: 'POST',\n"
        f"  headers: {{ 'X-API-Key': '{key_placeholder}', 'Content-Type': 'application/json' }},\n"
        "  body: JSON.stringify({ vector: [/* floats */], k: 10 }),\n"
        "}}).then(r => r.json())"
    )
    return ConnectionInfo(
        base_url=base,
        api_key_header="X-API-Key",
        sample_curl=sample_curl,
        sample_python=sample_python,
        sample_javascript=sample_js,
        docs_url=f"{base}/docs",
    )


@app.get("/v1/admin/embedding_config", response_model=EmbeddingConfig,
         tags=["meta"], dependencies=[Depends(verify_api_key)])
def embedding_config_get():
    return EmbeddingConfig(**EMBEDDING.snapshot())


@app.put("/v1/admin/embedding_config", response_model=EmbeddingConfig,
         tags=["meta"], dependencies=[Depends(verify_api_key)])
def embedding_config_put(req: EmbeddingConfigUpdate):
    snap = EMBEDDING.update(
        provider=req.provider, model=req.model, base_url=req.base_url,
        deployment=req.deployment, api_version=req.api_version,
        api_key=req.api_key, dim=req.dim,
    )
    return EmbeddingConfig(**snap)


@app.get("/v1/admin/embedding_models", tags=["meta"],
         dependencies=[Depends(verify_api_key)])
def embedding_models():
    """Per-provider curated model lists for the dashboard dropdown."""
    return SUPPORTED_MODELS


@app.post("/v1/{namespace}/ingest_text", tags=["records"],
          dependencies=[Depends(verify_api_key)])
async def ingest_text(namespace: str, req: IngestTextRequest, response: Response,
                      idem: Idem = Depends(writes.idempotency)):
    """Embed `text` via the configured provider, then ingest as a new record.

    The embedding call is awaited (no thread is held while the provider
    responds) and coalesced with concurrent ingests into one provider request
    by the micro-batcher; only the engine write runs on the write pool."""
    vec = await _embed_or_raise(req.text)
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_WRITE_POOL, _store_ingested, namespace, req, vec, idem, response)


async def _embed_or_raise(text: str):
    try:
        return await EMBED_BATCHER.embed(text)
    except UpstreamError as e:
        raise _upstream_error(e)
    except RuntimeError as e:
        raise HTTPException(400, str(e))


def _upstream_error(e: UpstreamError) -> HTTPException:
    # The provider failed, not the request. Rate-limited or down is worth
    # a retry (503); refused (bad key or model) is our misconfiguration
    # (502), and retrying it only adds load.
    if e.transient:
        return errors.APIError(503, str(e), "upstream_unavailable", headers={"Retry-After": "1"})
    return errors.APIError(502, str(e), "upstream_error")


def _store_ingested(namespace: str, req: IngestTextRequest, vec, idem: Idem = Idem(),
                    response: Optional[Response] = None):
    db = manager.get(namespace)
    # The embedding model's output dim is fixed. If this namespace already has an
    # established dim and the model doesn't match it, reject honestly rather than
    # padding/truncating (which silently corrupts the vector). On an empty
    # namespace the embedding defines the dim.
    ns_dim = _established_dim(db, req.modality)
    if ns_dim and len(vec) != ns_dim:
        raise HTTPException(
            400,
            f"embedding dim {len(vec)} != namespace dim {ns_dim} for modality "
            f"'{req.modality}'; the configured model doesn't match this namespace",
        )
    rec_id = int(np.random.default_rng().integers(1, 2**53))   # JS-safe id
    if req.metadata:
        meta = _meta_from_model(req.metadata, namespace)
    else:
        meta = Metadata()
        meta.namespace_id = namespace
    meta.content = meta.content or req.text
    if not meta.timestamp:
        meta.timestamp = int(time.time())

    # The id is random: a retry without a key would create a second record.
    # With one, the retry gets the first record's id back.
    body = {"id": rec_id, "namespace": namespace, "embedded": True, "dim": len(vec)}
    with manager.lock(namespace):
        r = writes.prior(db, idem) or writes.apply(
            db, [Op("put", rec_id, meta, np.asarray(vec, dtype=np.float32), req.modality)], idem, body)
    return _with_version(response, body, r)


MAX_INGEST_FILE_BYTES = int(os.getenv("FEATHER_MAX_INGEST_FILE_MB", "512")) * 1024 * 1024
# What a file's record keeps as content (BM25 reads all of it) and how much of
# that is embedded (embedding models read ~2k tokens; the most descriptive
# fields come first, see describe.compose).
INGEST_MAX_CHARS = int(os.getenv("FEATHER_INGEST_MAX_CHARS", "40000"))
INGEST_EMBED_CHARS = int(os.getenv("FEATHER_INGEST_EMBED_CHARS", "8000"))


@app.post("/v1/{namespace}/ingest_file", tags=["records"],
          dependencies=[Depends(verify_api_key)])
async def ingest_file(
    namespace: str,
    request: Request,
    response: Response,
    file: UploadFile = File(..., description="Image, video, audio, PDF or text file."),
    metadata: Optional[str] = Form(
        None, description="JSON object, as `metadata` on /ingest_text. Its `content`, if any, "
                          "is kept ahead of the description; its `tags_json` is merged."),
    modality: str = Form("text"),
    refresh: bool = Form(False, description="Describe the file again even if this record "
                                            "already holds a description of the same bytes."),
):
    """Store a file by what is IN it, not by its name.

    The file is read: text as is; images, video, audio and PDFs by a
    multimodal model (describe.py), which writes down what it shows and says,
    including every word of visible text and speech. That description is the
    record's content (so /keyword_search finds exact words) and is embedded
    (so /hybrid_search with just `query` finds it by meaning). The file name
    is kept as the `file_name` attribute and is never searched.

    The record is keyed `file:<sha256>` in its namespace unless `metadata.key`
    says otherwise, so uploading the same file again updates it instead of
    adding a duplicate, and reuses the stored description unless `refresh`.
    The file itself is not stored: keep it in your object store and put its
    URL in `metadata.attributes`."""
    m_in = None
    if metadata and metadata.strip():
        try:
            m_in = _metadata_in(json.loads(metadata))
        except ValueError:
            raise HTTPException(422, "metadata is not valid JSON")
    filename = file.filename or ""
    mime = describe.resolve_mime(file.content_type, filename)
    kind = describe.kind_of(mime)
    if kind is None:
        raise errors.APIError(415, f"cannot read {mime} files: send an image, video, audio, "
                                   f"PDF or text file", "unsupported_media_type")
    sha, size = await run_in_threadpool(_hash_upload, file.file)
    if size == 0:
        raise HTTPException(400, "the file is empty")

    fp = hashlib.sha256(
        f"ingest_file {namespace}\n{sha}\n{modality}\n{refresh}\n{metadata or ''}".encode()).hexdigest()
    idem = writes.idempotency_of(request, fp)
    prep = await run_in_threadpool(_retry_closed, _prepare_file_record,
                                   namespace, m_in, sha, idem, refresh, response)
    if isinstance(prep, dict):                       # an Idempotency-Key replay
        return prep
    meta, prior_desc, caller_content = prep

    described_by = ""
    if prior_desc is not None:
        desc_text = prior_desc
    else:
        desc_text, tags, colors, described_by = await _read_file(file.file, size, mime, kind, filename)
        meta.set_attribute("described_by", described_by)
        if colors:
            meta.set_attribute("colors", ", ".join(colors))
        meta.tags_json = _merge_tags(meta.tags_json, tags)
    desc_text = desc_text[:INGEST_MAX_CHARS]
    content = f"{caller_content}\n\n{desc_text}" if caller_content else desc_text
    meta.content = content
    meta.set_attribute("described_chars", str(len(desc_text)))
    meta.set_attribute("file_name", filename)
    meta.set_attribute("mime_type", mime)
    meta.set_attribute("media_kind", kind)
    meta.set_attribute("file_sha256", sha)
    meta.set_attribute("file_bytes", str(size))

    vec = await _embed_or_raise(content[:INGEST_EMBED_CHARS])
    body = {"namespace": namespace, "key": meta.key, "file_name": filename, "mime_type": mime,
            "kind": kind, "bytes": size, "described": prior_desc is None,
            "described_by": described_by or meta.get_attribute("described_by", ""),
            "content": content, "embedded": True, "dim": len(vec)}
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_WRITE_POOL, _store_file, namespace, meta, vec,
                                      modality, idem, response, body)


def _hash_upload(f) -> Tuple[str, int]:
    """sha256 and size of the received upload, enforcing the size cap. Runs on
    a worker thread (Starlette has already spooled a large upload to disk)."""
    h, size = hashlib.sha256(), 0
    f.seek(0)
    while True:
        chunk = f.read(1 << 20)
        if not chunk:
            break
        size += len(chunk)
        if size > MAX_INGEST_FILE_BYTES:
            raise HTTPException(413, f"file exceeds {MAX_INGEST_FILE_BYTES // (1024*1024)} MB limit")
        h.update(chunk)
    f.seek(0)
    return h.hexdigest(), size


def _prepare_file_record(namespace: str, m_in, sha: str, idem: Idem, refresh: bool,
                         response: Response):
    """The record to write, the description to reuse (None: describe the
    file), and the caller's own content. Or, for a replayed Idempotency-Key,
    the first attempt's response."""
    db = manager.get(namespace)
    r = writes.prior(db, idem)
    if r is not None:
        return writes.respond(response, {}, r, lambda r: {"id": r.ids[-1], "version": r.versions[-1]})
    meta = _meta_from_model(m_in, namespace) if m_in else Metadata()
    if not m_in:
        meta.namespace_id = namespace
        meta.timestamp = int(time.time())
    if not meta.key:
        meta.key = f"file:{sha}"
    if not meta.source:
        meta.source = "ingest_file"
    caller_content = (meta.content or "").strip()

    prior_desc = None
    old = db.get_by_key(meta.key, meta.namespace_id)
    if old is not None and not refresh and old.get_attribute("file_sha256", "") == sha:
        n = old.get_attribute("described_chars", "")
        if n.isdigit() and 0 < int(n) <= len(old.content):
            # Same bytes, already described: the description is the tail of
            # its content. Carry what came with it, and the caller's tags.
            prior_desc = old.content[len(old.content) - int(n):]
            for k in ("described_by", "colors"):
                if old.get_attribute(k, ""):
                    meta.set_attribute(k, old.get_attribute(k, ""))
            meta.tags_json = _merge_tags(meta.tags_json, _tags_of(old.tags_json))
    return meta, prior_desc, caller_content


async def _read_file(f, size: int, mime: str, kind: str, filename: str):
    """(description, tags, colors, described_by) for an upload."""
    if kind == "text":
        text = await run_in_threadpool(describe.decode_text, f, INGEST_MAX_CHARS)
        return text, [], [], "text"
    layer = ""
    if kind == "document":
        layer = await run_in_threadpool(describe.pdf_text, f, INGEST_MAX_CHARS)
        if layer and describe.DESCRIBER.provider == "none":
            return layer, [], [], "pdf-text"
    try:
        d = await describe.DESCRIBER.describe(f, size, mime, filename)
    except UpstreamError as e:
        raise _upstream_error(e)
    except RuntimeError as e:
        raise errors.APIError(400, str(e), "describe_not_configured")
    text = f"{d.text}\n\nDocument text:\n{layer}" if layer else d.text
    return text, d.tags, d.colors, d.model


def _tags_of(tags_json: str) -> List[str]:
    try:
        v = json.loads(tags_json) if tags_json else []
    except ValueError:
        return []
    return [str(t) for t in v] if isinstance(v, list) else []


def _merge_tags(tags_json: str, extra) -> str:
    out, seen = [], set()
    for t in _tags_of(tags_json) + [str(x).strip().lower() for x in extra]:
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return json.dumps(out[:50], ensure_ascii=False) if out else tags_json


def _store_file(namespace: str, meta, vec, modality: str, idem: Idem,
                response: Response, body: dict):
    db = manager.get(namespace)
    ns_dim = _established_dim(db, modality)
    if ns_dim and len(vec) != ns_dim:
        raise HTTPException(
            400,
            f"embedding dim {len(vec)} != namespace dim {ns_dim} for modality "
            f"'{modality}'; the configured model doesn't match this namespace",
        )
    with manager.lock(namespace):
        r = writes.prior(db, idem) or writes.apply(
            db, [Op("upsert", 0, meta, np.asarray(vec, dtype=np.float32), modality)], idem, body)
    out = writes.respond(response, body, r, lambda r: {"id": r.ids[-1], "version": r.versions[-1]})
    if r is not None:
        response.headers["ETag"] = writes.etag(r.versions[-1])
    return out


@app.post("/v1/{namespace}/import", response_model=ImportResponse, tags=["records"],
          dependencies=[Depends(verify_api_key)], openapi_extra=_body_doc(ImportRequest))
async def bulk_import(namespace: str, request: Request):
    req = await parse_body(request, ImportBody)
    # Items without a vector are embedded inside the call, at provider latency.
    # On the 8-thread write pool a few of those imports held every write slot
    # and stalled all writes server-wide (measured 2.7 s for an unrelated add);
    # they run on the shared pool, as before the write pool existed.
    if any(not isinstance(it, dict) or not it.get("vector") for it in req.items):
        return await run_in_threadpool(_bulk_import_impl, namespace, req)
    return await _in_write_pool(_bulk_import_impl, namespace, req)


def _bulk_import_impl(namespace: str, req):
    """Bulk insert N records. Each item has an id and EITHER a precomputed
    `vector` (must match the namespace dim) OR `metadata.content`, which is
    embedded server-side via the configured provider. Without this, records
    pasted as plain text (no vector) were silently skipped and the namespace
    stayed empty."""
    db = manager.get(namespace)
    # No padding: an established dim is authoritative; otherwise the first
    # supplied (or embedded) vector defines it — any dimension is allowed.
    locked_dim = _established_dim(db, req.modality)
    skipped = 0
    embedded = 0
    errors: List[str] = []

    def _err(i, msg):
        nonlocal skipped
        skipped += 1
        if len(errors) < 20:
            errors.append(f"item {i}: {msg}")

    # ── Pass 1: parse every item; collect the ones that need server-side
    # embedding so we can embed them all concurrently (not one HTTP call at a
    # time, which timed out / crawled on large text imports).
    parsed: List[dict] = []          # validated entries, in order
    embed_texts: List[str] = []      # texts to embed
    embed_back: List[int] = []       # embed_texts[k] → parsed index
    for i, item in enumerate(req.items):
        try:
            rec_id = int(item["id"])
            meta_data = item.get("metadata") or {}
            # Reject unknown metadata keys instead of dropping them. Import takes
            # raw dicts rather than MetadataIn, so nothing validated them: keys
            # like creative_hash / creative_url were accepted, reported inserted,
            # and were simply absent on read back. One integration only found out
            # after building a UI on top and seeing every media URL come back
            # empty. Custom fields belong in `attributes`, which does persist.
            unknown = set(meta_data) - _METADATA_KEYS
            if unknown:
                raise ValueError(
                    "unknown metadata key(s): " + ", ".join(sorted(unknown)) +
                    " — top-level metadata is a fixed schema; put custom fields "
                    "inside 'attributes' (they are stored as strings)"
                )
            content = str(meta_data.get("content", ""))
            vec = item.get("vector")
            entry = {"i": i, "id": rec_id, "md": meta_data, "content": content,
                     "vec": None, "auto": False}
            if vec is None or (isinstance(vec, (list, tuple)) and len(vec) == 0):
                if not content.strip():
                    raise ValueError("no 'vector' and no 'metadata.content' to embed")
                entry["auto"] = True
                embed_back.append(len(parsed))
                embed_texts.append(content)
            else:
                vlen = len(vec)
                if locked_dim is None:
                    locked_dim = vlen            # first vector defines the dim
                elif vlen != locked_dim:
                    raise ValueError(f"dim mismatch: got {vlen}, expected {locked_dim}")
                entry["vec"] = list(vec)
            parsed.append(entry)
        except Exception as e:
            _err(i, e)

    # ── Pass 2: embed the collected texts concurrently.
    for k, (vec, err) in enumerate(_embed_many(embed_texts)):
        entry = parsed[embed_back[k]]
        if err is not None:
            entry["error"] = (f"no 'vector' supplied and auto-embed failed: {err} "
                              f"— configure an embedding provider in Settings, or include vectors")
            continue
        vlen = len(vec)
        if locked_dim is None:
            locked_dim = vlen                # all-text import: model defines dim
        if vlen != locked_dim:
            entry["error"] = (f"auto-embedded dim {vlen} != namespace dim {locked_dim}; "
                              f"the configured model doesn't match this namespace")
        else:
            entry["vec"] = list(vec)         # no padding

    # ── Pass 3: assemble the batch.
    ids: List[int] = []
    vecs: List[np.ndarray] = []
    metas: List[Metadata] = []
    for entry in parsed:
        if entry.get("error"):
            _err(entry["i"], entry["error"])
            continue
        if entry["vec"] is None:
            continue
        md = entry["md"]
        meta = Metadata()
        # Omitted takes the default, given is stored as given (0 included) —
        # the same rule as every other write route.
        ts = md.get("timestamp")
        meta.timestamp    = int(ts) if ts is not None else int(time.time())
        meta.importance   = float(md.get("importance", 1.0))
        meta.type         = ContextType(int(md.get("type", 0)))
        meta.source       = str(md.get("source", ""))
        meta.content      = entry["content"]
        meta.tags_json    = str(md.get("tags_json", ""))
        ns_given = md.get("namespace_id")
        meta.namespace_id = str(ns_given) if ns_given is not None else namespace
        meta.entity_id    = str(md.get("entity_id", ""))
        meta.confidence   = float(md.get("confidence", 1.0))
        meta.ttl          = int(md.get("ttl", 0))
        meta.valid_at     = int(md.get("valid_at", 0) or 0)
        if md.get("key"):
            meta.key = str(md["key"])
        for k, v in (md.get("attributes") or {}).items():
            meta.set_attribute(str(k), str(v))
        ids.append(entry["id"])
        vecs.append(np.asarray(entry["vec"], dtype=np.float32))
        metas.append(meta)
        if entry["auto"]:
            embedded += 1

    with manager.lock(namespace):
        if ids:
            db.add_batch(ids, np.asarray(vecs, dtype=np.float32), metas, modality=req.modality)
        # No full file rewrite per batch: the WAL keeps the data durable and the
        # background checkpointer folds it in. flush=true forces a save now.
        _throttled_save(namespace, db, force=req.flush)
    # Collapse repeated identical errors. A misconfigured provider produced one
    # copy of the same message per item — a 1,000-item import returned 1,000
    # identical strings, burying anything item-specific.
    if errors:
        seen, deduped = {}, []
        for e in errors:
            key = e.split(":", 1)[-1].strip()
            if key in seen:
                seen[key] += 1
            else:
                seen[key] = 1
                deduped.append((key, e))
        errors = [e if seen[k] == 1 else f"{e}  (and {seen[k]-1} more items with the same error)"
                  for k, e in deduped]

    body = ImportResponse(namespace=namespace, inserted=len(ids), skipped=skipped,
                          embedded=embedded, errors=errors,
                          partial=bool(skipped))
    # The status code has to carry the outcome. A caller that checks the HTTP
    # status is doing the normal thing, and a flat 200 on a backfill that stored
    # nothing reads as success — one integration recorded a completed backfill
    # that wrote zero vectors. 400 when nothing landed, 207 when only some did.
    if req.items and not ids:
        raise HTTPException(
            400,
            {"message": f"import stored nothing: {skipped} of {len(req.items)} items were skipped",
             "namespace": namespace, "inserted": 0, "skipped": skipped, "errors": errors},
        )
    if skipped:
        return JSONResponse(status_code=207, content=body.model_dump())
    return body


@app.post("/v1/{namespace}/flush", tags=["records"],
          dependencies=[Depends(verify_api_key)])
@_write_route
def flush_namespace(namespace: str):
    """Force a full save of the namespace now. Call this once after a bulk-import
    session (which uses throttled saves) to guarantee the .feather is fully
    written. Data is durable via the WAL even without it, but this compacts the
    WAL into the file and persists the HNSW graph."""
    try:
        db = manager.get(namespace, create=False)
    except KeyError:
        raise HTTPException(404, f"Namespace '{namespace}' not found")
    with manager.lock(namespace):
        db.save()
        _last_save[namespace] = time.time()
    return {"namespace": namespace, "saved": True}


@app.get("/v1/{namespace}/hierarchy", response_model=HierarchyResponse,
         tags=["meta"], dependencies=[Depends(verify_api_key)])
def namespace_hierarchy(namespace: str):
    """Build a Brand → Channel → Campaign → AdSet → Ad → Creative tree
    from record metadata.attributes. Walks live records once, groups by levels.
    """
    try:
        db = manager.get(namespace, create=False)
    except KeyError:
        raise HTTPException(404, f"Namespace '{namespace}' not found")

    LEVELS = ["brand", "channel", "campaign", "adset", "ad", "creative"]
    counts: dict = {}    # tuple of values -> record_count
    for record_id in db.get_all_ids(modality="text"):
        meta = db.get_metadata(record_id)
        if _is_dead_meta(meta):
            continue
        path = []
        for lvl in LEVELS:
            v = meta.get_attribute(lvl, "")
            if not v:
                break
            path.append((lvl, v))
        if not path:
            # fallback to namespace_id as brand
            if meta.namespace_id:
                path = [("brand", meta.namespace_id)]
            else:
                continue
        for depth in range(1, len(path) + 1):
            key = tuple(path[:depth])
            counts[key] = counts.get(key, 0) + 1

    def build(prefix: tuple, depth: int) -> List[HierarchyNode]:
        children: dict = {}   # name -> count
        for key, c in counts.items():
            if len(key) == depth + 1 and key[:depth] == prefix:
                children[key[depth][1]] = c
        nodes = []
        for name, c in sorted(children.items(), key=lambda kv: -kv[1]):
            new_prefix = prefix + ((LEVELS[depth], name),)
            level_name = LEVELS[depth] if depth < len(LEVELS) else "leaf"
            nodes.append(HierarchyNode(
                level=level_name,
                name=name,
                record_count=c,
                children=build(new_prefix, depth + 1),
            ))
        return nodes

    return HierarchyResponse(
        namespace=namespace,
        levels=LEVELS,
        root=build((), 0),
    )
