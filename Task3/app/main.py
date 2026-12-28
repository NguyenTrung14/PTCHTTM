"""FastAPI cục bộ. Khởi chạy bằng python -m uvicorn app.main:app --no-access-log."""
import os
import secrets
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Literal
from uuid import UUID

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from pydantic import BaseModel, ConfigDict, StrictBool, StrictStr, field_validator

from app import team
from app.models import Filters
from app.retrieval import Retrieval
from app.sources import asset_path, clean, data_path, read_approved
from app.storage import Store

Task = Literal["spam", "offensive"]


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Text(Body):
    text: StrictStr

    @field_validator("text")
    @classmethod
    def check_text(cls, value):
        return clean(value)


class Selection(Body):
    task: Task


class Query(Text, Selection):
    pass


class SampleQuery(Selection):
    message_id: UUID


class Suggestion(Selection):
    message_id: UUID
    proposed: StrictBool


class Review(Body):
    decision: Literal["approved", "rejected"]


def create_app(data: Path | None = None, assets: Path | None = None,
               loader: str | None = None) -> FastAPI:
    directory = data or data_path()
    source_dir = assets or asset_path()

    @asynccontextmanager
    async def lifespan(api):
        api.state.store = Store(directory)
        api.state.filters = Filters(source_dir, loader)
        api.state.retrieval = Retrieval(directory, source_dir)
        api.state.admin = os.getenv("TV3_ADMIN_TOKEN", "")
        api.state.reviewer = os.getenv("TV3_REVIEWER_TOKEN", "")
        if api.state.admin and api.state.admin == api.state.reviewer:
            raise RuntimeError("Phải dùng hai khóa khác nhau.")
        try:
            yield
        finally:
            api.state.retrieval.close()

    api = FastAPI(title="Nhóm 8 · Dịch vụ lọc tin", lifespan=lifespan)
    state = api.state
    registry = CollectorRegistry()
    requests = Counter("tv3_requests", "Số yêu cầu", ["route", "method", "status"], registry=registry)
    errors = Counter("tv3_errors", "Số lỗi HTTP", ["route", "status"], registry=registry)
    latency = Histogram("tv3_request_seconds", "Thời gian phục vụ", ["route"], registry=registry)

    @api.middleware("http")
    async def measure(request: Request, call_next):
        started = perf_counter()
        code = 500
        try:
            response = await call_next(request)
            code = response.status_code
            response.headers["Cache-Control"] = "no-store"
            return response
        finally:
            route = getattr(request.scope.get("route"), "path", "other")
            if route != "/metrics":
                method = request.method if request.method in ("GET", "POST") else "other"
                requests.labels(route, method, str(code)).inc()
                latency.labels(route).observe(perf_counter() - started)
                if code >= 400:
                    errors.labels(route, str(code)).inc()

    @api.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        # FastAPI mặc định có thể lặp lại nội dung input trong lỗi 422.
        return JSONResponse({"detail": "Kiểm tra cấu trúc yêu cầu. Tin cần 1–500 ký tự sau khi bỏ khoảng trắng hai đầu."},
                            status_code=422)

    @api.exception_handler(sqlite3.Error)
    async def storage_error(request, exc):
        return JSONResponse({"detail": "Không thể đọc hoặc ghi SQLite."}, status_code=503)

    def role(x_admin_token: str = Header(default="")):
        for name in ("admin", "reviewer"):
            key = getattr(state, name)
            if key and secrets.compare_digest(x_admin_token.encode(), key.encode()):
                return name
        raise HTTPException(403, "Không có quyền truy cập.")

    def reviewer(current=Depends(role)):
        if current != "reviewer":
            raise HTTPException(403, "Cần quyền duyệt.")

    def catalog():
        try:
            return read_approved(source_dir)
        except (OSError, ValueError):
            raise HTTPException(503, "Kho mẫu chưa sẵn sàng.") from None

    def sample_by_id(key):
        row = catalog().get(key)
        if row is None:
            raise HTTPException(404, "Không tìm thấy mẫu đã duyệt.")
        return row

    def predict_and_save(text, sample=None):
        try:
            prediction = state.filters.predict(text)
        except RuntimeError:
            raise HTTPException(503, "Chưa sẵn sàng cả hai bộ lọc. Xem /health.") from None
        return state.store.save(prediction, sample)

    @api.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(generate_latest(registry), headers={"Content-Type": CONTENT_TYPE_LATEST})

    @api.get("/health")
    def health():
        return state.filters.health()

    @api.post("/predict")
    def predict(body: Text):
        return predict_and_save(body.text)

    @api.get("/stats")
    def statistics(current=Depends(role)):
        return dict(state.store.stats(), role=current)

    @api.get("/messages", dependencies=[Depends(role)])
    def messages():
        return state.store.messages()

    def validation_set():
        if team.enabled():
            try:
                return team.samples()
            except (OSError, ValueError, KeyError, TypeError):
                raise HTTPException(503, "Không xác minh được bộ 20 tin C3.") from None
        return {}

    def validation_text(source_id):
        text = validation_set().get(source_id)
        if text is None:
            raise HTTPException(404, "Không có mã trong bộ đối chiếu.")
        return text

    @api.get("/validation", dependencies=[Depends(role)])
    def validation_ids():
        return list(validation_set())

    @api.post("/validation/{source_id}/predict", dependencies=[Depends(role)])
    def validation_predict(source_id: str):
        # Không gắn liên kết mẫu được duyệt. Không xuất tập xác thực làm phản hồi học.
        return predict_and_save(validation_text(source_id))

    @api.post("/validation/{source_id}/lookup", dependencies=[Depends(role)])
    def validation_lookup(source_id: str, body: Selection):
        return {"match": state.retrieval.nearest(body.task, validation_text(source_id))}

    @api.get("/samples", dependencies=[Depends(role)])
    def samples():
        return [{"sample_id": k, "task": r["task"]} for k, r in catalog().items()]

    @api.post("/samples/{sample_id}/predict", dependencies=[Depends(role)])
    def predict_sample(sample_id: str):
        row = sample_by_id(sample_id)
        return predict_and_save(row["text"], row)

    @api.post("/samples/{sample_id}/lookup", dependencies=[Depends(role)])
    def lookup_sample(sample_id: str, body: SampleQuery):
        row = sample_by_id(sample_id)
        if not state.store.source_matches(str(body.message_id), row):
            raise HTTPException(409, "Mẫu nguồn đã đổi hoặc không thuộc lượt kiểm tra này.")
        return {"match": state.retrieval.nearest(body.task, row["text"])}

    @api.post("/lookup", dependencies=[Depends(role)])
    def lookup(body: Query):
        return {"match": state.retrieval.nearest(body.task, body.text)}

    @api.post("/feedback", dependencies=[Depends(role)])
    def suggest(body: Suggestion):
        try:
            return state.store.suggest(str(body.message_id), body.task, body.proposed)
        except KeyError:
            raise HTTPException(404, "Không tìm thấy mã tin.") from None
        except ValueError:
            raise HTTPException(422, "Nhãn đề xuất phải khác nhãn gốc.") from None
        except sqlite3.IntegrityError:
            raise HTTPException(409, "Đã có đề xuất đang chờ hoặc đã duyệt cho cờ này.") from None

    @api.get("/feedback", dependencies=[Depends(role)])
    def feedback():
        return state.store.feedback()

    @api.post("/feedback/{feedback_id}/review", dependencies=[Depends(reviewer)])
    def review(feedback_id: UUID, body: Review):
        try:
            return state.store.review(str(feedback_id), body.decision)
        except KeyError:
            raise HTTPException(404, "Không tìm thấy đề xuất.") from None
        except ValueError:
            raise HTTPException(409, "Đề xuất đã được xử lý.") from None

    return api


app = create_app()
