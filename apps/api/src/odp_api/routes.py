"""全部接口。

前缀统一是 ``/api/v1``，字段名以 ``schemas`` 为准。
接口都是普通函数（不是 async）：检测本身是 CPU 活，交给框架的线程池跑，
这样同一时间既能接下一张图的上传，又不会把事件循环堵住。
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, File, Form, Query, UploadFile
from fastapi.responses import FileResponse, Response

from odplatform import __version__

from . import batches, catalog, db, history, records, reviews
from .config import API_PREFIX, Settings
from .schemas import (
    BatchCreatedOut,
    BatchOut,
    CurrentModelIn,
    CurrentModelOut,
    HealthOut,
    ModelListOut,
    QualityOut,
    RecordDetailOut,
    RecordPageOut,
    ReviewCorrectIn,
    ReviewExportOut,
    ReviewItemOut,
    ReviewListOut,
    SectionsOut,
    StatsOut,
    TraceOut,
)


def build(settings: Settings) -> APIRouter:
    """造出全部路由。

    Args:
        settings: 启动设置；上传大小上限、报警类别从这里读。

    Returns:
        带 ``/api/v1`` 前缀的路由表。
    """
    router = APIRouter(prefix=API_PREFIX, tags=["odp"])

    # ------------------------------------------------------------ 状态与模型

    @router.get("/health", response_model=HealthOut, summary="服务状态与当前模型")
    def health() -> dict[str, Any]:
        """服务能不能用、在跑哪个模型。"""
        with db.session() as conn:
            entry = catalog.entry_of(conn)
            dataset = catalog.dataset_name(conn)
        model = {"ref": "", "display_name": ""}
        if entry is not None:
            model = {"ref": entry.card.ref, "display_name": entry.card.display_name}
        return {
            "status": "ok",
            "model": model,
            "dataset": dataset,
            "version": __version__,
            "workspace": str(settings.workspace or ""),
            "alarm_class": settings.alarm_class,
        }

    @router.get("/models", response_model=ModelListOut, summary="模型列表")
    def list_models() -> dict[str, Any]:
        """全部模型，带“能不能用”和“是不是当前模型”。"""
        with db.session() as conn:
            return catalog.list_models(conn)

    @router.put("/models/current", response_model=CurrentModelOut, summary="切换当前模型")
    def choose_model(body: CurrentModelIn) -> dict[str, Any]:
        """切换当前模型；传别名或训练运行编号都认。"""
        with db.session() as conn:
            return catalog.set_current(conn, body.ref)

    # ------------------------------------------------------------ 检测

    @router.post("/detections", response_model=RecordDetailOut, summary="检测一张图")
    def create_detection(
        file: UploadFile = File(..., description="一张焊缝图"),
        batch: str = Form("", description="批次号"),
        station: str = Form("", description="工位"),
        weld_no: str = Form("", description="焊缝编号"),
    ) -> dict[str, Any]:
        """一张图：检测、入库，返回记录详情。"""
        data = file.file.read()
        with db.session() as conn:
            return records.add(
                conn,
                settings,
                data=data,
                filename=file.filename or "upload.jpg",
                batch=batch.strip(),
                station=station.strip(),
                weld_no=weld_no.strip(),
            )

    @router.post("/batches", response_model=BatchCreatedOut, summary="提交一批图或一个 zip")
    def create_batch(
        files: list[UploadFile] | None = File(None, description="表单字段 files，可以重复"),
        zip: UploadFile | None = File(None, description="一个 zip，里面是焊缝图"),
        batch: str = Form("", description="批次号"),
        station: str = Form("", description="工位"),
    ) -> dict[str, Any]:
        """收下一批图，排队慢慢跑，进度按 batch_id 查。"""
        uploads = [
            (item.filename or f"upload{index}.jpg", item.file)
            for index, item in enumerate(files or [], start=1)
        ]
        archive = (zip.filename or "archive.zip", zip.file) if zip is not None else None
        return batches.submit(
            settings,
            files=uploads,
            archive=archive,
            batch=batch.strip(),
            station=station.strip(),
        )

    @router.get("/batches/{batch_id}", response_model=BatchOut, summary="批次进度")
    def batch_progress(batch_id: str) -> dict[str, Any]:
        """这批跑到哪了：总数、完成、失败，每张的结果或原因。"""
        with db.session() as conn:
            return batches.get(conn, batch_id)

    # ------------------------------------------------------------ 记录

    @router.get("/records", response_model=RecordPageOut, summary="翻历史")
    def list_records(
        batch: str = Query("", description="批次号"),
        station: str = Query("", description="工位"),
        cls: str = Query("", description="只看含这一类的记录"),
        date_from: str = Query("", description="起始日期 YYYY-MM-DD"),
        date_to: str = Query("", description="截止日期 YYYY-MM-DD"),
        page: int = Query(1, ge=1, description="第几页"),
        size: int = Query(20, ge=1, le=200, description="每页几条"),
    ) -> dict[str, Any]:
        """按批次、工位、类别、日期翻历史。"""
        with db.session() as conn:
            return records.list_records(
                conn,
                batch=batch.strip(),
                station=station.strip(),
                cls=cls.strip(),
                date_from=date_from.strip(),
                date_to=date_to.strip(),
                page=page,
                size=size,
            )

    @router.get("/records/{record_id}", response_model=RecordDetailOut, summary="记录详情")
    def record_detail(record_id: str) -> dict[str, Any]:
        """一条记录的全部内容。"""
        with db.session() as conn:
            return records.get(conn, record_id)

    @router.get("/images/{record_id}/original", summary="原图")
    def original_image(record_id: str) -> FileResponse:
        """原图（按上传时的格式存）。"""
        with db.session() as conn:
            path, _ = records.images_of(conn, record_id)
        return FileResponse(path)

    @router.get("/images/{record_id}/rendered", summary="画好框的图")
    def rendered_image(record_id: str) -> FileResponse:
        """检测结果图，页面上直接显示这张。"""
        with db.session() as conn:
            _, path = records.images_of(conn, record_id)
        return FileResponse(path)

    # ------------------------------------------------------------ 统计

    @router.get("/stats", response_model=StatsOut, summary="历史统计")
    def stats(
        granularity: str = Query("day", description="day 或 week"),
        batch: str = Query("", description="批次号"),
        station: str = Query("", description="工位"),
    ) -> dict[str, Any]:
        """按天或按周的缺陷率、分类计数、等级分布、帕累托。"""
        with db.session() as conn:
            return history.stats(
                conn, granularity=granularity.strip(), batch=batch.strip(), station=station.strip()
            )

    @router.get("/sections", response_model=SectionsOut, summary="区段分布")
    def sections(
        batch: str = Query("", description="批次号"),
        station: str = Query("", description="工位"),
        by: str = Query("batch", description="batch 或 station"),
    ) -> dict[str, Any]:
        """每段的缺陷数、高发区段、左中右、热力图、分组对比。"""
        with db.session() as conn:
            return history.sections(
                conn, by=by.strip(), batch=batch.strip(), station=station.strip()
            )

    @router.get("/quality", response_model=QualityOut, summary="质量统计")
    def quality(
        batch: str = Query("", description="批次号"),
        station: str = Query("", description="工位"),
    ) -> dict[str, Any]:
        """缺陷率、等级分布、帕累托、面积占比。"""
        with db.session() as conn:
            return history.quality(conn, batch=batch.strip(), station=station.strip())

    @router.get("/trace", response_model=TraceOut, summary="追溯")
    def trace(
        batch: str = Query("", description="批次号"),
        station: str = Query("", description="工位"),
        cls: str = Query("", description="只看含这一类的记录"),
    ) -> dict[str, Any]:
        """这批记录来自哪个模型、哪套阈值、哪个数据版本。"""
        with db.session() as conn:
            return history.trace(
                conn, batch=batch.strip(), station=station.strip(), cls=cls.strip()
            )

    # ------------------------------------------------------------ 复核

    @router.get("/reviews", response_model=ReviewListOut, summary="复核队列")
    def list_reviews(status: str = Query("pending", description="pending/confirmed/fixed/dropped")) -> dict[str, Any]:
        """待复核（以及已处理）的检出。"""
        with db.session() as conn:
            return reviews.list_items(conn, status=status.strip())

    @router.post("/reviews/{review_id}/correct", response_model=ReviewItemOut, summary="修正一条")
    def correct_review(review_id: str, body: ReviewCorrectIn) -> dict[str, Any]:
        """改类别、改框、标为误报，或者只写一句备注。"""
        with db.session() as conn:
            return reviews.correct(
                conn,
                review_id,
                cls=body.cls.strip(),
                box=body.box,
                drop=body.drop,
                note=body.note.strip(),
            )

    @router.post("/reviews/export", response_model=ReviewExportOut, summary="回流到原始数据")
    def export_reviews() -> dict[str, Any]:
        """把处理过的条目写成一份 YOLO 数据，下一次 prepare 会带上它。"""
        with db.session() as conn:
            return reviews.export(conn)

    # ------------------------------------------------------------ 导出

    @router.get("/exports/records.csv", summary="导出记录明细")
    def export_records(
        batch: str = Query("", description="批次号"),
        station: str = Query("", description="工位"),
        cls: str = Query("", description="只看含这一类的记录"),
        date_from: str = Query("", description="起始日期 YYYY-MM-DD"),
        date_to: str = Query("", description="截止日期 YYYY-MM-DD"),
    ) -> Response:
        """记录明细表，文件名带日期。"""
        with db.session() as conn:
            filename, text = records.export_csv(
                conn,
                batch=batch.strip(),
                station=station.strip(),
                cls=cls.strip(),
                date_from=date_from.strip(),
                date_to=date_to.strip(),
            )
        return _csv(filename, text)

    @router.get("/exports/sections.csv", summary="导出区段统计")
    def export_sections(
        batch: str = Query("", description="批次号"),
        station: str = Query("", description="工位"),
    ) -> Response:
        """区段统计表，文件名带日期。"""
        with db.session() as conn:
            filename, text = history.sections_csv(
                conn, batch=batch.strip(), station=station.strip()
            )
        return _csv(filename, text)

    return router


def _csv(filename: str, text: str) -> Response:
    """把 CSV 文本包成下载响应。"""
    return Response(
        content=text.encode("utf-8"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
