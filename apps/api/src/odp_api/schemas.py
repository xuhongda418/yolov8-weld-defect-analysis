"""接口的响应模型与错误格式。

字段名就是前端照着写的那一份，改动要先改这里再改前端。
错误一律是 ``{"message": ..., "hint": ...}``：message 说发生了什么，hint 说怎么改。
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ErrorOut(BaseModel):
    """出错时的响应体。

    Attributes:
        message: 发生了什么，一句话。
        hint: 怎么改，能直接照着做。
    """

    message: str
    hint: str = ""


# ---------------------------------------------------------------- 健康与模型


class ModelBriefOut(BaseModel):
    """健康检查里报的当前模型。"""

    ref: str = ""
    display_name: str = ""


class HealthOut(BaseModel):
    """服务能不能用、在用哪个模型。

    Attributes:
        status: 固定 ok。
        model: 当前模型。
        dataset: 数据集名。
        version: 平台版本。
        workspace: 工作区目录。
        alarm_class: 报警类别，界面上高亮用。
    """

    status: str
    model: ModelBriefOut
    dataset: str
    version: str
    workspace: str
    alarm_class: str = "crack"


class ModelItemOut(BaseModel):
    """模型列表里的一项。"""

    ref: str
    display_name: str
    arch: str
    classes: list[str]
    display_names: dict[str, str] = Field(default_factory=dict)
    dataset: str
    metrics: dict[str, float] = Field(default_factory=dict)
    thresholds: dict[str, float] = Field(default_factory=dict)
    ready: bool
    current: bool


class ModelListOut(BaseModel):
    """模型列表。"""

    items: list[ModelItemOut]
    current: str = ""


class CurrentModelIn(BaseModel):
    """切换模型的请求体。

    Attributes:
        ref: 模型引用、别名或显示名，能唯一对上就行。
    """

    ref: str


class CurrentModelOut(BaseModel):
    """切换之后的当前模型。"""

    current: str


# ---------------------------------------------------------------- 记录


class ImagesOut(BaseModel):
    """一张记录的两张图。"""

    original: str
    rendered: str


class GradeOut(BaseModel):
    """焊缝等级。"""

    name: str
    text: str = ""


class ROIOut(BaseModel):
    """焊缝区域（原图像素）。"""

    x: float
    y: float
    width: float
    height: float
    source: str = "auto"


class SectionRowOut(BaseModel):
    """一个区段的统计。"""

    index: int
    count: int
    classes: dict[str, int] = Field(default_factory=dict)
    density: float
    area_mm2: float


class SidesOut(BaseModel):
    """左中右各多少处缺陷。"""

    left: int = 0
    middle: int = 0
    right: int = 0


class PositionOut(BaseModel):
    """缺陷在焊缝上的位置。"""

    t: float
    lateral: float
    section: int
    side: str
    side_text: str
    length_mm: float
    offset_mm: float


class DetectionOut(BaseModel):
    """一个缺陷。"""

    cls: str
    conf: float
    box: list[float]
    area_mm2: float
    position: PositionOut


class RecordDetailOut(BaseModel):
    """一条检测记录的全部内容，详情页直接用它。"""

    id: str
    created_at: str
    batch: str
    station: str
    weld_no: str
    width: int
    height: int
    model_ref: str
    model_name: str
    thresholds: dict[str, float] = Field(default_factory=dict)
    class_counts: dict[str, int] = Field(default_factory=dict)
    defect_count: int
    area_ratio: float
    grade: GradeOut
    is_defect: bool
    roi: ROIOut
    sections: list[SectionRowOut] = Field(default_factory=list)
    sides: SidesOut
    detections: list[DetectionOut] = Field(default_factory=list)
    images: ImagesOut


class RecordSummaryOut(BaseModel):
    """列表里的一条记录。"""

    id: str
    created_at: str
    batch: str
    station: str
    weld_no: str
    width: int
    height: int
    model_name: str
    class_counts: dict[str, int] = Field(default_factory=dict)
    defect_count: int
    area_ratio: float
    grade: GradeOut
    is_defect: bool
    images: ImagesOut


class RecordPageOut(BaseModel):
    """一页记录。"""

    items: list[RecordSummaryOut]
    total: int
    page: int
    size: int


# ---------------------------------------------------------------- 批次


class BatchCreatedOut(BaseModel):
    """刚提交的一批。"""

    batch_id: str
    total: int


class BatchItemOut(BaseModel):
    """批次里的一张图。"""

    idx: int
    record_id: str = ""
    error: str = ""


class BatchOut(BaseModel):
    """批次进度。"""

    id: str
    status: str
    total: int
    done: int
    failed: int
    items: list[BatchItemOut] = Field(default_factory=list)


# ---------------------------------------------------------------- 统计


class StatsPointOut(BaseModel):
    """按天或按周的一个点。"""

    period: str
    records: int
    defective: int
    defect_rate: float
    counts: dict[str, int] = Field(default_factory=dict)


class ClassCountOut(BaseModel):
    """某一类缺陷在整个范围内的数量。"""

    cls: str
    name: str
    count: int


class GradeRowOut(BaseModel):
    """等级分布的一行。"""

    name: str
    text: str = ""
    welds: int
    share: float


class ParetoRowOut(BaseModel):
    """帕累托图的一行。"""

    cls: str
    name: str
    count: int
    share: float
    cumulative: float


class StatsOut(BaseModel):
    """历史统计。"""

    points: list[StatsPointOut] = Field(default_factory=list)
    by_class: list[ClassCountOut] = Field(default_factory=list)
    grades: list[GradeRowOut] = Field(default_factory=list)
    pareto: list[ParetoRowOut] = Field(default_factory=list)


class HotRowOut(BaseModel):
    """一个高发区段。"""

    index: int
    count: int
    density: float
    reason: str = ""


class HeatOut(BaseModel):
    """区段热力图的格子。"""

    rows: list[str] = Field(default_factory=list)
    cols: list[int] = Field(default_factory=list)
    values: list[list[int]] = Field(default_factory=list)


class SectionGroupOut(BaseModel):
    """一个批次或工位的区段统计。"""

    name: str
    sections: list[SectionRowOut] = Field(default_factory=list)
    hot: list[HotRowOut] = Field(default_factory=list)


class SectionTotalsOut(BaseModel):
    """区段统计的总账。"""

    count: int
    welds: int
    length_m: float


class SectionsOut(BaseModel):
    """区段分布。"""

    by: str
    sections: list[SectionRowOut] = Field(default_factory=list)
    hot: list[HotRowOut] = Field(default_factory=list)
    sides: SidesOut
    total: SectionTotalsOut
    heat: HeatOut
    groups: list[SectionGroupOut] = Field(default_factory=list)


class ClassStatOut(BaseModel):
    """某一类的数量、面积与涉及焊缝数。"""

    count: int
    area_mm2: float
    welds: int


class AreasOut(BaseModel):
    """缺陷面积与焊缝面积的比例。"""

    defect_mm2: float
    weld_mm2: float
    ratio: float


class QualityOut(BaseModel):
    """质量统计。"""

    welds: int
    defective: int
    defect_rate: float
    defects: int
    grades: list[GradeRowOut] = Field(default_factory=list)
    pareto: list[ParetoRowOut] = Field(default_factory=list)
    areas: AreasOut
    by_class: dict[str, ClassStatOut] = Field(default_factory=dict)


# ---------------------------------------------------------------- 追溯


class TraceModelOut(BaseModel):
    """追溯链上的模型。"""

    ref: str = ""
    display_name: str = ""
    arch: str = ""
    dataset: str = ""


class TraceDatasetOut(BaseModel):
    """追溯链上的数据版本。"""

    label: str = ""
    created_at: str = ""


class TraceReviewsOut(BaseModel):
    """追溯链上的复核情况。"""

    pending: int = 0


class TraceChainOut(BaseModel):
    """一条记录往上追到的链路。"""

    model: TraceModelOut
    thresholds: dict[str, float] = Field(default_factory=dict)
    dataset: TraceDatasetOut
    reviews: TraceReviewsOut


class TraceSummaryOut(BaseModel):
    """这次追溯覆盖的范围。"""

    records: int
    defects: int
    defect_rate: float


class TraceOut(BaseModel):
    """追溯结果。"""

    records: list[RecordSummaryOut] = Field(default_factory=list)
    chain: TraceChainOut
    summary: TraceSummaryOut


# ---------------------------------------------------------------- 复核


class ReviewItemOut(BaseModel):
    """复核队列里的一条。"""

    id: str
    record_id: str
    det_index: int
    cls: str
    conf: float
    box: list[float] = Field(default_factory=list)
    reason: str = ""
    status: str
    cls_fixed: str = ""
    box_fixed: list[float] = Field(default_factory=list)
    note: str = ""
    updated_at: str = ""


class ReviewStatsOut(BaseModel):
    """复核队列各状态各多少条。"""

    pending: int = 0
    confirmed: int = 0
    fixed: int = 0
    dropped: int = 0


class ReviewListOut(BaseModel):
    """复核队列。"""

    items: list[ReviewItemOut] = Field(default_factory=list)
    stats: ReviewStatsOut


class ReviewCorrectIn(BaseModel):
    """复核提交的内容。

    Attributes:
        cls: 改成的类别；不改就不写。
        box: 改成的框，[x1, y1, x2, y2] 原图像素。
        drop: 标为误报。
        note: 备注。
    """

    cls: str = ""
    box: list[float] | None = None
    drop: bool = False
    note: str = ""


class ReviewExportOut(BaseModel):
    """回流的结果。"""

    images: int
    dir: str
