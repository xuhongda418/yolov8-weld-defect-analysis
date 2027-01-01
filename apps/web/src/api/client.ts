/**
 * 后端接口封装。
 *
 * 约定：页面里不出现 fetch，全部请求都从这里出。
 * 后端出错时返回 `{ message, hint }`，这里把两行都带出来，页面直接显示“怎么了 + 怎么办”。
 */

const BASE = '/api/v1'

/** 接口错误：message 说明出了什么事，hint 说明能怎么办。 */
export class ApiError extends Error {
  readonly hint: string
  readonly status: number

  constructor(message: string, hint = '', status = 0) {
    super(message)
    this.name = 'ApiError'
    this.hint = hint
    this.status = status
  }
}

/** 把任何异常整理成“怎么了 + 怎么办”两行，页面统一这样显示。 */
export function describeError(error: unknown): { message: string; hint: string } {
  if (error instanceof ApiError) {
    return { message: error.message, hint: error.hint }
  }
  if (error instanceof Error) {
    return {
      message: error.message || '请求失败，原因不明',
      hint: '刷新页面重试一次；如果还是不行，把浏览器控制台里的报错记下来交给维护人员。',
    }
  }
  return { message: String(error ?? '未知错误'), hint: '刷新页面重试一次。' }
}

/* ------------------------------------------------------------------ */
/* 类型：字段顺序与后端返回保持一致                                  */
/* ------------------------------------------------------------------ */

export interface Health {
  status: string
  model: { ref: string; display_name: string }
  dataset: string
  version: string
  workspace: string
}

export interface ModelInfo {
  ref: string
  display_name: string
  arch: string
  classes: string[]
  display_names: Record<string, string>
  dataset: string
  metrics: Record<string, number>
  thresholds: Record<string, number>
  ready: boolean
  current: boolean
}

export interface ModelsResponse {
  items: ModelInfo[]
  current: string
}

export interface DetectionPosition {
  /** 沿焊缝长度方向的相对位置，0 是起点，1 是终点。 */
  t: number
  /** 横向相对位置，0 是左边缘，1 是右边缘。 */
  lateral: number
  section: number
  side: string
  side_text: string
  length_mm: number
  offset_mm: number
}

export interface Detection {
  cls: string
  conf: number
  box: number[]
  area_mm2: number
  position: DetectionPosition
}

export interface SectionRow {
  index: number
  count: number
  classes: Record<string, number>
  density: number
  area_mm2: number
}

export interface Grade {
  name: string
  text: string
}

export interface Sides {
  left: number
  middle: number
  right: number
}

/** 一条焊缝的检测记录（列表和详情共用，列表里个别字段可能为空）。 */
export interface WeldRecord {
  id: string
  created_at: string
  batch: string
  station: string
  weld_no: string
  width: number
  height: number
  model_ref: string
  model_name: string
  thresholds: Record<string, number>
  class_counts: { total: number; [key: string]: number }
  defect_count: number
  area_ratio: number
  grade: Grade
  is_defect: boolean
  roi: { x: number; y: number; width: number; height: number; source: string }
  sections: SectionRow[]
  sides: Sides
  detections: Detection[]
  images: { original: string; rendered: string }
}

export interface RecordListResponse {
  items: WeldRecord[]
  total: number
  page: number
  size: number
}

export interface BatchCreateResponse {
  batch_id: string
  total: number
}

export interface BatchItem {
  idx: number
  record_id: string
  error: string
}

export interface BatchStatus {
  id: string
  status: string
  total: number
  done: number
  failed: number
  items: BatchItem[]
}

export interface StatsPoint {
  period: string
  records: number
  defective: number
  defect_rate: number
  counts: Record<string, number>
}

export interface ClassCount {
  cls: string
  name: string
  count: number
}

export interface GradeRow {
  name: string
  text: string
  welds: number
  share: number
}

export interface ParetoRow {
  cls: string
  name: string
  count: number
  share: number
  cumulative: number
}

export interface StatsResponse {
  points: StatsPoint[]
  by_class: ClassCount[]
  grades: GradeRow[]
  pareto: ParetoRow[]
}

export interface HotSpot {
  index: number
  count: number
  density: number
  reason: string
}

export interface SectionsResponse {
  by: string
  sections: SectionRow[]
  hot: HotSpot[]
  sides: Sides
  total: { count: number; welds: number; length_m: number }
  heat: { rows: string[]; cols: number[]; values: number[][] }
  groups: { name: string; sections: SectionRow[]; hot: HotSpot[] }[]
}

export interface QualityResponse {
  welds: number
  defective: number
  defect_rate: number
  defects: number
  grades: GradeRow[]
  pareto: ParetoRow[]
  areas: { defect_mm2: number; weld_mm2: number; ratio: number }
  by_class: ClassCount[] | Record<string, { count: number; area_mm2?: number; welds?: number }>
}

export interface TraceChain {
  model: string
  thresholds: Record<string, number>
  dataset: string
  reviews: number
}

export interface TraceResponse {
  records: WeldRecord[]
  chain: TraceChain
  summary: Record<string, number | string>
}

export interface ReviewItem {
  id: string
  run: string
  image: string
  frame: number
  cls: string
  conf: number
  box: number[]
  status: string
  reason: string
  cls_fixed: string
  box_fixed: number[]
  note: string
  updated_at: string
}

export interface ReviewsResponse {
  items: ReviewItem[]
  stats: Record<string, number>
}

export interface ReviewExportResponse {
  images: number
  dir: string
}

/** 查询参数：空字符串、undefined、null 都不会拼进 URL。 */
export type Query = Record<string, string | number | boolean | undefined | null>

export interface RecordQuery extends Query {
  batch?: string
  station?: string
  cls?: string
  date_from?: string
  date_to?: string
  page?: number
  size?: number
}

export interface StatsQuery extends Query {
  granularity?: 'day' | 'week'
  batch?: string
  station?: string
}

export interface SectionQuery extends Query {
  batch?: string
  station?: string
  by?: 'batch' | 'station'
}

export interface TraceQuery extends Query {
  batch?: string
  station?: string
  cls?: string
}

export interface CorrectPayload {
  cls?: string
  box?: number[]
  drop?: boolean
  note?: string
}

/* ------------------------------------------------------------------ */
/* 底层请求                                                          */
/* ------------------------------------------------------------------ */

function toQuery(params: Query = {}): string {
  const search = new URLSearchParams()
  for (const [key, value] of Object.entries(params)) {
    if (value === undefined || value === null || value === '') continue
    search.set(key, String(value))
  }
  const text = search.toString()
  return text ? `?${text}` : ''
}

function textOf(value: unknown): string {
  return typeof value === 'string' ? value.trim() : ''
}

async function readBody(response: Response): Promise<unknown> {
  const raw = await response.text()
  if (!raw) return null
  try {
    return JSON.parse(raw)
  } catch {
    return raw
  }
}

const NETWORK_HINT =
  '后端没响应。先确认服务已启动（odp-api 监听 127.0.0.1:8000），再用 npm run dev 启动前端，代理才会生效。'

async function failWith(response: Response, body: unknown): Promise<never> {
  const payload = (body && typeof body === 'object' ? body : {}) as Record<string, unknown>
  const message =
    textOf(payload.message) ||
    textOf(payload.detail) ||
    (typeof body === 'string' ? body.trim().slice(0, 300) : '') ||
    `请求失败（HTTP ${response.status}）`
  const hint =
    textOf(payload.hint) ||
    (response.status === 404
      ? '这个接口不存在，确认后端版本与本前端一致（接口前缀 /api/v1）。'
      : response.status === 422
        ? '参数没通过校验，检查一下填的批次、工位、日期格式。'
        : response.status >= 500
          ? '后端内部出错，看后端终端的报错栈，常见原因是模型未就绪或工作目录缺文件。'
          : '稍等重试；一直失败就把这条提示发给维护人员。')
  throw new ApiError(message, hint, response.status)
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${BASE}${path}`, init)
  } catch {
    throw new ApiError('连不上后端接口（/api/v1）', NETWORK_HINT)
  }
  const body = await readBody(response)
  if (!response.ok) {
    return failWith(response, body)
  }
  return body as T
}

function jsonInit(method: string, payload: unknown): RequestInit {
  return {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload ?? {}),
  }
}

/* ------------------------------------------------------------------ */
/* 系统与模型                                                        */
/* ------------------------------------------------------------------ */

export function health(): Promise<Health> {
  return request<Health>('/health')
}

export function models(): Promise<ModelsResponse> {
  return request<ModelsResponse>('/models')
}

/** 切换当前使用的模型。 */
export function setCurrentModel(ref: string): Promise<{ current: string }> {
  return request<{ current: string }>('/models/current', jsonInit('PUT', { ref }))
}

/* ------------------------------------------------------------------ */
/* 检测与批量                                                        */
/* ------------------------------------------------------------------ */

export interface DetectMeta {
  batch?: string
  station?: string
  weldNo?: string
}

/** 单张检测。 */
export async function detect(file: File, meta: DetectMeta = {}): Promise<WeldRecord> {
  const form = new FormData()
  form.append('file', file)
  if (meta.batch) form.append('batch', meta.batch)
  if (meta.station) form.append('station', meta.station)
  if (meta.weldNo) form.append('weld_no', meta.weldNo)
  return request<WeldRecord>('/detections', { method: 'POST', body: form })
}

export interface BatchMeta {
  batch?: string
  station?: string
}

/** 批量检测：多张图片逐个塞进 files，单个 zip 走 zip 字段。 */
export async function createBatch(files: File[], meta: BatchMeta = {}): Promise<BatchCreateResponse> {
  const form = new FormData()
  const singleZip = files.length === 1 && /\.zip$/i.test(files[0].name)
  if (singleZip) {
    form.append('zip', files[0])
  } else {
    for (const file of files) form.append('files', file)
  }
  if (meta.batch) form.append('batch', meta.batch)
  if (meta.station) form.append('station', meta.station)
  return request<BatchCreateResponse>('/batches', { method: 'POST', body: form })
}

export function batchStatus(id: string): Promise<BatchStatus> {
  return request<BatchStatus>(`/batches/${encodeURIComponent(id)}`)
}

/* ------------------------------------------------------------------ */
/* 记录、图片、导出                                                  */
/* ------------------------------------------------------------------ */

export function records(params: RecordQuery = {}): Promise<RecordListResponse> {
  return request<RecordListResponse>(`/records${toQuery(params)}`)
}

export function record(id: string): Promise<WeldRecord> {
  return request<WeldRecord>(`/records/${encodeURIComponent(id)}`)
}

/** 图片地址：view 为 original（原图）或 rendered（画好框的图）。 */
export function imageUrl(id: string, view: 'original' | 'rendered' = 'rendered'): string {
  return `${BASE}/images/${encodeURIComponent(id)}/${view}`
}

function filenameFrom(disposition: string | null, fallback: string): string {
  if (!disposition) return fallback
  const utf8 = /filename\*=UTF-8''([^;]+)/i.exec(disposition)
  if (utf8) return decodeURIComponent(utf8[1])
  const plain = /filename="?([^";]+)"?/i.exec(disposition)
  return plain ? plain[1] : fallback
}

/** 下载后端导出的 CSV，返回真正保存下来的文件名。 */
export async function downloadCsv(
  kind: 'records' | 'sections',
  params: RecordQuery = {},
): Promise<string> {
  const path = kind === 'records' ? '/exports/records.csv' : '/exports/sections.csv'
  let response: Response
  try {
    response = await fetch(`${BASE}${path}${toQuery(params)}`)
  } catch {
    throw new ApiError('导出失败：连不上后端接口', NETWORK_HINT)
  }
  if (!response.ok) {
    const body = await readBody(response)
    await failWith(response, body)
  }
  const blob = await response.blob()
  const name = filenameFrom(response.headers.get('Content-Disposition'), `${kind}.csv`)
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = name
  document.body.appendChild(anchor)
  anchor.click()
  anchor.remove()
  URL.revokeObjectURL(url)
  return name
}

/* ------------------------------------------------------------------ */
/* 统计、区段、质量                                                  */
/* ------------------------------------------------------------------ */

export function stats(params: StatsQuery = {}): Promise<StatsResponse> {
  return request<StatsResponse>(`/stats${toQuery(params)}`)
}

export function sections(params: SectionQuery = {}): Promise<SectionsResponse> {
  return request<SectionsResponse>(`/sections${toQuery({ by: 'batch', ...params })}`)
}

export function quality(params: Omit<StatsQuery, 'granularity'> = {}): Promise<QualityResponse> {
  return request<QualityResponse>(`/quality${toQuery(params)}`)
}

export function trace(params: TraceQuery = {}): Promise<TraceResponse> {
  return request<TraceResponse>(`/trace${toQuery(params)}`)
}

/* ------------------------------------------------------------------ */
/* 复核与回流                                                        */
/* ------------------------------------------------------------------ */

export function reviews(status: 'pending' | 'all' = 'pending'): Promise<ReviewsResponse> {
  return request<ReviewsResponse>(`/reviews${toQuery({ status })}`)
}

export function correctReview(id: string, payload: CorrectPayload): Promise<ReviewItem> {
  return request<ReviewItem>(`/reviews/${encodeURIComponent(id)}/correct`, jsonInit('POST', payload))
}

/** 把处理完的复核条目写成一份新数据目录，供下一次训练带上。 */
export function exportReviews(): Promise<ReviewExportResponse> {
  return request<ReviewExportResponse>('/reviews/export', jsonInit('POST', {}))
}
