/** 界面里反复用到的格式化与文案映射。 */

/** 类别英文名 → 中文名，后端给 display_names 时以后端为准。 */
export const CLASS_TEXT: Record<string, string> = {
  porosity: '气孔',
  crack: '裂纹',
  spatter: '飞溅',
}

/** 缺陷在焊缝横向的左中右。 */
export const SIDE_TEXT: Record<string, string> = {
  left: '左侧',
  middle: '中部',
  right: '右侧',
}

export function clsText(cls: string, names?: Record<string, string> | null): string {
  return names?.[cls] || CLASS_TEXT[cls] || cls || '—'
}

export function sideText(side: string): string {
  return SIDE_TEXT[side] || side || '—'
}

/** 0.1234 → 12.3% */
export function pct(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  return `${(value * 100).toFixed(digits)}%`
}

export function num(value: number | null | undefined, digits = 0): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  return value.toFixed(digits)
}

/** 面积等小数量：小于 1 时多留两位小数。 */
export function amount(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  return Math.abs(value) < 1 ? value.toFixed(3) : value.toFixed(2)
}

/** 2026-01-01T09:30:00 → 2026-01-01 09:30 */
export function timeText(iso: string): string {
  if (!iso) return '—'
  const parsed = new Date(iso)
  if (Number.isNaN(parsed.getTime())) return iso
  const pad = (v: number) => String(v).padStart(2, '0')
  return `${parsed.getFullYear()}-${pad(parsed.getMonth() + 1)}-${pad(parsed.getDate())} ${pad(parsed.getHours())}:${pad(parsed.getMinutes())}`
}

/** 趋势图横轴：2026-01-01 → 01-01，2026-W03 → W03。 */
export function periodText(period: string): string {
  if (!period) return '—'
  if (/^\d{4}-\d{2}-\d{2}$/.test(period)) return period.slice(5)
  return period.replace(/^\d{4}-/, '')
}

export function bytesText(size: number): string {
  if (!size) return '0 B'
  if (size < 1024) return `${size} B`
  if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KB`
  return `${(size / 1024 / 1024).toFixed(2)} MB`
}

/** 等级 A/B/C/D → 颜色档位，用于徽标配色。 */
export function gradeTone(name: string | undefined): 'ok' | 'mild' | 'warn' | 'bad' | 'plain' {
  switch ((name || '').toUpperCase()) {
    case 'A':
      return 'ok'
    case 'B':
      return 'mild'
    case 'C':
      return 'warn'
    case 'D':
      return 'bad'
    default:
      return 'plain'
  }
}

/** 阈值对象 → “conf 0.25 · iou 0.45”，空对象给个占位。 */
export function thresholdText(thresholds: Record<string, number> | null | undefined): string {
  const rows = Object.entries(thresholds || {})
  if (!rows.length) return '未给出'
  return rows.map(([key, value]) => `${key} ${Number(value).toFixed(2)}`).join(' · ')
}

/** 模型的指标对象 → 一行文本。 */
export function metricsText(metrics: Record<string, number> | null | undefined): string {
  const rows = Object.entries(metrics || {})
  if (!rows.length) return '没有指标数据'
  return rows
    .map(([key, value]) => `${key} ${Number.isFinite(value) ? Number(value).toFixed(3) : value}`)
    .join(' · ')
}

/** 次数/条数 → “3 处” */
export function countText(value: number | null | undefined, unit = '处'): string {
  return `${num(value ?? 0)} ${unit}`
}
