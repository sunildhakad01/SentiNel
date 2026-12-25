import { BarChart, LineChart, ScatterChart } from 'echarts/charts'
import { GridComponent, MarkLineComponent, TooltipComponent } from 'echarts/components'
import * as echarts from 'echarts/core'
import { SVGRenderer } from 'echarts/renderers'
import { type ReactNode, useEffect, useRef, useState } from 'react'
import { cssVar, useDark } from '@/lib/theme'
import { cn, compact, num } from '@/lib/utils'
import { Segmented } from './ui'

echarts.use([BarChart, LineChart, ScatterChart, GridComponent, TooltipComponent, MarkLineComponent, SVGRenderer])

export type Point = [number, number | null]
export interface Series {
  name: string
  /** CSS variable of a fixed entity colour, for example --s1 for the adaptive system. */
  color: string
  data: Point[]
  dashed?: boolean
  step?: boolean
}
export interface Marker { x: number; label: string; tone?: 'signal' | 'critical' | 'muted' }

interface BaseProps { label: string; className?: string; format?: (v: number) => string; xFormat?: (v: number) => string; xName?: string }

function useChart(option: () => echarts.EChartsCoreOption, deps: unknown[]) {
  const ref = useRef<HTMLDivElement>(null)
  const chart = useRef<echarts.ECharts>(undefined)
  const dark = useDark()
  useEffect(() => {
    if (!ref.current) return
    const instance = (chart.current = echarts.init(ref.current, null, { renderer: 'svg' }))
    const observer = new ResizeObserver(() => instance.resize())
    observer.observe(ref.current)
    return () => { observer.disconnect(); instance.dispose() }
  }, [])
  // Data arrives several times a second; redrawing without animation keeps the eye on the data.
  useEffect(() => { chart.current?.setOption(option(), { replaceMerge: ['series'] }) }, [dark, ...deps])
  return ref
}

function base(format: (v: number) => string) {
  const muted = cssVar('--muted')
  const axis = { axisLabel: { color: muted, fontSize: 11, hideOverlap: true }, axisLine: { lineStyle: { color: cssVar('--line-strong') } }, axisTick: { show: false }, nameTextStyle: { color: muted, fontSize: 11 } }
  return {
    animation: false,
    textStyle: { fontFamily: 'Inter Variable, system-ui, sans-serif' },
    axis,
    grid: { left: 4, right: 14, top: 14, bottom: 4, outerBoundsMode: 'same', outerBoundsContain: 'axisLabel' },
    valueAxis: { ...axis, type: 'value', axisLine: { show: false }, splitLine: { lineStyle: { color: cssVar('--line') } } },
    tooltip: {
      confine: true, backgroundColor: cssVar('--raised'), borderColor: cssVar('--line-strong'), padding: [8, 10],
      textStyle: { color: cssVar('--ink'), fontSize: 12 }, valueFormatter: (v: unknown) => (typeof v === 'number' ? format(v) : 'no data'),
    },
  }
}

function markers(marks: Marker[]) {
  return {
    symbol: 'none', silent: true, animation: false,
    data: marks.map((m) => {
      const color = cssVar(m.tone === 'critical' ? '--critical' : m.tone === 'signal' ? '--signal' : '--muted')
      return { xAxis: m.x, lineStyle: { color, width: 1.5, type: m.tone === 'signal' ? 'solid' : [6, 4] }, label: { show: false } }
    }),
  }
}

const TONE = { critical: '--critical', signal: '--signal', muted: '--muted' }
export function Legend({ series, marks = [] }: { series: Pick<Series, 'name' | 'color' | 'dashed'>[]; marks?: Marker[] }) {
  const kinds = [...new Map(marks.map((m) => [m.label, m])).values()]
  return (
    <ul className="mb-2 flex flex-wrap gap-x-4 gap-y-1 text-[13px] text-muted">
      {series.map((s) => (
        <li key={s.name} className="flex items-center gap-1.5">
          <svg width="16" height="8" aria-hidden><line x1="0" x2="16" y1="4" y2="4" stroke={`var(${s.color})`} strokeWidth="2.5" strokeDasharray={s.dashed ? '4 3' : undefined} /></svg>
          {s.name}
        </li>
      ))}
      {kinds.map((m) => (
        <li key={m.label} className="flex items-center gap-1.5">
          <svg width="8" height="14" aria-hidden><line x1="4" x2="4" y1="0" y2="14" stroke={`var(${TONE[m.tone ?? 'muted']})`} strokeWidth="2" strokeDasharray={m.tone === 'signal' ? undefined : '4 2'} /></svg>
          {m.label}
        </li>
      ))}
    </ul>
  )
}

export function LineChartView({ series, marks = [], label, className, format = (v) => num(v, 3), xFormat = compact, xName, min, max, xMax, area }: BaseProps & { series: Series[]; marks?: Marker[]; min?: number; max?: number; xMax?: number; area?: boolean }) {
  const ref = useChart(() => {
    const b = base(format)
    return {
      animation: false, textStyle: b.textStyle, grid: { ...b.grid, ...(xName ? { bottom: 22 } : {}) },
      tooltip: { ...b.tooltip, trigger: 'axis', axisPointer: { type: 'line', lineStyle: { color: cssVar('--line-strong') }, label: { show: false } } },
      xAxis: { ...b.axis, type: 'value', min: 'dataMin', max: xMax ?? 'dataMax', splitLine: { show: false }, name: xName, nameLocation: 'middle', nameGap: 26, axisLabel: { ...b.axis.axisLabel, formatter: xFormat }, axisPointer: { label: { formatter: (p: { value: number }) => xFormat(p.value) } } },
      yAxis: { ...b.valueAxis, min, max, axisLabel: { ...b.axis.axisLabel, formatter: format } },
      series: series.map((s, i) => ({
        type: 'line', name: s.name, data: s.data, showSymbol: s.data.length < 2, symbolSize: 8, connectNulls: true, step: s.step ? 'end' : false,
        color: cssVar(s.color), lineStyle: { width: 2, type: s.dashed ? [5, 4] : 'solid', cap: 'round', join: 'round' },
        areaStyle: area ? { opacity: 0.1 } : undefined, emphasis: { disabled: true },
        markLine: i === 0 && marks.length ? markers(marks) : undefined,
      })),
    }
  }, [series, marks, xMax, format])
  return (
    <figure className="min-w-0">
      {(series.length > 1 || marks.length > 0) && <Legend series={series} marks={marks} />}
      <div ref={ref} role="img" aria-label={label} className={cn('h-60 w-full', className)} />
    </figure>
  )
}

export interface BarSeries { name: string; color: string; data: (number | null)[]; errors?: number[] }
export function BarChartView({ categories, series, label, className, format = (v) => num(v, 3), horizontal, stacked, max }: BaseProps & { categories: string[]; series: BarSeries[]; horizontal?: boolean; stacked?: boolean; max?: number }) {
  const ref = useChart(() => {
    const b = base(format)
    const category = { ...b.axis, type: 'category', data: categories, inverse: horizontal, axisLabel: { ...b.axis.axisLabel, interval: horizontal ? 0 : 'auto', width: horizontal ? 150 : undefined, overflow: 'break' } }
    const value = { ...b.valueAxis, max, axisLabel: { ...b.axis.axisLabel, formatter: format } }
    return {
      animation: false, textStyle: b.textStyle, grid: b.grid,
      tooltip: { ...b.tooltip, trigger: 'axis', axisPointer: { type: 'shadow', shadowStyle: { color: cssVar('--raised'), opacity: 0.5 } } },
      xAxis: horizontal ? value : category, yAxis: horizontal ? category : value,
      series: series.map((s, i) => ({
        type: 'bar', name: s.name, data: s.data, color: cssVar(s.color), barMaxWidth: 20, barGap: '12%', stack: stacked ? 'all' : undefined,
        itemStyle: {
          borderRadius: stacked && i < series.length - 1 ? 0 : horizontal ? [0, 4, 4, 0] : [4, 4, 0, 0],
          ...(stacked ? { borderColor: cssVar('--surface'), borderWidth: 1 } : {}),
        },
        emphasis: { disabled: true },
      })),
    }
  }, [categories, series, format, max])
  return (
    <figure className="min-w-0">
      {series.length > 1 && <Legend series={series} />}
      <div ref={ref} role="img" aria-label={label} className={cn('h-60 w-full', className)} />
    </figure>
  )
}

/** Every chart that matters can also be read as a table. */
export function ChartOrTable({ chart, table }: { chart: ReactNode; table: ReactNode }) {
  const [view, setView] = useState<'chart' | 'table'>('chart')
  return (
    <div>
      <div className="mb-3 flex justify-end"><Segmented label="View" value={view} onChange={setView} options={[['chart', 'Chart'], ['table', 'Table']]} /></div>
      {view === 'chart' ? chart : table}
    </div>
  )
}
