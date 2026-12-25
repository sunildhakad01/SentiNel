import { useEffect, useRef } from 'react'
import { cssVar, useDark } from '@/lib/theme'

/**
 * Hero illustration of concept drift. Payments fall through two decision boundaries: the dashed
 * one stays where it was, the solid one follows as fraud moves. It is a drawing, not model output.
 */
const CYCLE = 16
const ease = (t: number) => t * t * (3 - 2 * t)
/** Position of the fraud pattern over one cycle: hold, move, hold, move back. */
const drift = (t: number) => {
  const u = (t % CYCLE) / CYCLE
  if (u < 0.3) return 0
  if (u < 0.42) return ease((u - 0.3) / 0.12)
  if (u < 0.85) return 1
  return 1 - ease((u - 0.85) / 0.15)
}
const boundary = (x: number, shift: number) => 0.6 - 0.28 * Math.sin((x * 1.15 + 0.1 - shift * 0.62) * Math.PI)
const hash = (n: number) => { const s = Math.sin(n * 127.1 + 11.7) * 43758.5453; return s - Math.floor(s) }

export function BoundaryField({ className }: { className?: string }) {
  const ref = useRef<HTMLCanvasElement>(null)
  const dark = useDark()
  useEffect(() => {
    const canvas = ref.current
    const ctx = canvas?.getContext('2d')
    if (!canvas || !ctx) return
    const colors = { fraud: cssVar('--s3'), missed: cssVar('--critical'), ok: cssVar('--muted'), adaptive: cssVar('--accent'), frozen: cssVar('--s2'), line: cssVar('--line') }
    const still = matchMedia('(prefers-reduced-motion: reduce)').matches
    let frame = 0
    let visible = true
    const draw = (seconds: number) => {
      const { clientWidth: w, clientHeight: h } = canvas
      const ratio = Math.min(devicePixelRatio, 2)
      if (canvas.width !== Math.round(w * ratio)) { canvas.width = Math.round(w * ratio); canvas.height = Math.round(h * ratio) }
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
      ctx.clearRect(0, 0, w, h)
      const world = drift(seconds)
      const learned = drift(Math.max(0, (seconds % CYCLE) - 1.1)) // the adaptive boundary lags: labels arrive late
      const count = Math.round(Math.min(230, w / 3.6))
      for (let i = 0; i < count; i++) {
        const speed = 0.045 + hash(i) * 0.05
        const progress = (hash(i + 500) + seconds * speed) % 1
        const generation = Math.floor(hash(i + 500) + seconds * speed)
        const x = hash(i * 3 + generation * 7)
        const y = progress
        const depth = y - boundary(x, world)
        const fraud = depth > 0.015 && hash(i + generation * 13 + 90) < 0.34
        const caught = y > boundary(x, learned)
        const frozenMisses = fraud && y < boundary(x, 0)
        ctx.globalAlpha = Math.min(1, progress * 8, (1 - progress) * 8) * (fraud ? 1 : 0.45)
        ctx.fillStyle = fraud ? colors.fraud : colors.ok
        ctx.beginPath()
        ctx.arc(x * w, y * h, fraud ? 3.2 : 1.7, 0, 7)
        ctx.fill()
        if (fraud && caught && frozenMisses) {
          ctx.strokeStyle = colors.adaptive
          ctx.lineWidth = 1.5
          ctx.beginPath()
          ctx.arc(x * w, y * h, 7, 0, 7)
          ctx.stroke()
        }
      }
      ctx.globalAlpha = 1
      const curve = (shift: number, color: string, dash: number[], width: number) => {
        ctx.strokeStyle = color
        ctx.lineWidth = width
        ctx.setLineDash(dash)
        ctx.beginPath()
        for (let k = 0; k <= 60; k++) ctx.lineTo((k / 60) * w, boundary(k / 60, shift) * h)
        ctx.stroke()
        ctx.setLineDash([])
      }
      curve(0, colors.frozen, [7, 6], 2)
      curve(learned, colors.adaptive, [], 2.5)
    }
    const tick = (ms: number) => { if (visible) draw(ms / 1000); frame = requestAnimationFrame(tick) }
    const observer = new IntersectionObserver(([e]) => { visible = e.isIntersecting })
    observer.observe(canvas)
    if (still) draw(CYCLE * 0.6)
    else frame = requestAnimationFrame(tick)
    return () => { cancelAnimationFrame(frame); observer.disconnect() }
  }, [dark])
  return <canvas ref={ref} className={className} role="img" aria-label="Illustration: fraudulent payments move across a fixed decision boundary, while an adaptive boundary follows them." />
}
