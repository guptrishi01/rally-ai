import { useEffect, useMemo, useState } from 'react'
import { useReducedMotion } from 'motion/react'
import { Canvas, type ThreeEvent } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'
import * as THREE from 'three'
import { api, ApiError } from '../api'
import type { Landscape, LandscapePattern, LandscapePoint } from '../types'
import Skeleton from './Skeleton'

// Hexes mirror index.css's tokens (three.js cannot read CSS variables).
const WIN = '#2b752f' // --color-win
const LOSS = '#b00512' // --color-loss
const UNKNOWN = '#7e8496' // --color-faint
const PAPER = '#fbf8f0' // --color-paper-3
const SINK = '#e7decb' // --color-paper-sink
const LINE = '#cfcbbd' // --color-line-strong

const R = 4.2 // half-width of the drawn square, scene units
const HEIGHT = 9 // scene units per unit of win rate (0.1 above average = 0.9 up)
const FULL_COLOUR_AT = 0.12 // a spot this far from average is fully coloured

type Side = 'all' | 'serve' | 'return'
type View = '3d' | 'flat'

function hasWebGL(): boolean {
  try {
    const canvas = document.createElement('canvas')
    return Boolean(canvas.getContext('webgl2') || canvas.getContext('webgl'))
  } catch {
    return false
  }
}

const pct = (v: number) => `${Math.round(v * 100)}%`

/** Diverging colour for a spot: paper at the average, green above, red below,
 *  washed back toward paper where too few points sit nearby to say. */
function spotColour(rate: number, base: number, certain: boolean): THREE.Color {
  const d = rate - base
  const t = Math.min(1, Math.abs(d) / FULL_COLOUR_AT)
  const colour = new THREE.Color(PAPER).lerp(new THREE.Color(d >= 0 ? WIN : LOSS), t * 0.9)
  return certain ? colour : colour.lerp(new THREE.Color(SINK), 0.6)
}

function pointColour(p: LandscapePoint) {
  if (p.status === 'unknown' || p.point_won === null) return UNKNOWN
  return p.point_won ? WIN : LOSS
}

function statusWords(p: LandscapePoint) {
  if (p.status === 'unknown') return 'Winner unknown - not counted'
  const outcome = p.point_won ? 'Won' : 'Lost'
  if (p.status === 'confirmed') return `${outcome} - confirmed by you`
  return `${outcome} - staged call, not confirmed${p.in_basis ? ' (counted provisionally)' : ' (not counted)'}`
}

/** Maps the landscape's own coordinates into the drawn square. */
function useScales(data: Landscape) {
  return useMemo(() => {
    const { xs, ys } = data.grid
    const x0 = xs[0]
    const x1 = xs[xs.length - 1]
    const y0 = ys[0]
    const y1 = ys[ys.length - 1]
    const sx = (x: number) => ((x - x0) / (x1 - x0 || 1)) * 2 * R - R
    const sz = (y: number) => -(((y - y0) / (y1 - y0 || 1)) * 2 * R - R)
    const base = data.overall?.rate ?? 0.5
    const h = (rate: number) => (rate - base) * HEIGHT
    const cellAt = (sceneX: number, sceneZ: number) => {
      const n = xs.length
      const i = Math.round(((-sceneZ + R) / (2 * R)) * (n - 1))
      const j = Math.round(((sceneX + R) / (2 * R)) * (n - 1))
      return i >= 0 && j >= 0 && i < n && j < n ? { i, j } : null
    }
    return { sx, sz, h, base, cellAt }
  }, [data])
}

function Surface({ data, onCell }: { data: Landscape; onCell: (c: { i: number; j: number } | null) => void }) {
  const { sx, sz, h, base, cellAt } = useScales(data)
  const geometry = useMemo(() => {
    const { xs, ys, rate, certain } = data.grid
    const n = xs.length
    const positions: number[] = []
    const colours: number[] = []
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        positions.push(sx(xs[j]), h(rate[i][j]), sz(ys[i]))
        const c = spotColour(rate[i][j], base, certain[i][j])
        colours.push(c.r, c.g, c.b)
      }
    }
    const index: number[] = []
    for (let i = 0; i < n - 1; i++) {
      for (let j = 0; j < n - 1; j++) {
        const a = i * n + j
        index.push(a, a + n, a + 1, a + 1, a + n, a + n + 1)
      }
    }
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3))
    g.setAttribute('color', new THREE.Float32BufferAttribute(colours, 3))
    g.setIndex(index)
    g.computeVertexNormals()
    return g
  }, [data, sx, sz, h, base])

  useEffect(() => () => geometry.dispose(), [geometry])

  return (
    <group>
      <mesh
        geometry={geometry}
        onPointerMove={(e: ThreeEvent<PointerEvent>) => onCell(cellAt(e.point.x, e.point.z))}
        onPointerOut={() => onCell(null)}
      >
        <meshStandardMaterial vertexColors side={THREE.DoubleSide} roughness={0.85} metalness={0} />
      </mesh>
      <mesh geometry={geometry}>
        <meshBasicMaterial color={LINE} wireframe transparent opacity={0.35} />
      </mesh>
    </group>
  )
}

function Dots({
  data,
  hovered,
  onHover,
}: {
  data: Landscape
  hovered: number | null
  onHover: (i: number | null) => void
}) {
  const { sx, sz, h } = useScales(data)
  return (
    <>
      {data.points.map((p, i) => (
        <mesh
          key={i}
          position={[sx(p.x), h(p.local.rate) + 0.09, sz(p.y)]}
          scale={hovered === i ? 1.9 : 1}
          onPointerOver={(e) => {
            e.stopPropagation()
            onHover(i)
          }}
          onPointerOut={() => onHover(null)}
        >
          <sphereGeometry args={[p.status === 'confirmed' ? 0.085 : 0.065, 12, 12]} />
          <meshStandardMaterial
            color={pointColour(p)}
            transparent={p.status !== 'confirmed'}
            opacity={p.status === 'confirmed' ? 1 : 0.6}
            roughness={0.5}
          />
        </mesh>
      ))}
    </>
  )
}

/** The non-3D fallback: the same surface as a heatmap, the same dots on it. */
function Flat({
  data,
  hovered,
  onHover,
  onCell,
}: {
  data: Landscape
  hovered: number | null
  onHover: (i: number | null) => void
  onCell: (c: { i: number; j: number } | null) => void
}) {
  const { xs, ys, rate, certain } = data.grid
  const n = xs.length
  const base = data.overall?.rate ?? 0.5
  const size = 100 / n
  const px = (x: number) => ((x - xs[0]) / (xs[n - 1] - xs[0] || 1)) * 100
  const py = (y: number) => 100 - ((y - ys[0]) / (ys[n - 1] - ys[0] || 1)) * 100
  return (
    <svg
      viewBox="0 0 100 100"
      className="block h-full w-full"
      role="img"
      aria-label="Point landscape, flat view: colour shows how often points in each area were won"
      onMouseLeave={() => onCell(null)}
    >
      {rate.map((row, i) =>
        row.map((r, j) => (
          <rect
            key={`${i}-${j}`}
            x={j * size}
            y={100 - (i + 1) * size}
            width={size + 0.05}
            height={size + 0.05}
            fill={`#${spotColour(r, base, certain[i][j]).getHexString()}`}
            onMouseEnter={() => onCell({ i, j })}
          />
        )),
      )}
      {data.points.map((p, i) => (
        <circle
          key={i}
          cx={px(p.x)}
          cy={py(p.y)}
          r={hovered === i ? 1.6 : p.status === 'confirmed' ? 1.05 : 0.8}
          fill={pointColour(p)}
          fillOpacity={p.status === 'confirmed' ? 1 : 0.6}
          stroke={PAPER}
          strokeWidth={0.2}
          tabIndex={0}
          aria-label={`${statusWords(p)}: ${p.shots.join(', ')}`}
          onMouseEnter={() => onHover(i)}
          onFocus={() => onHover(i)}
          onMouseLeave={() => onHover(null)}
          onBlur={() => onHover(null)}
        />
      ))}
    </svg>
  )
}

function Choice<T extends string>({
  label,
  value,
  options,
  onChange,
  testid,
}: {
  label: string
  value: T
  options: readonly (readonly [T, string])[]
  onChange: (v: T) => void
  testid: string
}) {
  return (
    <div role="radiogroup" aria-label={label} className="flex flex-wrap items-center gap-2">
      <span className="eyebrow mr-1">{label}</span>
      {options.map(([v, text]) => {
        const on = v === value
        return (
          <button
            key={v}
            type="button"
            role="radio"
            aria-checked={on}
            data-testid={`${testid}-${v}`}
            onClick={() => onChange(v)}
            className="rounded-full border px-3 py-1.5 text-[12px] transition-colors"
            style={{
              borderColor: on ? 'var(--color-accent)' : 'var(--color-line-strong)',
              background: on ? 'color-mix(in srgb, var(--color-accent) 10%, transparent)' : 'transparent',
              color: on ? 'var(--color-accent-deep)' : 'var(--color-dim)',
            }}
          >
            {text}
          </button>
        )
      })}
    </div>
  )
}

const VERDICT_WORDS: Record<LandscapePattern['verdict'], string> = {
  stronger: 'stands out',
  weaker: 'stands out',
  unclear: 'not clear yet',
  too_few: 'too few points',
}

function PatternList({ title, items, tone }: { title: string; items: LandscapePattern[]; tone: string }) {
  return (
    <div>
      <p className="eyebrow border-t border-[var(--color-line)] pt-4">{title}</p>
      {items.length === 0 ? (
        <p className="mt-3 text-[14px] text-[var(--color-dim)]">
          Nothing to list yet - no pattern has enough points with a winner on this side of your average.
        </p>
      ) : (
        <ul className="mt-3 space-y-3">
          {items.map((p) => (
            <li key={p.key} className="text-[14px] leading-relaxed">
              <span
                className="eyebrow mr-2 rounded-full border px-2 py-0.5"
                style={{
                  borderColor: p.verdict === 'unclear' ? 'var(--color-line-strong)' : tone,
                  color: p.verdict === 'unclear' ? 'var(--color-dim)' : tone,
                }}
              >
                {VERDICT_WORDS[p.verdict]}
              </span>
              {p.tip}
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

function rateText(p: LandscapePattern) {
  if (p.rate.rate === null) return 'no winners yet'
  return `${pct(p.rate.rate)} of ${Math.round(p.rate.n)} (likely ${pct(p.rate.low)}-${pct(p.rate.high)})`
}

export default function PointLandscape() {
  const reduced = useReducedMotion()
  const webgl = useMemo(() => hasWebGL(), [])
  const [side, setSide] = useState<Side>('all')
  const [match, setMatch] = useState<string | null>(null)
  const [provisional, setProvisional] = useState(false)
  const [view, setView] = useState<View>(webgl ? '3d' : 'flat')
  const [data, setData] = useState<Landscape | null>(null)
  const [loadedKey, setLoadedKey] = useState<string | null>(null)
  const requestKey = `${side}|${match ?? ''}|${provisional}`
  const [error, setError] = useState<string | null>(null)
  // Bumped by "Try again": a failed request is asked for again, unchanged.
  const [attempt, setAttempt] = useState(0)
  const [hovered, setHovered] = useState<number | null>(null)
  const [cell, setCell] = useState<{ i: number; j: number } | null>(null)
  const [spinning, setSpinning] = useState(true)

  useEffect(() => {
    let live = true
    api
      .landscape({ side, match, provisional })
      .then((d) => {
        if (!live) return
        setError(null)
        setData(d)
        setLoadedKey(`${side}|${match ?? ''}|${provisional}`)
        setHovered(null)
        setCell(null)
      })
      .catch((e) => live && setError(e instanceof ApiError ? e.message : 'Could not load the landscape.'))
    return () => {
      live = false
    }
  }, [side, match, provisional, attempt])

  function retry() {
    setError(null)
    setAttempt((n) => n + 1)
  }

  // Said with a way out: before, an error replaced the whole landscape
  // (controls included) until the tab was left and opened again.
  const failure = error && (
    <div className="panel-sunk mt-4 flex flex-wrap items-center gap-4 p-5 text-[14px]" role="alert">
      <span className="text-[var(--color-dim)]">{error}</span>
      <button type="button" className="btn" onClick={retry} data-testid="landscape-retry">
        Try again
      </button>
    </div>
  )
  if (data === null) return failure || <Skeleton className="h-[460px]" />

  const c = data.counts
  const matchLabel = (key: string) => data.matches.find((m) => m.key === key)?.label ?? key
  const point = hovered !== null ? data.points[hovered] : null
  const spot =
    cell !== null
      ? {
          rate: data.grid.rate[cell.i][cell.j],
          low: data.grid.low[cell.i][cell.j],
          high: data.grid.high[cell.i][cell.j],
          n: data.grid.n_eff[cell.i][cell.j],
          certain: data.grid.certain[cell.i][cell.j],
        }
      : null
  const axis = (k: number) => {
    const a = data.axes[k]
    if (!a || (a.positive.length === 0 && a.negative.length === 0)) return 'no clear direction'
    const parts = []
    if (a.negative.length) parts.push(`${a.negative.join(', ')} ←`)
    if (a.positive.length) parts.push(`→ ${a.positive.join(', ')}`)
    return `${parts.join('  ')} (${pct(a.explained)} of the variation)`
  }
  const autoRotate = !reduced && spinning && view === '3d'
  // Until the new answer arrives the old one stays up, dimmed and labelled, so
  // a toggle never shows numbers that belong to the other setting.
  const stale = loadedKey !== requestKey

  return (
    <div data-testid="landscape" aria-busy={stale}>
      <div className="flex flex-col gap-3">
        <Choice
          label="Points"
          value={side}
          options={[
            ['all', 'All'],
            ['serve', 'On serve'],
            ['return', 'On return'],
          ]}
          onChange={setSide}
          testid="landscape-side"
        />
        <div className="flex flex-wrap items-center gap-x-6 gap-y-3">
          <Choice
            label="Winners"
            value={provisional ? 'provisional' : 'confirmed'}
            options={[
              ['confirmed', 'Confirmed only'],
              ['provisional', 'Include unconfirmed'],
            ]}
            onChange={(v) => setProvisional(v === 'provisional')}
            testid="landscape-basis"
          />
          {webgl && (
            <Choice
              label="View"
              value={view}
              options={[
                ['3d', '3D'],
                ['flat', 'Flat'],
              ]}
              onChange={setView}
              testid="landscape-view"
            />
          )}
          <label className="flex items-center gap-2">
            <span className="eyebrow">Match</span>
            <select
              value={match ?? ''}
              onChange={(e) => setMatch(e.target.value || null)}
              className="field num w-auto max-w-[16rem] py-1.5 text-[13px]"
              data-testid="landscape-match"
            >
              <option value="">All matches</option>
              {data.matches.map((m) => (
                <option key={m.key} value={m.key}>
                  {m.label}
                  {m.source === 'tracker' ? ' (tracked)' : ''}
                </option>
              ))}
            </select>
          </label>
        </div>
      </div>

      {failure}
      {stale && !error && (
        <p className="eyebrow mt-4" role="status" data-testid="landscape-updating">
          Updating…
        </p>
      )}
      <div style={{ opacity: stale ? 0.45 : 1, transition: reduced ? 'none' : 'opacity 200ms' }}>
      <p className="mt-5 text-[14px] leading-relaxed text-[var(--color-ink-2)]" data-testid="landscape-basis-line">
        <span className="num">{c.points}</span> points from <span className="num">{c.matches}</span>{' '}
        {c.matches === 1 ? 'match' : 'matches'} are drawn. The height rests on{' '}
        <span className="num">{c.basis_points}</span> of them
        {provisional
          ? ` - ${c.confirmed} confirmed by you and ${c.basis_points - c.confirmed} called by the reconstruction or tracker but not yet confirmed`
          : ', the ones whose winner you confirmed'}
        {data.overall?.rate != null &&
          `, won ${pct(data.overall.rate)} overall (likely ${pct(data.overall.low)}-${pct(data.overall.high)})`}
        . {c.unknown > 0 && `${c.unknown} points with no known winner are drawn grey and never counted.`}
      </p>

      {provisional && (
        <p
          className="mt-3 border-l-2 pl-3 text-[13px] leading-relaxed text-[var(--color-dim)]"
          style={{ borderColor: 'var(--color-loss)' }}
          data-testid="landscape-provisional"
        >
          Provisional: unconfirmed winners are guesses from shot data and can be wrong. Read this as a
          draft until the points are confirmed in review.
        </p>
      )}
      {!provisional && c.basis_points < 10 && c.points > 0 && (
        <p className="panel-sunk mt-3 p-4 text-[13px] leading-relaxed text-[var(--color-dim)]" data-testid="landscape-thin">
          Only {c.basis_points} {c.basis_points === 1 ? 'point has' : 'points have'} a winner you confirmed, so the
          landscape stays flat on purpose - there is not enough to tell a strength from luck. Confirm points in
          review, or{' '}
          <button type="button" className="link" onClick={() => setProvisional(true)}>
            look at the provisional version
          </button>
          .
        </p>
      )}

      <div className="mt-6 grid gap-6 lg:grid-cols-[minmax(0,1fr)_18rem]">
        <div>
          <div
            className="relative h-[340px] overflow-hidden rounded-[14px] border border-[var(--color-line)] sm:h-[460px]"
            style={{ background: 'var(--color-paper-2)' }}
          >
            {c.points === 0 ? (
              <div className="flex h-full items-center justify-center p-8 text-center text-[14px] text-[var(--color-dim)]">
                No staged points with shot data yet - the landscape fills in as matches are loaded.
              </div>
            ) : view === '3d' ? (
              <Canvas camera={{ position: [6.5, 6, 7.5], fov: 45 }} dpr={[1, 2]}>
                <ambientLight intensity={1.6} />
                <directionalLight position={[5, 10, 4]} intensity={1.4} />
                <Surface data={data} onCell={setCell} />
                <Dots data={data} hovered={hovered} onHover={setHovered} />
                <OrbitControls
                  enableDamping={!reduced}
                  dampingFactor={0.08}
                  autoRotate={autoRotate}
                  autoRotateSpeed={0.4}
                  maxPolarAngle={Math.PI / 2.05}
                  onStart={() => setSpinning(false)}
                />
              </Canvas>
            ) : (
              <Flat data={data} hovered={hovered} onHover={setHovered} onCell={setCell} />
            )}
          </div>
          <div className="mt-3 space-y-1 text-[12px] leading-relaxed text-[var(--color-dim)]">
            <p>
              <span className="eyebrow mr-2">Left-right</span>
              {axis(0)}
            </p>
            <p>
              <span className="eyebrow mr-2">{view === '3d' ? 'Front-back' : 'Down-up'}</span>
              {axis(1)}
            </p>
          </div>
          <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-2">
            {[
              ['Won', WIN],
              ['Lost', LOSS],
              ['Winner unknown', UNKNOWN],
            ].map(([name, colour]) => (
              <span key={name} className="eyebrow flex items-center gap-2">
                <span className="h-2 w-2 rounded-full" style={{ background: colour }} />
                {name}
              </span>
            ))}
            <span className="eyebrow">Faint dot: not confirmed · Washed-out ground: too few points nearby</span>
            {view === '3d' && !reduced && !spinning && (
              <button type="button" onClick={() => setSpinning(true)} className="btn btn-ghost btn-sm ml-auto">
                Resume spin
              </button>
            )}
          </div>
        </div>

        <aside className="panel p-4 text-[13px] leading-relaxed" aria-live="polite" data-testid="landscape-readout">
          {point ? (
            <div>
              <p className="eyebrow">{matchLabel(point.match)}</p>
              <p className="mt-1 text-[var(--color-ink)]">
                Set {point.set}, game {point.game}, point {point.point} · {point.serving ? 'on serve' : 'on return'}
              </p>
              <p className="mt-1" style={{ color: pointColour(point) }}>
                {statusWords(point)}
              </p>
              <ol className="num mt-3 space-y-0.5 text-[12px] text-[var(--color-ink-2)]">
                {point.shots.map((s, i) => (
                  <li key={i}>{s}</li>
                ))}
              </ol>
              <p className="mt-3 text-[var(--color-dim)]">
                {point.local.n_eff >= 8
                  ? `Points like this: won ${pct(point.local.rate)} (likely ${pct(point.local.low)}-${pct(point.local.high)}), about ${Math.round(point.local.n_eff)} nearby with a winner.`
                  : `Only about ${Math.round(point.local.n_eff)} points with a winner sit near this one - too few to say how points like it go.`}
              </p>
            </div>
          ) : spot ? (
            <div>
              <p className="eyebrow">This part of the landscape</p>
              <p className="mt-2 text-[var(--color-ink)]">
                {spot.certain
                  ? `Points around here were won about ${pct(spot.rate)} of the time (likely ${pct(spot.low)}-${pct(spot.high)}).`
                  : 'Too few points with a winner around here to say - shown flat and washed out.'}
              </p>
              <p className="num mt-2 text-[var(--color-dim)]">
                about {Math.round(spot.n)} points with a winner nearby (closer ones count more)
              </p>
            </div>
          ) : (
            <div className="text-[var(--color-dim)]">
              <p className="eyebrow">How to read it</p>
              <p className="mt-2">
                Each dot is one point. Points that played out alike sit close together. Ground rises where points like
                those were won more often than your average and dips where they were lost more often.
              </p>
              <p className="mt-2">
                {view === '3d' ? 'Drag to turn, scroll or pinch to zoom, and hover a dot or the ground.' : 'Hover or tab to a dot, or hover the ground.'}
              </p>
            </div>
          )}
        </aside>
      </div>

      <div className="mt-10 grid gap-8 lg:grid-cols-2">
        <PatternList title="Tends to go with winning" items={data.strongest} tone="var(--color-win)" />
        <PatternList title="Tends to go with losing" items={data.weakest} tone="var(--color-loss)" />
      </div>

      <details className="mt-8">
        <summary className="eyebrow cursor-pointer">Every region and pattern, with counts</summary>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full min-w-[32rem] text-left text-[13px]">
            <thead>
              <tr className="eyebrow">
                <th className="py-2 pr-4 font-normal">Group</th>
                <th className="py-2 pr-4 font-normal">Points</th>
                <th className="py-2 pr-4 font-normal">Won</th>
                <th className="py-2 font-normal">Reading</th>
              </tr>
            </thead>
            <tbody>
              {[...data.regions, ...data.patterns].map((p) => (
                <tr key={p.key} className="border-t border-[var(--color-line)] align-top">
                  <td className="py-2 pr-4">
                    {p.name}
                    {p.description.length > 1 && (
                      <span className="block text-[12px] text-[var(--color-dim)]">
                        {p.description.slice(1).join('; ')}
                      </span>
                    )}
                  </td>
                  <td className="num py-2 pr-4">{p.points}</td>
                  <td className="num py-2 pr-4">{rateText(p)}</td>
                  <td className="py-2 text-[var(--color-dim)]">{VERDICT_WORDS[p.verdict]}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>

      {data.notes.length > 0 && (
        <ul className="mt-6 space-y-1 text-[12px] text-[var(--color-dim)]">
          {data.notes.map((n, i) => (
            <li key={i}>{n}</li>
          ))}
        </ul>
      )}
      <p className="mt-6 max-w-[70ch] text-[13px] leading-relaxed text-[var(--color-dim)]" data-testid="landscape-disclaimer">
        {data.disclaimer} Ranges are 95% Wilson intervals; a pattern only &ldquo;stands out&rdquo; when its whole range
        sits above or below your average.
      </p>
      </div>
    </div>
  )
}
