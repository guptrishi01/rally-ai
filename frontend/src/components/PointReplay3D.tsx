import {
  Component,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ComponentRef,
  type ReactNode,
} from 'react'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { Html, Line, OrbitControls } from '@react-three/drei'
import { useReducedMotion } from 'motion/react'
import * as THREE from 'three'
import { api, ApiError, fetchFrame, type FrameImage } from '../api'
import type { PointReplay, ReplayProvenance, ReplayShot, ReplayValue } from '../types'
import Skeleton from './Skeleton'

/**
 * The 3D replay of one tracked point - shown only inside the review modal,
 * for the person deciding that point, never as a standalone viewer.
 *
 * Everything drawn is what the tracker staged (`tracking.point_replay`):
 * hitter positions, seen bounces, estimated landings with the fit's own
 * region (not a calibrated 95% region - each carries `region_note`, the
 * measured reason, shown beside the ellipse and the ± figure),
 * and - where the fit left a contact height and flight time - an
 * approximate arc, labelled so. Provenance follows the highlight overlays'
 * one rule: measured solid, interpolated dashed / "~", inferred broken /
 * "(inferred)", unknown grey "?" (said in words, never placed on the court).
 *
 * Phone width: the same scene, but with no orbit control - a finger drag
 * inside a scrolling modal would fight the scroll - and the top view by
 * default, which reads best at 390 px. Reduced motion: no playback, no
 * damping; stepping shot by shot still works.
 */

// Scene colours. The court is a dark hard court so the three marks read on
// it: you (light blue), the opponent (paper), the ball (spark).
const COURT = '#2f4a5e'
const APRON = '#3d5d74'
const LINE = '#f4f1ea'
const YOU = '#7cb8ff'
const OPPONENT = '#f4f1ea'
const BALL = '#eaff22'
const UNKNOWN = '#9a9a9a'
const NET = '#0b1533'

type View = 'camera' | 'top' | 'side'

/** Court metres (x right, y away, z up) -> scene (x right, y up, z toward the camera). */
function w(netY: number, x: number, y: number, z = 0): [number, number, number] {
  return [x, z, -(y - netY)]
}

/** Text with its provenance marked, as the highlight overlays write it. */
function styled(value: ReplayValue | null | undefined, unknown = '?'): string {
  if (!value || value.value === null || value.value === undefined || value.value === '') return unknown
  const body = String(value.value)
  if (value.guess) return `${body} (guess)`
  if (value.provenance === 'interpolated') return `~${body}`
  if (value.provenance === 'inferred') return `${body} (inferred)`
  if (value.provenance === 'user_entered') return `${body} (yours)`
  return body
}

function dash(provenance: ReplayProvenance | null) {
  if (provenance === 'interpolated') return { dashed: true, dashSize: 0.45, gapSize: 0.3 }
  if (provenance === 'inferred') return { dashed: true, dashSize: 0.16, gapSize: 0.32 }
  return { dashed: false }
}

/** A mark on the court styled by provenance: filled / ring / broken ring. */
function Mark({
  at,
  provenance,
  color,
  radius,
  opacity,
}: {
  at: [number, number, number]
  provenance: ReplayProvenance | null
  color: string
  radius: number
  opacity: number
}) {
  const props = { transparent: true, opacity, depthWrite: false, side: THREE.DoubleSide }
  const position: [number, number, number] = [at[0], at[1] + 0.02, at[2]]
  if (provenance === 'measured' || provenance === 'user_entered') {
    return (
      <group position={position} rotation={[-Math.PI / 2, 0, 0]}>
        <mesh>
          <circleGeometry args={[radius, 28]} />
          <meshBasicMaterial color={color} {...props} />
        </mesh>
        <mesh position={[0, 0, 0.001]}>
          <ringGeometry args={[radius, radius * 1.25, 28]} />
          <meshBasicMaterial color={NET} {...props} />
        </mesh>
      </group>
    )
  }
  if (provenance === 'interpolated') {
    return (
      <mesh position={position} rotation={[-Math.PI / 2, 0, 0]}>
        <ringGeometry args={[radius * 0.7, radius, 28]} />
        <meshBasicMaterial color={color} {...props} />
      </mesh>
    )
  }
  // Inferred (or untagged): a broken ring of six arcs.
  return (
    <group position={position} rotation={[-Math.PI / 2, 0, 0]}>
      {[0, 1, 2, 3, 4, 5].map((i) => (
        <mesh key={i}>
          <ringGeometry args={[radius * 0.7, radius, 8, 1, (i * Math.PI) / 3, Math.PI / 6]} />
          <meshBasicMaterial color={provenance ? color : UNKNOWN} {...props} />
        </mesh>
      ))}
    </group>
  )
}

function Tag({ at, children, dim }: { at: [number, number, number]; children: ReactNode; dim: boolean }) {
  return (
    <Html position={at} center zIndexRange={[20, 0]} style={{ pointerEvents: 'none' }}>
      <span
        className="num whitespace-nowrap rounded px-1 text-[10px]"
        style={{
          background: 'rgba(11,21,51,0.78)',
          color: '#f4f1ea',
          opacity: dim ? 0.35 : 1,
        }}
      >
        {children}
      </span>
    </Html>
  )
}

function Court({ replay }: { replay: PointReplay }) {
  const c = replay.court
  const n = c.net_y_m
  const lines = useMemo(() => {
    const d = c.doubles_width_m / 2
    const s = c.singles_width_m / 2
    const near = n - c.service_line_from_net_m
    const far = n + c.service_line_from_net_m
    const seg = (x1: number, y1: number, x2: number, y2: number) => [w(n, x1, y1, 0.01), w(n, x2, y2, 0.01)]
    return [
      ...seg(-d, 0, d, 0),
      ...seg(-d, c.length_m, d, c.length_m),
      ...seg(-d, 0, -d, c.length_m),
      ...seg(d, 0, d, c.length_m),
      ...seg(-s, 0, -s, c.length_m),
      ...seg(s, 0, s, c.length_m),
      ...seg(-s, near, s, near),
      ...seg(-s, far, s, far),
      ...seg(0, near, 0, far),
      ...seg(0, 0, 0, 0.15),
      ...seg(0, c.length_m, 0, c.length_m - 0.15),
    ]
  }, [c, n])
  // The net's top sags straight from the posts to the centre (as landing.py models it).
  const top = useMemo(() => {
    const out: [number, number, number][] = []
    for (let i = 0; i <= 20; i++) {
      const x = -c.net_post_x_m + (2 * c.net_post_x_m * i) / 20
      const share = Math.min(Math.abs(x) / c.net_post_x_m, 1)
      out.push(w(n, x, n, c.net_height_centre_m + (c.net_height_post_m - c.net_height_centre_m) * share))
    }
    return out
  }, [c, n])
  const netGeometry = useMemo(() => {
    const positions: number[] = []
    for (let i = 0; i < top.length - 1; i++) {
      const [x1, y1, z1] = top[i]
      const [x2, y2, z2] = top[i + 1]
      positions.push(x1, 0, z1, x2, 0, z2, x2, y2, z2, x1, 0, z1, x2, y2, z2, x1, y1, z1)
    }
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3))
    return g
  }, [top])
  useEffect(() => () => netGeometry.dispose(), [netGeometry])
  return (
    <group>
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.01, 0]}>
        <planeGeometry args={[c.doubles_width_m + 30, c.length_m + 30]} />
        <meshBasicMaterial color={APRON} />
      </mesh>
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.005, 0]}>
        <planeGeometry args={[c.doubles_width_m, c.length_m]} />
        <meshBasicMaterial color={COURT} />
      </mesh>
      <Line points={lines} segments color={LINE} lineWidth={1.4} />
      <mesh geometry={netGeometry}>
        <meshBasicMaterial color={NET} transparent opacity={0.35} side={THREE.DoubleSide} depthWrite={false} />
      </mesh>
      <Line points={top} color={LINE} lineWidth={2} />
      <Line points={[w(n, -c.net_post_x_m, n), top[0]]} color={NET} lineWidth={2} />
      <Line points={[w(n, c.net_post_x_m, n), top[top.length - 1]]} color={NET} lineWidth={2} />
    </group>
  )
}

/** Ellipse outline points for a landing's region (the fit's own, uncalibrated). */
function ellipsePoints(
  netY: number,
  centre: [number, number],
  axes: [number, number],
  angle: number,
): [number, number, number][] {
  const out: [number, number, number][] = []
  for (let i = 0; i <= 48; i++) {
    const t = (i / 48) * Math.PI * 2
    const ex = axes[0] * Math.cos(t)
    const ey = axes[1] * Math.sin(t)
    const x = centre[0] + ex * Math.cos(angle) - ey * Math.sin(angle)
    const y = centre[1] + ex * Math.sin(angle) + ey * Math.cos(angle)
    out.push(w(netY, x, y, 0.03))
  }
  return out
}

function isYou(replay: PointReplay, shot: ReplayShot): boolean | null {
  const who = shot.player?.value
  if (!who || !replay.host_name) return null
  return who === replay.host_name
}

function ShotMarks({
  replay,
  shot,
  selected,
  anySelected,
}: {
  replay: PointReplay
  shot: ReplayShot
  selected: boolean
  anySelected: boolean
}) {
  const n = replay.court.net_y_m
  const opacity = !anySelected || selected ? 1 : 0.25
  const you = isYou(replay, shot)
  const playerColor = you === null ? UNKNOWN : you ? YOU : OPPONENT
  const hit = shot.hit
  const landing = shot.landing
  return (
    <group>
      {hit && (
        <>
          <Mark
            at={w(n, hit.xy[0], hit.xy[1])}
            provenance={hit.guess ? 'inferred' : hit.provenance}
            color={playerColor}
            radius={0.38}
            opacity={opacity}
          />
          {shot.contact_height && (
            <>
              <Line
                points={[w(n, hit.xy[0], hit.xy[1]), w(n, hit.xy[0], hit.xy[1], shot.contact_height.value)]}
                color={playerColor}
                lineWidth={1.5}
                transparent
                opacity={opacity}
                {...dash('inferred')}
              />
              <mesh position={w(n, hit.xy[0], hit.xy[1], shot.contact_height.value)}>
                <sphereGeometry args={[0.07, 12, 12]} />
                <meshBasicMaterial color={BALL} transparent opacity={opacity} />
              </mesh>
            </>
          )}
          {selected && (
            <Tag at={w(n, hit.xy[0], hit.xy[1], 0.9)} dim={false}>
              {shot.part === 'folded_fault' ? 'fault ' : ''}#{shot.shot_number} {you === null ? 'hitter ?' : you ? 'you' : 'opponent'}
              {hit.provenance === 'interpolated' ? ' ~' : hit.provenance === 'inferred' || hit.guess ? ' (inferred)' : ''}
            </Tag>
          )}
        </>
      )}
      {shot.flight && (
        <Line
          points={shot.flight.points.map((p) => w(n, p[0], p[1], p[2]))}
          color={BALL}
          lineWidth={shot.flight.kind === 'approximate_arc' ? 2.2 : 1.6}
          transparent
          opacity={opacity * (shot.flight.kind === 'ground_line' ? 0.75 : 1)}
          {...dash(shot.flight.provenance)}
        />
      )}
      {shot.bounce && (
        <Mark
          at={w(n, shot.bounce.xy[0], shot.bounce.xy[1])}
          provenance={shot.bounce.provenance}
          color={BALL}
          radius={0.2}
          opacity={opacity}
        />
      )}
      {landing?.xy && (
        <>
          <Mark at={w(n, landing.xy[0], landing.xy[1])} provenance="inferred" color={BALL} radius={0.24} opacity={opacity} />
          {landing.ellipse_95 && (
            <Line
              points={ellipsePoints(n, landing.xy, landing.ellipse_95.semi_axes_m, landing.ellipse_95.angle_rad)}
              color={BALL}
              lineWidth={1.4}
              transparent
              opacity={opacity * 0.9}
              {...dash('inferred')}
            />
          )}
          {selected && (
            <Tag at={w(n, landing.xy[0], landing.xy[1], 0.5)} dim={false}>
              landing {landing.call.value ?? '?'} (inferred){landing.ellipse_95 ? " · ring: fit's own spread, uncalibrated" : ''}
            </Tag>
          )}
        </>
      )}
    </group>
  )
}

/** How long a shot plays for: until the next hit, within reason. */
function shotSeconds(shots: ReplayShot[], index: number): number {
  const shot = shots[index]
  const next = shots[index + 1]
  const t0 = shot.time?.value
  const t1 = next?.time?.value
  if (typeof t0 === 'number' && typeof t1 === 'number' && t1 > t0) return Math.min(Math.max(t1 - t0, 0.5), 3)
  return shot.landing?.flight_seconds ?? 1
}

/** The ball moving along the playing shot's drawn path (playback only). */
function Ball({
  replay,
  playing,
  index,
  onDone,
}: {
  replay: PointReplay
  playing: boolean
  index: number | null
  onDone: () => void
}) {
  const ref = useRef<THREE.Mesh>(null)
  const start = useRef<number | null>(null)
  const invalidate = useThree((s) => s.invalidate)
  const shot = index === null ? null : replay.shots[index]
  const path = shot?.flight?.points ?? null
  useEffect(() => {
    start.current = null
    invalidate()
  }, [index, playing, invalidate])
  useFrame((state) => {
    if (!playing || index === null) return
    if (start.current === null) start.current = state.clock.elapsedTime
    const seconds = shotSeconds(replay.shots, index)
    const share = Math.min((state.clock.elapsedTime - start.current) / seconds, 1)
    if (path && ref.current) {
      const f = share * (path.length - 1)
      const i = Math.min(Math.floor(f), path.length - 2)
      const k = f - i
      const a = path[i]
      const b = path[i + 1]
      ref.current.position.set(
        ...w(
          replay.court.net_y_m,
          a[0] + (b[0] - a[0]) * k,
          a[1] + (b[1] - a[1]) * k,
          a[2] + (b[2] - a[2]) * k + 0.06,
        ),
      )
    }
    if (share >= 1) {
      start.current = null
      onDone()
    } else {
      invalidate()
    }
  })
  if (!playing || !path) return null
  return (
    <mesh ref={ref} position={w(replay.court.net_y_m, path[0][0], path[0][1], path[0][2] + 0.06)}>
      <sphereGeometry args={[0.11, 16, 16]} />
      <meshBasicMaterial color={BALL} />
    </mesh>
  )
}

const VIEWS: Record<View, { position: [number, number, number]; target: [number, number, number] }> = {
  // Behind and above the near baseline, as the recording camera sees it.
  camera: { position: [0, 8.5, 25], target: [0, 0, -1.5] },
  top: { position: [0, 40, 0.01], target: [0, 0, 0] },
  side: { position: [24, 10, 0], target: [0, 0, 0] },
}

function CameraRig({ view, controls }: { view: View; controls: boolean }) {
  const camera = useThree((s) => s.camera)
  const invalidate = useThree((s) => s.invalidate)
  const orbit = useRef<ComponentRef<typeof OrbitControls>>(null)
  useEffect(() => {
    const v = VIEWS[view]
    camera.position.set(...v.position)
    camera.lookAt(...v.target)
    if (orbit.current) {
      orbit.current.target.set(...v.target)
      orbit.current.update()
    }
    invalidate()
  }, [view, camera, invalidate])
  if (!controls) return null
  return <OrbitControls ref={orbit} makeDefault enableDamping={false} maxPolarAngle={Math.PI / 2 - 0.05} />
}

class SceneBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false }
  static getDerivedStateFromError() {
    return { failed: true }
  }
  render() {
    if (this.state.failed)
      return (
        <p className="p-4 text-[13px] text-[var(--color-dim)]" data-testid="replay-no-webgl">
          The 3D view could not start in this browser. The shot details below are the same data.
        </p>
      )
    return this.props.children
  }
}

function useMedia(query: string): boolean {
  const [on, setOn] = useState(() => (typeof window === 'undefined' ? false : window.matchMedia(query).matches))
  useEffect(() => {
    const m = window.matchMedia(query)
    const change = () => setOn(m.matches)
    m.addEventListener('change', change)
    return () => m.removeEventListener('change', change)
  }, [query])
  return on
}

function Swatch({ style }: { style: ReplayProvenance | 'unknown' }) {
  const color = style === 'unknown' ? UNKNOWN : 'var(--color-ink)'
  return (
    <svg width="44" height="14" viewBox="0 0 44 14" aria-hidden className="shrink-0">
      {style === 'measured' || style === 'user_entered' ? (
        <>
          <line x1="0" y1="7" x2="28" y2="7" stroke={color} strokeWidth="2" />
          <circle cx="36" cy="7" r="5" fill={style === 'user_entered' ? 'var(--color-accent)' : color} />
        </>
      ) : style === 'interpolated' ? (
        <>
          <line x1="0" y1="7" x2="28" y2="7" stroke={color} strokeWidth="2" strokeDasharray="6 4" />
          <circle cx="36" cy="7" r="4.5" fill="none" stroke={color} strokeWidth="2" />
        </>
      ) : style === 'inferred' ? (
        <>
          <line x1="0" y1="7" x2="28" y2="7" stroke={color} strokeWidth="2" strokeDasharray="2 5" />
          <circle cx="36" cy="7" r="4.5" fill="none" stroke={color} strokeWidth="2" strokeDasharray="2.4 2.4" />
        </>
      ) : (
        <>
          <circle cx="36" cy="7" r="4.5" fill="none" stroke={color} strokeWidth="1.5" />
          <text x="33.5" y="10" fontSize="8" fill={color}>
            ?
          </text>
        </>
      )}
    </svg>
  )
}

function ShotCard({ replay, shot }: { replay: PointReplay; shot: ReplayShot }) {
  const you = isYou(replay, shot)
  const where = shot.bounce
    ? `bounce seen at (${shot.bounce.xy[0].toFixed(1)}, ${shot.bounce.xy[1].toFixed(1)}) m${
        shot.bounce.provenance === 'interpolated' ? ' ~' : shot.bounce.provenance === 'inferred' ? ' (inferred)' : ''
      }`
    : shot.landing?.xy
      ? `landing estimated at (${shot.landing.xy[0].toFixed(1)}, ${shot.landing.xy[1].toFixed(1)}) m (inferred)` +
        (shot.landing.sigma_m
          ? `, fit's own spread ±${shot.landing.sigma_m[0].toFixed(1)} × ${shot.landing.sigma_m[1].toFixed(1)} m (not calibrated)`
          : '') +
        ` - call ${shot.landing.call.value ?? '?'}${shot.landing.call.wide ? ' (clear of the line)' : ''}`
      : `landing ? - ${shot.landing?.reason ?? 'not seen, and not estimated'}`
  const caveat = !shot.bounce && shot.landing?.xy ? shot.landing.region_note : null
  const t = shot.time?.value
  return (
    <div className="panel-sunk mt-3 p-3 text-[13px] leading-relaxed" data-testid="replay-shot-card">
      <p className="num">
        {shot.part === 'folded_fault' ? 'Folded first-serve fault · ' : ''}Shot {shot.shot_number}
        {typeof t === 'number' ? ` · ${styled({ ...shot.time!, value: `${t.toFixed(2)} s` })}` : ' · time ?'}
        {shot.time_uncertainty ? ` ±${shot.time_uncertainty.toFixed(2)} s` : ''}
      </p>
      <p className="mt-1">
        <strong>{styled(shot.player, 'hitter ?')}</strong>
        {you === null ? '' : you ? ' (you)' : ' (opponent)'} · {styled(shot.shot_type)?.replace(/_/g, ' ')} ·{' '}
        {shot.stroke?.value === 'Unclear' ? 'stroke ?' : styled(shot.stroke, 'stroke ?')} · result{' '}
        {styled(shot.result, '? (landing unseen)')}
      </p>
      <p className="mt-1 text-[var(--color-dim)]">
        Hitter stood at{' '}
        {shot.hit
          ? `(${shot.hit.xy[0].toFixed(1)}, ${shot.hit.xy[1].toFixed(1)}) m${
              shot.hit.provenance === 'interpolated' ? ' ~' : shot.hit.provenance === 'inferred' || shot.hit.guess ? ' (inferred)' : ''
            }`
          : '?'}
        {shot.contact_height ? `; contact height ${shot.contact_height.value.toFixed(2)} m (inferred, from the flight fit)` : ''}
        . {where}.
      </p>
      {caveat && (
        <p className="mt-1 text-[12px] text-[var(--color-dim)]" data-testid="replay-region-note">
          <span className="eyebrow" style={{ color: 'var(--color-accent)' }}>
            Landing region - uncalibrated
          </span>{' '}
          {caveat}
        </p>
      )}
      {shot.flight && <p className="mt-1 text-[12px] text-[var(--color-faint)]">Path: {shot.flight.note}.</p>}
      {shot.status !== 'tracker' && (
        <p className="eyebrow mt-1" style={{ color: 'var(--color-accent)' }}>
          {shot.status === 'added' ? 'added by a reviewer - no position tracked' : `corrected: ${shot.corrected.join(', ')}`}
        </p>
      )}
      {shot.notes.length > 0 && (
        <ul className="mt-1 list-disc pl-5 text-[12px] text-[var(--color-dim)]">
          {shot.notes.map((note) => (
            <li key={note}>{note}</li>
          ))}
        </ul>
      )}
    </div>
  )
}

export interface PointReplay3DProps {
  jsonFilename: string
  sourcePointNumber: number
  /** Changes when the point's shots are corrected, so the replay re-reads them. */
  version?: number
}

export default function PointReplay3D({ jsonFilename, sourcePointNumber, version = 0 }: PointReplay3DProps) {
  const reduced = useReducedMotion() ?? false
  const narrow = useMedia('(max-width: 639px)')
  const fine = useMedia('(pointer: fine)')
  const [replay, setReplay] = useState<PointReplay | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)
  const [index, setIndex] = useState<number | null>(null)
  const [playing, setPlaying] = useState(false)
  const [view, setView] = useState<View>(narrow ? 'top' : 'camera')
  const [footageOn, setFootageOn] = useState(false)
  const [frame, setFrame] = useState<FrameImage | null>(null)
  const [frameError, setFrameError] = useState<string | null>(null)
  const [frameStep, setFrameStep] = useState(0)
  // Another point (or a corrected one): drop the old replay while it loads.
  const [shownPoint, setShownPoint] = useState({ jsonFilename, sourcePointNumber, version })
  if (
    jsonFilename !== shownPoint.jsonFilename ||
    sourcePointNumber !== shownPoint.sourcePointNumber ||
    version !== shownPoint.version
  ) {
    setShownPoint({ jsonFilename, sourcePointNumber, version })
    setReplay(null)
    setError(null)
  }

  useEffect(() => {
    let live = true
    api
      .pointReplay(jsonFilename, sourcePointNumber)
      .then((body) => {
        if (!live) return
        setReplay(body)
        setIndex(body.shots.length ? 0 : null)
      })
      .catch((err) => live && setError(err instanceof ApiError ? err.message : 'Could not load the replay.'))
    return () => {
      live = false
    }
  }, [jsonFilename, sourcePointNumber, version, attempt])

  const shots = useMemo(() => replay?.shots ?? [], [replay])
  const shot = index === null ? null : shots[index] ?? null
  const shotTime = typeof shot?.time?.value === 'number' ? shot.time.value : null

  // The footage, synced: while it is open, the frame follows the chosen shot.
  // A new frame request clears the last one's error.
  const [frameRequest, setFrameRequest] = useState({ footageOn, shotTime, frameStep, jsonFilename })
  if (
    footageOn !== frameRequest.footageOn ||
    !Object.is(shotTime, frameRequest.shotTime) ||
    frameStep !== frameRequest.frameStep ||
    jsonFilename !== frameRequest.jsonFilename
  ) {
    setFrameRequest({ footageOn, shotTime, frameStep, jsonFilename })
    if (footageOn && shotTime !== null) setFrameError(null)
  }
  useEffect(() => {
    if (!footageOn || shotTime === null) return
    let live = true
    fetchFrame(jsonFilename, shotTime, frameStep, 960)
      .then((next) => {
        if (!live) {
          URL.revokeObjectURL(next.url)
          return
        }
        setFrame((old) => {
          if (old) URL.revokeObjectURL(old.url)
          return next
        })
      })
      .catch((err) => live && setFrameError(err instanceof Error ? err.message : 'Could not show the frame.'))
    return () => {
      live = false
    }
  }, [footageOn, shotTime, frameStep, jsonFilename])
  useEffect(
    () => () =>
      setFrame((old) => {
        if (old) URL.revokeObjectURL(old.url)
        return null
      }),
    [],
  )

  const select = useCallback((next: number | null) => {
    setIndex(next)
    setFrameStep(0)
  }, [])
  const advance = useCallback(() => {
    setIndex((i) => {
      if (i === null || i >= shots.length - 1) {
        setPlaying(false)
        return i
      }
      return i + 1
    })
    setFrameStep(0)
  }, [shots.length])

  if (error)
    return (
      <div className="mt-3">
        <p className="text-[13px] text-[var(--color-dim)]" data-testid="replay-error">
          No replay for this point: {error}
        </p>
        <button
          type="button"
          className="btn btn-ghost btn-sm mt-2"
          data-testid="replay-retry"
          onClick={() => {
            setError(null)
            setAttempt((n) => n + 1)
          }}
        >
          Try again
        </button>
      </div>
    )
  if (!replay) return <Skeleton className="mt-3 h-[280px] w-full" />

  const precision = replay.precision
  return (
    <div className="mt-3" data-testid="point-replay">
      <p className="text-[13px] leading-relaxed text-[var(--color-dim)]" data-testid="replay-statement">
        {replay.summary.statement}
      </p>
      {precision?.far_depth_m_per_px != null && (
        <p className="mt-1 text-[12px] text-[var(--color-faint)]">
          At the far baseline one pixel covers {precision.far_depth_m_per_px.toFixed(2)} m of depth
          {precision.near_depth_m_per_px != null ? ` (near: ${precision.near_depth_m_per_px.toFixed(3)} m)` : ''}, so
          far-end positions are coarse
          {precision.far_baseline_found === false ? ', and the far baseline was extrapolated, not seen' : ''}.
        </p>
      )}

      <div
        className="mt-3 overflow-hidden rounded border border-[var(--color-line)]"
        style={{ height: narrow ? 300 : 380, background: APRON }}
        data-testid="replay-canvas"
      >
        <SceneBoundary>
          <Canvas
            frameloop="demand"
            dpr={[1, 2]}
            camera={{ position: VIEWS[view].position, fov: 42 }}
            aria-label="3D court with this point's shots"
          >
            <CameraRig view={view} controls={fine && !narrow} />
            <Court replay={replay} />
            {shots.map((s, i) => (
              <ShotMarks key={s.key} replay={replay} shot={s} selected={i === index} anySelected={index !== null} />
            ))}
            <Ball replay={replay} playing={playing} index={index} onDone={advance} />
          </Canvas>
        </SceneBoundary>
      </div>

      <div className="mt-3 flex flex-wrap items-center gap-2">
        <button className="btn btn-ghost btn-sm" disabled={!shots.length || index === 0} onClick={() => select(index === null ? 0 : Math.max(0, index - 1))} data-testid="replay-prev">
          Previous shot
        </button>
        <button
          className="btn btn-ghost btn-sm"
          disabled={!shots.length || index === shots.length - 1}
          onClick={() => select(index === null ? 0 : Math.min(shots.length - 1, index + 1))}
          data-testid="replay-next"
        >
          Next shot
        </button>
        {!reduced && shots.length > 0 && (
          <button
            className="btn btn-ghost btn-sm"
            onClick={() => {
              if (playing) return setPlaying(false)
              if (index === null || index === shots.length - 1) select(0)
              setPlaying(true)
            }}
            data-testid="replay-play"
          >
            {playing ? 'Stop' : 'Play the point'}
          </button>
        )}
        <button className="btn btn-ghost btn-sm" onClick={() => select(null)} disabled={index === null}>
          All shots
        </button>
        <span className="eyebrow ml-auto">View</span>
        {(['camera', 'top', 'side'] as View[]).map((v) => (
          <button
            key={v}
            className="btn btn-ghost btn-sm"
            aria-pressed={view === v}
            style={view === v ? { color: 'var(--color-accent)', borderColor: 'var(--color-accent)' } : undefined}
            onClick={() => setView(v)}
          >
            {v === 'camera' ? "Camera's" : v === 'top' ? 'Top' : 'Side'}
          </button>
        ))}
      </div>

      {shots.length > 0 && (
        <label className="mt-3 block">
          <span className="field-label">
            Shot {index === null ? '-' : index + 1} of {shots.length}
          </span>
          <input
            type="range"
            min={0}
            max={shots.length - 1}
            step={1}
            value={index ?? 0}
            onChange={(e) => select(Number(e.target.value))}
            className="w-full"
            aria-label="Step through the point's shots"
            data-testid="replay-scrubber"
          />
        </label>
      )}

      {shot ? (
        <ShotCard replay={replay} shot={shot} />
      ) : (
        <p className="mt-3 text-[13px] text-[var(--color-dim)]">
          {shots.length ? 'Every shot is drawn. Pick one to read it.' : 'The tracker staged no shots for this point.'}
        </p>
      )}

      {shot && (
        <div className="mt-3">
          <button
            className="btn btn-ghost btn-sm"
            disabled={shotTime === null}
            onClick={() => setFootageOn((on) => !on)}
            data-testid="replay-footage-toggle"
          >
            {footageOn ? 'Hide the footage' : 'Show this shot in the footage'}
          </button>
          {footageOn && (
            <div className="mt-2" data-testid="replay-footage">
              {frameError ? (
                <p className="text-[13px] text-[var(--color-dim)]">Footage can&rsquo;t be shown: {frameError}</p>
              ) : frame ? (
                <>
                  <img src={frame.url} alt={`Frame at ${frame.pts.toFixed(3)} seconds`} className="w-full max-w-full rounded" />
                  <div className="mt-1 flex flex-wrap items-center gap-2 text-[12px] text-[var(--color-dim)]">
                    <span className="num">
                      {frame.pts.toFixed(3)} s · frame {frame.index}
                      {frame.exact ? '' : ' (approx.)'}
                    </span>
                    <button className="btn btn-ghost btn-sm" onClick={() => setFrameStep((s) => s - 1)}>
                      Frame back
                    </button>
                    <button className="btn btn-ghost btn-sm" onClick={() => setFrameStep((s) => s + 1)}>
                      Frame on
                    </button>
                  </div>
                </>
              ) : (
                <Skeleton className="h-[160px] w-full" />
              )}
            </div>
          )}
        </div>
      )}

      {replay.removed.length > 0 && (
        <p className="mt-3 text-[12px] text-[var(--color-dim)]">
          {replay.removed.length} shot{replay.removed.length === 1 ? '' : 's'} removed by a reviewer {replay.removed.length === 1 ? 'is' : 'are'} not drawn.
        </p>
      )}

      <div className="mt-4 border-t border-[var(--color-line)] pt-3" data-testid="replay-legend">
        <p className="eyebrow">How each mark is known</p>
        <ul className="mt-2 grid gap-1 text-[12px] text-[var(--color-dim)] sm:grid-cols-2">
          {replay.legend.map((item) => (
            <li key={item.style} className="flex items-center gap-2">
              <Swatch style={item.style} />
              <span>{item.text}</span>
            </li>
          ))}
        </ul>
        <p className="mt-2 text-[12px] text-[var(--color-faint)]">
          Colours: <span style={{ color: '#2f6fb8' }}>light blue</span> is you,{' '}
          <span>pale</span> your opponent, yellow the ball. Court positions are the tracker&rsquo;s, in metres from
          the near baseline&rsquo;s centre mark (the camera&rsquo;s end). Nothing here decides the point - you do.
        </p>
      </div>
    </div>
  )
}
