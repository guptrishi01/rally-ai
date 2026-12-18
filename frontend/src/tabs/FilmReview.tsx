import { useEffect, useRef, useState } from 'react'
import { motion } from 'motion/react'
import { api } from '../api'
import type { MatchStats } from '../types'
import Skeleton from '../components/Skeleton'
import LoadFailure from '../components/LoadFailure'
import Reveal from '../components/Reveal'
import HighlightsPanel from '../components/HighlightsPanel'

interface MatchWithVideos {
  match: MatchStats
  videos: string[]
}

/** A finalized match with nothing to play, and the server's sentence why. */
interface MatchWithoutVideo {
  match: MatchStats
  reason: string
}

/**
 * Matches with no footage to show, each with the server's own reason - a
 * tracked match whose recording has moved says so, rather than vanishing
 * from the tab.
 */
function NoFootage({ entries }: { entries: MatchWithoutVideo[] }) {
  if (entries.length === 0) return null
  return (
    <div className="mt-12 border-t border-[var(--color-line)] pt-6">
      <span className="eyebrow">No footage to play</span>
      <ul className="mt-4 space-y-3" data-testid="no-footage">
        {entries.map(({ match, reason }) => (
          <li key={match.match_id} className="text-[14px]">
            <span className="h3">{match.opponent}</span>{' '}
            <span className="num text-[12px] text-[var(--color-dim)]">{match.date}</span>
            <p className="mt-1 text-[var(--color-dim)]">{reason}</p>
          </li>
        ))}
      </ul>
    </div>
  )
}

/**
 * One clip. Plays a silent preview on hover and stops (rewinding to the
 * poster frame) on leave, so a wall of stills becomes scannable without
 * anyone having to click into four matches to find the right one. Clicking
 * hands control back to the native player.
 */
function ClipCard({ match, videos, index }: MatchWithVideos & { index: number }) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const [controls, setControls] = useState(false)
  const won = match.result === 'W'

  function preview() {
    const el = videoRef.current
    if (!el || controls) return
    el.muted = true
    void el.play().catch(() => {})
  }

  function stop() {
    const el = videoRef.current
    if (!el || controls) return
    el.pause()
    el.currentTime = 0
  }

  return (
    <Reveal delay={index * 0.05}>
      <motion.div
        className="group overflow-hidden rounded-[14px] border border-[var(--color-line)] bg-[var(--color-paper-3)]"
        whileHover={{ y: -4 }}
        transition={{ type: 'spring', stiffness: 300, damping: 26 }}
        onMouseEnter={preview}
        onMouseLeave={stop}
      >
        <div className="relative aspect-video bg-[var(--color-ink)]">
          <video
            ref={videoRef}
            src={videos[0]}
            preload="metadata"
            playsInline
            controls={controls}
            onClick={() => setControls(true)}
            className="h-full w-full object-cover"
          />
          {!controls && (
            <span className="eyebrow pointer-events-none absolute bottom-3 left-3 rounded-full bg-[var(--color-paper)] px-3 py-1 opacity-0 transition-opacity duration-300 group-hover:opacity-100">
              Click for controls
            </span>
          )}
        </div>
        <div className="flex items-baseline justify-between gap-3 p-5">
          <div>
            <p className="h3">{match.opponent}</p>
            <p className="num mt-1 text-[12px] text-[var(--color-dim)]">
              {match.date}
              {videos.length > 1 && ` · ${videos.length} clips`}
            </p>
          </div>
          <span
            className="eyebrow shrink-0"
            style={{ color: won ? 'var(--color-win)' : 'var(--color-loss)' }}
          >
            {won ? 'Won' : 'Lost'}
          </span>
        </div>
        <HighlightsPanel matchId={match.match_id} />
      </motion.div>
    </Reveal>
  )
}

export default function FilmReview() {
  const [entries, setEntries] = useState<MatchWithVideos[] | null>(null)
  const [missing, setMissing] = useState<MatchWithoutVideo[]>([])
  const [loadError, setLoadError] = useState<unknown>(null)
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    let cancelled = false
    async function load() {
      const matches = await api.matches()
      // Independent per-match media lookups - fetched together rather than
      // one at a time so this tab doesn't get slower as match count grows.
      const withVideos = await Promise.all(
        matches.map(async (match) => ({ match, ...(await api.media(match.match_id)) })),
      )
      withVideos.sort(
        (a, b) => b.match.date.localeCompare(a.match.date) || b.match.match_id - a.match.match_id,
      )
      if (!cancelled) {
        setEntries(
          withVideos
            .filter((e) => e.videos.length > 0)
            .map(({ match, videos }) => ({ match, videos })),
        )
        setMissing(
          withVideos
            .filter((e) => e.videos.length === 0)
            .map(({ match, reason }) => ({
              match,
              reason: reason ?? 'No video was uploaded with this match.',
            })),
        )
      }
    }
    load().catch((err: unknown) => {
      if (!cancelled) setLoadError(err)
    })
    return () => {
      cancelled = true
    }
  }, [attempt])

  if (entries === null && loadError !== null) {
    return (
      <LoadFailure
        what="your footage"
        error={loadError}
        onRetry={() => {
          setLoadError(null)
          setAttempt((n) => n + 1)
        }}
      />
    )
  }
  if (entries === null) {
    return (
      <div className="grid gap-6 sm:grid-cols-2 lg:grid-cols-3">
        {Array.from({ length: 3 }).map((_, i) => (
          <Skeleton key={i} className="h-64" />
        ))}
      </div>
    )
  }

  if (entries.length === 0) {
    return (
      <div className="border-y border-[var(--color-line)] py-14 text-center">
        <p className="h2">No footage yet.</p>
        <p className="lede mx-auto mt-4 text-center">
          Add video alongside the export next time you stage a match, and the clips will collect
          here.
        </p>
        <div className="text-left">
          <NoFootage entries={missing} />
        </div>
      </div>
    )
  }

  return (
    <div>
      <div className="flex items-baseline justify-between border-t border-[var(--color-line)] pt-6">
        <span className="eyebrow">The tape</span>
        <span className="eyebrow num">{entries.length} matches</span>
      </div>
      <div className="mt-8 grid gap-6 sm:grid-cols-2 lg:grid-cols-3">
        {entries.map((entry, i) => (
          <ClipCard key={entry.match.match_id} {...entry} index={i} />
        ))}
      </div>
      <NoFootage entries={missing} />
    </div>
  )
}
