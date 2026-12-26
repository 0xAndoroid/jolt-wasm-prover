import { useLayoutEffect, useRef } from 'react'
import type { KeyboardEvent } from 'react'

interface Option<T extends string> {
  value: T
  label: string
  unavailable?: boolean
  running?: boolean
}

const KEY_STEPS: Record<string, (i: number, n: number) => number> = {
  ArrowLeft: (i, n) => (i + n - 1) % n,
  ArrowRight: (i, n) => (i + 1) % n,
  Home: () => 0,
  End: (_, n) => n - 1,
}

export function Segmented<T extends string>({
  label,
  options,
  value,
  onChange,
  panel,
}: {
  label: string
  options: Option<T>[]
  value: T | null
  onChange: (value: T) => void
  // Set for tabs: the panel they switch. Otherwise the segments are toggles.
  panel?: { id: string; tabId: (value: T) => string }
}) {
  const track = useRef<HTMLDivElement>(null)
  const thumb = useRef<HTMLSpanElement>(null)
  const placed = useRef(-1)
  const isTablist = panel !== undefined
  const selected = options.findIndex((o) => o.value === value)

  useLayoutEffect(() => {
    const trackEl = track.current
    const thumbEl = thumb.current
    const segment = trackEl?.querySelectorAll('button')[selected]
    if (!trackEl || !thumbEl || !segment) return () => {}
    // The leading edge moves first, so the thumb stretches on its way. Its
    // first place and a resize are set at once.
    const place = (from: number) => {
      thumbEl.dataset['move'] = from === -1 || from === selected ? 'none' : from < selected ? 'forward' : 'back'
      thumbEl.style.left = `${segment.offsetLeft}px`
      thumbEl.style.right = `${trackEl.clientWidth - segment.offsetLeft - segment.offsetWidth}px`
    }
    if (isTablist && placed.current !== -1 && trackEl.contains(document.activeElement)) {
      segment.focus({ preventScroll: true })
    }
    place(placed.current)
    placed.current = selected
    let box = `${trackEl.clientWidth}:${segment.offsetLeft}:${segment.offsetWidth}`
    const observer = new ResizeObserver(() => {
      const next = `${trackEl.clientWidth}:${segment.offsetLeft}:${segment.offsetWidth}`
      if (next === box) return
      box = next
      place(selected)
    })
    observer.observe(trackEl)
    for (const btn of trackEl.querySelectorAll('button')) observer.observe(btn)
    return () => { observer.disconnect() }
  }, [isTablist, selected])

  const moveFocus = (e: KeyboardEvent) => {
    if (e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return
    const next = KEY_STEPS[e.key]?.(selected, options.length)
    const option = next === undefined ? undefined : options[next]
    if (next === undefined || !option) return
    e.preventDefault()
    track.current?.querySelectorAll('button')[next]?.focus()
    onChange(option.value)
  }

  return (
    <div ref={track} className="segmented" role={isTablist ? 'tablist' : 'group'} aria-label={label}>
      <span ref={thumb} className="thumb" hidden={selected === -1} />
      {options.map((o) => {
        const on = o.value === value
        return (
          <button
            key={o.value}
            type="button"
            aria-disabled={o.unavailable ?? false}
            onClick={() => { if (!o.unavailable && !on) onChange(o.value) }}
            {...(panel
              ? {
                  'role': 'tab',
                  'id': panel.tabId(o.value),
                  'aria-selected': on,
                  'aria-controls': panel.id,
                  'tabIndex': on ? 0 : -1,
                  'onKeyDown': moveFocus,
                }
              : { 'aria-pressed': on })}
          >
            {o.label}
            {o.running && <span className="dot" data-tone="running" />}
          </button>
        )
      })}
    </div>
  )
}
