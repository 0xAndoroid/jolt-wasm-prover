import { useLayoutEffect, useRef } from 'react'
import type { ReactNode } from 'react'

// Eases to the height of its content. A new width sets the height at once.
export function EaseHeight({ children }: { children: ReactNode }) {
  const inner = useRef<HTMLDivElement>(null)

  useLayoutEffect(() => {
    const content = inner.current
    const box = content?.parentElement
    if (!content || !box) return () => {}
    let width: number | undefined
    const observer = new ResizeObserver(([entry]) => {
      const size = entry?.borderBoxSize[0]
      if (!size) return
      box.toggleAttribute('data-easing', size.inlineSize === width)
      box.style.height = `${size.blockSize}px`
      width = size.inlineSize
    })
    observer.observe(content)
    return () => { observer.disconnect() }
  }, [])

  return (
    <div className="ease">
      <div ref={inner}>{children}</div>
    </div>
  )
}
