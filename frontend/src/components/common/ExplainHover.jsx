import React, { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Info, Pin, X, Calculator, SlidersHorizontal, ListChecks } from 'lucide-react';

const OPEN_DELAY_MS = 160;
const CLOSE_DELAY_MS = 120;
const EXIT_ANIM_MS = 200;

/**
 * Compact, silky-smooth, zero-flicker Hover / Focus / Click-to-Pin Explanation Card.
 * - Compact ~300px popover with dense 2-column parameter chips so it never dominates the screen
 * - `pointer-events-none` while unpinned so cursor movement never catches the popover edge
 * - GPU-composited opacity + translate3d + scale transition (zero layout jump)
 */
export function ExplainHover({ explain, children, className = '', showBadge = true }) {
  const triggerRef = useRef(null);
  const popoverRef = useRef(null);
  const openTimerRef = useRef(null);
  const closeTimerRef = useRef(null);
  const unmountTimerRef = useRef(null);

  const [hovered, setHovered] = useState(false);
  const [pinned, setPinned] = useState(false);
  const [mounted, setMounted] = useState(false);
  const [visible, setVisible] = useState(false);
  const [layout, setLayout] = useState({
    top: 0,
    left: 0,
    width: 304,
    arrowLeft: 152,
    side: 'bottom',
  });

  const isOpen = Boolean(explain) && (hovered || pinned);

  useEffect(() => {
    return () => {
      if (openTimerRef.current) clearTimeout(openTimerRef.current);
      if (closeTimerRef.current) clearTimeout(closeTimerRef.current);
      if (unmountTimerRef.current) clearTimeout(unmountTimerRef.current);
    };
  }, []);

  useEffect(() => {
    if (isOpen) {
      if (unmountTimerRef.current) {
        clearTimeout(unmountTimerRef.current);
        unmountTimerRef.current = null;
      }
      setMounted(true);
      const raf = requestAnimationFrame(() => {
        requestAnimationFrame(() => setVisible(true));
      });
      return () => cancelAnimationFrame(raf);
    }

    setVisible(false);
    unmountTimerRef.current = setTimeout(() => {
      setMounted(false);
    }, EXIT_ANIM_MS);
    return undefined;
  }, [isOpen]);

  const computeLayout = () => {
    if (!triggerRef.current) return;
    const tRect = triggerRef.current.getBoundingClientRect();
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const popW = Math.min(312, Math.max(264, vw - 24));
    const measuredH = popoverRef.current ? popoverRef.current.getBoundingClientRect().height : 220;
    const gap = 8;

    const triggerCenterX = tRect.left + tRect.width / 2;
    let left = triggerCenterX - popW / 2;
    left = Math.max(12, Math.min(vw - popW - 12, left));
    const arrowLeft = Math.max(20, Math.min(popW - 20, triggerCenterX - left));

    let side = 'bottom';
    let top = tRect.bottom + gap;
    if (top + measuredH > vh - 10 && tRect.top - measuredH - gap > 10) {
      side = 'top';
      top = tRect.top - measuredH - gap;
    } else if (top + measuredH > vh - 10) {
      top = Math.max(10, vh - measuredH - 10);
    }

    setLayout({ top, left, width: popW, arrowLeft, side });
  };

  useLayoutEffect(() => {
    if (mounted) computeLayout();
  }, [mounted, explain?.title, explain?.result]);

  useEffect(() => {
    if (!mounted) return undefined;
    const onViewportChange = () => computeLayout();
    const onDocClick = (e) => {
      if (
        pinned &&
        triggerRef.current &&
        !triggerRef.current.contains(e.target) &&
        popoverRef.current &&
        !popoverRef.current.contains(e.target)
      ) {
        setPinned(false);
      }
    };
    const onKeyDown = (e) => {
      if (e.key === 'Escape') {
        setPinned(false);
        setHovered(false);
      }
    };
    window.addEventListener('scroll', onViewportChange, true);
    window.addEventListener('resize', onViewportChange);
    document.addEventListener('mousedown', onDocClick);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('scroll', onViewportChange, true);
      window.removeEventListener('resize', onViewportChange);
      document.removeEventListener('mousedown', onDocClick);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [mounted, pinned]);

  if (!explain) {
    return <div className={className}>{children}</div>;
  }

  const handleEnter = () => {
    if (closeTimerRef.current) {
      clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
    if (hovered || pinned) return;
    if (openTimerRef.current) clearTimeout(openTimerRef.current);
    openTimerRef.current = setTimeout(() => {
      setHovered(true);
    }, OPEN_DELAY_MS);
  };

  const handleLeave = () => {
    if (openTimerRef.current) {
      clearTimeout(openTimerRef.current);
      openTimerRef.current = null;
    }
    if (closeTimerRef.current) clearTimeout(closeTimerRef.current);
    closeTimerRef.current = setTimeout(() => {
      setHovered(false);
    }, CLOSE_DELAY_MS);
  };

  const isLight =
    typeof document !== 'undefined' && document.documentElement.classList.contains('light');

  const slideOffset = layout.side === 'bottom' ? -4 : 4;
  const transformStyle = visible
    ? 'translate3d(0, 0, 0) scale(1)'
    : `translate3d(0, ${slideOffset}px, 0) scale(0.97)`;

  return (
    <div
      ref={triggerRef}
      className={`relative group/explain cursor-pointer ${className}`}
      onMouseEnter={handleEnter}
      onMouseLeave={handleLeave}
      onFocus={() => {
        if (openTimerRef.current) clearTimeout(openTimerRef.current);
        setHovered(true);
      }}
      onBlur={handleLeave}
      onClick={(e) => {
        if (e.target.closest('button, a, input, select, textarea, label')) return;
        if (openTimerRef.current) clearTimeout(openTimerRef.current);
        setPinned((p) => !p);
      }}
    >
      {children}

      {showBadge && (
        <button
          type="button"
          onClick={(e) => {
            e.stopPropagation();
            if (openTimerRef.current) clearTimeout(openTimerRef.current);
            setPinned((p) => !p);
          }}
          aria-label={`Explain ${explain.title}`}
          aria-expanded={isOpen}
          className={`absolute top-2.5 right-2.5 inline-flex h-6 w-6 items-center justify-center rounded-full transition-all duration-200 focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 ${
            isOpen
              ? 'bg-blue-600 text-white shadow-sm shadow-blue-500/30 scale-105'
              : isLight
              ? 'bg-slate-100 text-slate-500 ring-1 ring-slate-200/80 group-hover/explain:bg-blue-50 group-hover/explain:text-blue-600 group-hover/explain:ring-blue-200'
              : 'bg-slate-800/80 text-slate-400 ring-1 ring-slate-700/70 group-hover/explain:bg-blue-500/20 group-hover/explain:text-blue-300 group-hover/explain:ring-blue-500/40'
          }`}
        >
          <Info className="h-3.5 w-3.5" />
        </button>
      )}

      {mounted &&
        createPortal(
          <div
            ref={popoverRef}
            onMouseEnter={pinned ? handleEnter : undefined}
            onMouseLeave={pinned ? handleLeave : undefined}
            role="tooltip"
            style={{
              top: `${layout.top}px`,
              left: `${layout.left}px`,
              width: `${layout.width}px`,
              opacity: visible ? 1 : 0,
              transform: transformStyle,
              transformOrigin: `${layout.arrowLeft}px ${layout.side === 'bottom' ? 'top' : 'bottom'}`,
              transition:
                'opacity 200ms cubic-bezier(0.22, 1, 0.36, 1), transform 220ms cubic-bezier(0.22, 1, 0.36, 1)',
              willChange: 'opacity, transform',
            }}
            className={`fixed z-[9999] ds-explain-popover ${
              pinned ? 'pointer-events-auto' : 'pointer-events-none'
            } ${isLight ? 'ds-explain-light' : 'ds-explain-dark'}`}
          >
            {/* Directional pointer arrow */}
            <span
              className="ds-explain-arrow"
              style={{
                left: `${layout.arrowLeft - 5}px`,
                width: '10px',
                height: '10px',
                ...(layout.side === 'bottom'
                  ? { top: '-5px', borderBottom: 'none', borderRight: 'none' }
                  : { bottom: '-5px', borderTop: 'none', borderLeft: 'none' }),
              }}
            />

            <div className="p-3.5 space-y-2.5 text-[11.5px] leading-snug">
              {/* Compact Header */}
              <div className="flex items-start justify-between gap-2 pb-1.5 ds-explain-divider border-t-0 border-b">
                <div className="min-w-0">
                  <h4 className="text-[13px] font-bold tracking-tight ds-explain-heading truncate">
                    {explain.title}
                  </h4>
                  {explain.basis && (
                    <p className="ds-explain-muted text-[11px] leading-snug mt-0.5 line-clamp-2">
                      {explain.basis}
                    </p>
                  )}
                </div>
                <div className="flex items-center gap-1 shrink-0">
                  {explain.result !== undefined && explain.result !== null && (
                    <span className="px-2 py-0.5 rounded-full bg-blue-600 text-white text-[11px] font-bold tabular-metrics">
                      {explain.result}
                    </span>
                  )}
                  {pinned && (
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        setPinned(false);
                        setHovered(false);
                      }}
                      className="p-0.5 rounded-full ds-explain-close transition-colors"
                      aria-label="Close explanation"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  )}
                </div>
              </div>

              {/* Formula */}
              {explain.formula && (
                <div className="ds-explain-surface rounded-lg px-2.5 py-1.5 font-mono text-[10.5px] leading-snug break-words flex items-start gap-1.5">
                  <Calculator className="h-3 w-3 text-indigo-500 shrink-0 mt-0.5" />
                  <span>{explain.formula}</span>
                </div>
              )}

              {/* Compact 2-Column Live Parameters Grid */}
              {Array.isArray(explain.parameters) && explain.parameters.length > 0 && (
                <div className="space-y-1">
                  <div className="flex items-center gap-1 text-[9.5px] font-semibold uppercase tracking-wider ds-explain-label">
                    <SlidersHorizontal className="h-2.5 w-2.5 text-emerald-500" />
                    Parameters
                  </div>
                  <div className="grid grid-cols-2 gap-1.5">
                    {explain.parameters.map((p) => (
                      <div
                        key={p.name}
                        className="ds-explain-surface rounded-lg px-2 py-1 flex items-center justify-between gap-1.5 text-[10.5px]"
                      >
                        <span className="ds-explain-muted font-mono truncate">{p.name}</span>
                        <span className="font-mono font-bold tabular-metrics ds-explain-value shrink-0">
                          {p.value === null || p.value === undefined ? 'N/A' : String(p.value)}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Compact Rules */}
              {Array.isArray(explain.rules) && explain.rules.length > 0 && (
                <div className="space-y-1">
                  <div className="flex items-center gap-1 text-[9.5px] font-semibold uppercase tracking-wider ds-explain-label">
                    <ListChecks className="h-2.5 w-2.5 text-amber-500" />
                    Rules
                  </div>
                  <ul className="space-y-0.5 text-[11px] ds-explain-muted pl-3.5 list-disc marker:text-blue-400">
                    {explain.rules.map((r, i) => (
                      <li key={i} className="leading-snug">{r}</li>
                    ))}
                  </ul>
                </div>
              )}

              {/* Live Substitution */}
              {explain.calculation && (
                <div className="ds-explain-math rounded-lg px-2.5 py-1.5 font-mono text-[10.5px] leading-snug break-words">
                  <span className="font-bold">Math: </span>
                  {explain.calculation}
                </div>
              )}

              {/* Minimal Footer */}
              <div className="flex items-center justify-between pt-1.5 ds-explain-divider text-[10px] ds-explain-label">
                <span className="inline-flex items-center gap-1">
                  <Pin className="h-2.5 w-2.5" />
                  {pinned ? 'Pinned (Esc)' : 'Click to pin'}
                </span>
                <span className="font-medium text-emerald-500">● Live DB</span>
              </div>
            </div>
          </div>,
          document.body
        )}
    </div>
  );
}
