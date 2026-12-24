"use client";

import Link from "next/link";
import { useLayoutEffect, useRef, useState } from "react";
import { BenchmarkHeader } from "@/components/BenchmarkHeader";
import { comparison, corpus } from "@/data/benchmark";
import { Figures } from "./Figures";
import { Rankings, type RankingView } from "./Rankings";
import type { Metric, Unit } from "./data";
import { coverMotion } from "./motion";

type Figure = 2 | 3 | 4;

const figureBookmarks: Record<string, Figure> = {
  "#figure-2": 2,
  "#figure-3": 3,
  "#figure-4": 4,
  "#calibration": 2,
  "#analysis": 4,
  "#compare": 4,
};

function ExplorerLink({ onAdvance }: { onAdvance?: () => void }) {
  return (
    <Link
      className="ca-explorer"
      href="/documents"
      onKeyDown={(event) => {
        if (onAdvance && event.key === "Tab" && !event.shiftKey && !event.ctrlKey && !event.altKey && !event.metaKey) {
          event.preventDefault();
          onAdvance();
        }
      }}
    >
      <svg
        aria-hidden="true"
        width="19"
        height="19"
        viewBox="0 0 20 20"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.35"
      >
        <path d="M2.5 5v13h11" />
        <path d="M6 2h11.5v12.5H6zM8.5 5.5H15m-6.5 3H15m-6.5 3h4" />
      </svg>
      Document explorer
    </Link>
  );
}

function metricExplanation(metric: Metric, unit: Unit) {
  const words = unit === "words";
  switch (metric) {
    case "auroc":
      return words
        ? "AUROC measures how often a correct word gets higher confidence than a wrong one."
        : "AUROC measures how often a passing block gets higher confidence than a failing one.";
    case "ece":
      return words
        ? "ECE is the average gap between confidence and word accuracy, in percentage points."
        : "ECE is the average gap between confidence and block similarity, in percentage points.";
    case "hce":
      return words
        ? "Of the words with at least 95% confidence, what share did the parser get wrong?"
        : "Of the blocks with at least 95% confidence, what share fell below 95% text similarity?";
  }
}

export function Cover() {
  const stage = useRef<HTMLDivElement>(null);
  const motion = useRef<ReturnType<typeof coverMotion> | null>(null);
  const transferFocus = useRef(false);
  const [rankings, setRankings] = useState(false);
  const [view, setView] = useState<RankingView>("ribbons");
  const [unit, setUnit] = useState<Unit>("words");
  const [metric, setMetric] = useState<Metric>("auroc");
  const [figure, setFigure] = useState<Figure>(2);

  function focusRanking() {
    stage.current?.querySelector<HTMLButtonElement>('.ca-modes button[aria-pressed="true"]')
      ?.focus({ preventScroll: true });
  }

  useLayoutEffect(() => {
    const root = stage.current!;
    const sheet = coverMotion(root, (showRankings) => {
      const leaving = showRankings ? ".ca-cover" : ".ca-content, .ca-mark";
      const active = document.activeElement;
      transferFocus.current = root.contains(active) && !!active?.closest(leaving);
      setRankings(showRankings);
    });
    motion.current = sheet;
    let frame = 0;

    function followBookmark() {
      cancelAnimationFrame(frame);
      const { hash, pathname } = window.location;
      const figure = figureBookmarks[hash];
      if (hash === "#leaderboard" || (!hash && pathname === "/results")) {
        frame = requestAnimationFrame(() => sheet.navigate(true));
      } else if (figure) {
        setFigure(figure);
        frame = requestAnimationFrame(() => {
          stage.current?.nextElementSibling?.scrollIntoView({ behavior: "instant" });
        });
      }
    }

    followBookmark();
    window.addEventListener("hashchange", followBookmark);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("hashchange", followBookmark);
      sheet.dispose();
      motion.current = null;
    };
  }, []);

  useLayoutEffect(() => {
    if (!transferFocus.current) return;
    transferFocus.current = false;
    if (rankings) focusRanking();
    else stage.current?.querySelector<HTMLElement>(".ca-cover .ca-explorer")?.focus({ preventScroll: true });
  }, [rankings]);

  function returnToRankings() {
    motion.current?.navigate(true);
    focusRanking();
  }

  return (
    <>
      <div className="ca-stage" ref={stage}>
        <article className="ca-page">
          <BenchmarkHeader className="ca-nav" />
          <div className="ca-body">
            <div className="ca-cover" inert={rankings}>
              <h1>
                Confidence and
                <br /> Reliability in Parsing
              </h1>
              <div className="ca-copy">
                <p>
                  CaRP measures how well confidence scores flag errors in words and text blocks across{" "}
                  {corpus.documents} human-reviewed PDFs.
                </p>
                <div className="ca-actions">
                  <ExplorerLink onAdvance={() => motion.current?.navigate(true)} />
                </div>
              </div>
            </div>
            <div className="ca-content" inert={!rankings}>
              <div className="ca-intro">
                <div className="ca-copy">
                  <h2>Confidence Metrics</h2>
                  <p aria-live="polite" aria-atomic="true">
                    {comparison.documents} shared PDFs · {comparison.pages} pages.{" "}
                    {view === "documents"
                      ? `The CaRP grade measures how well each parser reproduced text and layout.`
                      : metricExplanation(metric, unit)}
                  </p>
                  <div className="ca-actions">
                    <ExplorerLink />
                  </div>
                </div>
              </div>
              <Rankings
                view={view}
                unit={unit}
                metric={metric}
                onView={setView}
                onUnit={setUnit}
                onMetric={setMetric}
              />
            </div>
            <a
              className="ca-mark"
              href={rankings ? "#main" : undefined}
              aria-label={rankings ? "Back to cover" : undefined}
              onClick={(event) => {
                if (!rankings) return;
                event.preventDefault();
                motion.current?.navigate(false);
              }}
            >
              <canvas width={1300} height={587} role="img" aria-label="CaRP" />
            </a>
          </div>
        </article>
      </div>
      <Figures
        figure={figure}
        level={unit}
        onFigure={setFigure}
        onLevel={setUnit}
        onBack={returnToRankings}
      />
    </>
  );
}
