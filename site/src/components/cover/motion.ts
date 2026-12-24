import { smooth, wordmark } from "./wordmark";

const clamp = (n: number) => Math.min(1, Math.max(0, n));
const mix = (a: number, b: number, t: number) => a + (b - a) * t;

export function coverMotion(stage: HTMLElement, onRankings: (visible: boolean) => void) {
  const page = stage.querySelector<HTMLElement>(".ca-page")!;
  const cover = stage.querySelector<HTMLElement>(".ca-cover")!;
  const content = stage.querySelector<HTMLElement>(".ca-content")!;
  const intro = stage.querySelector<HTMLElement>(".ca-intro")!;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const mark = wordmark(stage.querySelector<HTMLAnchorElement>(".ca-mark")!, reduced);
  let width = 0,
    height = 0,
    coverLift = 0,
    coverHeight = 0,
    extra = 0,
    travel = 0;
  let progress = 0,
    target = 0,
    frame = 0;
  let rankings = false;

  function position(t: number) {
    progress = t;
    const small = width <= 665;
    const slide = smooth(clamp(t / 0.72));
    const reveal = clamp((t - 0.45) / 0.55);
    page.style.top = -extra * (1 - slide) + "px";
    intro.style.opacity = String(clamp((t - 0.71) / 0.27));
    cover.style.opacity = String(clamp(1 - t * 1.9));
    cover.style.transform = `translateY(${-coverLift - t * height * 0.13}px)`;
    content.style.opacity = String(reveal);
    content.style.transform = `translateY(${(1 - reveal) * height * 0.14}px)`;
    if (rankings !== t >= 0.54) {
      rankings = !rankings;
      onRankings(rankings);
    }
    const full = 0.75 * Math.min(width * (small ? 0.9 : 0.71), coverHeight * (small ? 0.55 : 1.23));
    const mini = small ? Math.min(width * 0.56, height * 0.3) : width * 0.19;
    mark.place(
      width * mix(0.5, small ? 0.5 : 0.146, slide),
      mix(coverHeight * (small ? 0.306 : 0.396), height * (small ? 0.178 : 0.267), slide),
      mix(full, mini, slide),
      slide === 0 || slide === 1,
    );
  }

  function animate(next: number) {
    if (target === next) return;
    target = next;
    cancelAnimationFrame(frame);
    const start = performance.now();
    const from = progress;
    function tick(now: number) {
      const t = reduced.matches ? 1 : clamp((now - start) / 640);
      position(mix(from, next, smooth(t)));
      if (t < 1) frame = requestAnimationFrame(tick);
    }
    frame = requestAnimationFrame(tick);
  }

  function onScroll() {
    if (!travel) return;
    const distance = -stage.getBoundingClientRect().top - extra;
    const fraction = distance / (travel - extra);
    if (fraction > 0.35) animate(1);
    if (fraction < 0.16) animate(0);
  }

  function resize() {
    if (!page.clientWidth) return;
    width = page.clientWidth;
    height = page.clientHeight;
    const top = cover.offsetTop;
    coverLift = Math.min(top * 0.35, Math.max(0, top + cover.offsetHeight + 24 - innerHeight));
    coverHeight = top ? height * (1 - coverLift / top) : height;
    extra = Math.max(0, height - innerHeight);
    travel = extra + Math.min(innerHeight * 0.6, height);
    stage.style.height = Math.max(height, innerHeight) + travel + "px";
    position(progress);
    onScroll();
  }

  const observer = new ResizeObserver(resize);
  observer.observe(page);
  observer.observe(cover);
  window.addEventListener("resize", resize);
  window.addEventListener("scroll", onScroll, { passive: true });
  resize();

  return {
    navigate(toRankings: boolean) {
      const top = stage.getBoundingClientRect().top + window.scrollY;
      window.scrollTo({
        top: top + (toRankings ? travel : 0),
        behavior: reduced.matches ? "instant" : "smooth",
      });
    },
    dispose() {
      observer.disconnect();
      window.removeEventListener("resize", resize);
      window.removeEventListener("scroll", onScroll);
      cancelAnimationFrame(frame);
      mark.dispose();
    },
  };
}
