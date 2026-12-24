import artwork from "./wordmark.json";

const { width, height } = artwork[0];
const blue = "#0e7bc9";

function decode({ packed, pitch }: (typeof artwork)[number]) {
  const data = atob(packed);
  const dots = [];
  let index = 0;
  for (let row = 0, y = 4; y < height - 4; row++, y += pitch) {
    for (let x = pitch * (row % 2 ? 1 : 1.5); x < width - 4; x += pitch) {
      const radius = (data.charCodeAt(index++) * pitch) / 250;
      const focused = (data.charCodeAt(index++) * pitch) / 250;
      if (radius || focused) dots.push({ x, y, radius, delta: focused - radius });
    }
  }
  return dots;
}

export function smooth(t: number) {
  return t * t * (3 - 2 * t);
}

export function wordmark(link: HTMLAnchorElement, reduced: MediaQueryList) {
  const canvas = link.querySelector("canvas")!;
  const context = canvas.getContext("2d");
  const screens = artwork.map(decode);
  let frame = 0,
    size = 0,
    painted = 0;
  let px = 0,
    py = 0,
    focus = 0,
    target = 0;

  function draw() {
    if (!size || !context) return;
    const dots = screens[size < 220 ? 3 : size < 405 ? 2 : size < 660 ? 1 : 0];
    const pixels = Math.ceil(size * Math.min(3, Math.max(2, window.devicePixelRatio)));
    if (canvas.width !== pixels) {
      canvas.width = pixels;
      canvas.height = Math.ceil((pixels * height) / width);
    }
    const scale = pixels / width;
    context.setTransform(scale, 0, 0, scale, 0, 0);
    context.clearRect(0, 0, width, height + 1);
    context.fillStyle = blue;
    context.beginPath();
    for (const { x, y, radius, delta } of dots) {
      const distance = (x - px) ** 2 + (y - py) ** 2;
      const r = radius + delta * focus * smooth(Math.max(0, 1 - distance / 103000));
      if (r < 0.09) continue;
      context.moveTo(x + r, y);
      context.arc(x, y, r, 0, 2 * Math.PI);
    }
    context.fill();
    painted = size;
    link.dataset.ready = "true";
  }

  function animate() {
    focus += (target - focus) * 0.2;
    if (Math.abs(focus - target) < 0.008) focus = target;
    draw();
    frame = focus === target ? 0 : requestAnimationFrame(animate);
  }

  function move(event: PointerEvent) {
    if (reduced.matches || event.pointerType === "touch") return;
    const rect = canvas.getBoundingClientRect();
    px = ((event.clientX - rect.left) * width) / rect.width;
    py = ((event.clientY - rect.top) * height) / rect.height;
    target = 1;
    if (!frame) frame = requestAnimationFrame(animate);
  }

  function leave() {
    target = 0;
    if (focus && !frame) frame = requestAnimationFrame(animate);
  }

  canvas.addEventListener("pointermove", move);
  canvas.addEventListener("pointerleave", leave);
  return {
    place(cx: number, cy: number, next: number, settled: boolean) {
      size = next;
      link.style.width = next + "px";
      link.style.transform = `translate3d(${cx - next / 2}px, ${cy - (next * height) / (2 * width)}px, 0)`;
      if (Math.abs(size - painted) > (settled ? 0.05 : painted * 0.32)) draw();
    },
    dispose() {
      cancelAnimationFrame(frame);
      canvas.removeEventListener("pointermove", move);
      canvas.removeEventListener("pointerleave", leave);
    },
  };
}
