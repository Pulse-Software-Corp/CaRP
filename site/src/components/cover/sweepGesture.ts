type Input = Pick<PointerEvent, "type" | "pointerType" | "pointerId" | "clientX" | "clientY">;

export function createSweepGesture() {
  let start: { id: number; x: number; y: number } | null = null;
  let dragging = false;

  return function shouldUpdate(event: Input) {
    const { type, pointerType, pointerId, clientX, clientY } = event;
    if (type === "pointerdown") {
      start = { id: pointerId, x: clientX, y: clientY };
      dragging = pointerType !== "touch";
      return dragging;
    }
    if (start?.id !== pointerId) return false;
    if (type === "pointercancel" || type === "lostpointercapture") {
      start = null;
      return false;
    }
    if (!dragging) {
      const dx = Math.abs(clientX - start.x);
      const dy = Math.abs(clientY - start.y);
      if (Math.max(dx, dy) >= 8) {
        if (dy >= dx) {
          start = null;
          return false;
        }
        dragging = true;
      }
    }
    if (type === "pointerup") {
      start = null;
      return pointerType === "touch";
    }
    return dragging;
  };
}
