import assert from "node:assert/strict";
import test from "node:test";
import { createSweepGesture } from "../src/components/cover/sweepGesture.ts";

function pointer(pointerType = "touch") {
  const shouldUpdate = createSweepGesture();
  return (type, clientX = 0, clientY = 0, pointerId = 1) =>
    shouldUpdate({ type, pointerType, pointerId, clientX, clientY });
}

test("starting a scroll over a figure never changes the cutoff", () => {
  const send = pointer();
  assert.equal(send("pointerdown"), false);
  assert.equal(send("pointermove", 3, -2), false);
  assert.equal(send("pointermove", 4, -12), false);
  assert.equal(send("pointermove", 50, -16), false);
  assert.equal(send("pointerup", 50, -16), false);
});

test("taps update on release and horizontal drags update live", () => {
  const send = pointer();
  assert.equal(send("pointerdown"), false);
  assert.equal(send("pointerup", 1, 2, 2), false);
  assert.equal(send("pointerup", 1, 2), true);
  assert.equal(send("pointerdown"), false);
  assert.equal(send("pointermove", -12, 3), true);
  assert.equal(send("pointermove", 0, 2), true);
  assert.equal(send("pointerup", 8, 2), true);
});

test("cancellation and lost capture discard pending touches and end drags", () => {
  for (const type of ["pointercancel", "lostpointercapture"]) {
    const send = pointer();
    send("pointerdown");
    assert.equal(send(type), false);
    assert.equal(send("pointerup"), false);
    send("pointerdown");
    assert.equal(send("pointermove", 20), true);
    assert.equal(send(type), false);
    assert.equal(send("pointermove", 30), false);
  }
});

test("mouse and pen still update on press and drag, never on hover", () => {
  for (const kind of ["mouse", "pen"]) {
    const send = pointer(kind);
    assert.equal(send("pointermove"), false);
    assert.equal(send("pointerdown"), true);
    assert.equal(send("pointermove", 1, 15), true);
    assert.equal(send("pointerup"), false);
    assert.equal(send("pointermove", 30), false);
  }
});
