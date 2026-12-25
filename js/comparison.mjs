export function tighterFace(face) {
  const { x, y, w, h } = face.box;
  return { ...face, box: { x: x + w * .05, y: y + h * .05, w: w * .9, h: h * .9 } };
}

export function compare(traits, sets, gender) {
  return traits.map(({ key, name, reversed }) => {
    const low = key + (reversed ? 'A' : 'B');
    const high = key + (reversed ? 'B' : 'A');
    const image = code => 'images/' + key + '_' + gender + code.at(-1) + '.png';
    const scores = sets.map(set => {
      const lo = set[low], hi = set[high];
      if (!Number.isFinite(lo) || !Number.isFinite(hi)) throw Error('Missing similarity');
      return { lo, hi, gap: hi - lo };
    });
    return { name, low: image(low), high: image(high), scores, change: scores.length === 2 ? Math.abs(scores[1].gap - scores[0].gap) : null };
  });
}

// The editor and FaceNet use the same coordinates after levelling the eyes.
export function selectedCrops(mode, base) {
  if (mode === 'base') return [base];
  if (mode === 'tight') return [tighterFace(base)];
  return [base, tighterFace(base)];
}

// Include any padding required by the detector's frame at the photo edges.
export function editorBounds(canvas, face) {
  const box = face?.box ?? {x: 0, y: 0, w: canvas.width, h: canvas.height};
  const x = Math.floor(Math.min(0, box.x)), y = Math.floor(Math.min(0, box.y));
  const width = Math.ceil(Math.max(canvas.width, box.x + box.w)) - x;
  const height = Math.ceil(Math.max(canvas.height, box.y + box.h)) - y;
  return {x, y, width, height};
}

export function toFrame(box, area) {
  return {
    x: (box.x - area.x) / area.width, y: (box.y - area.y) / area.height,
    w: box.w / area.width, h: box.h / area.height,
  };
}

export function fromFrame(frame, area) {
  return {
    x: area.x + frame.x * area.width, y: area.y + frame.y * area.height,
    w: frame.w * area.width, h: frame.h * area.height,
  };
}
