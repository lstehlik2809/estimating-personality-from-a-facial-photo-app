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

// A manual frame has already been applied to the input canvas.
export function selectedCrops(mode, detected, manual, canvas) {
  const base = manual
    ? { box: { x: 0, y: 0, w: canvas.width, h: canvas.height }, angle: 0 }
    : detected;
  if (mode === 'base') return [base];
  if (mode === 'tight') return [tighterFace(base)];
  return [base, tighterFace(base)];
}
