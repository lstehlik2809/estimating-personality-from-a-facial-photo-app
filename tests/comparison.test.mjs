import test from 'node:test';
import assert from 'node:assert/strict';
import { compare, tighterFace, selectedCrops } from '../js/comparison.mjs';
import { example } from '../js/example.js';

const traits = ['Agr','Con','Ext','Neu','Ope'].map(key => ({ key, reversed: key === 'Neu' }));
test('standard gaps reproduce the original browser example, including reversed neuroticism', () => {
  const rows = compare(traits, example.M, 'M');
  assert.deepEqual(rows.map(row => row.scores[0].gap.toFixed(3)), ['-0.031','0.067','-0.100','0.085','-0.065']);
  assert.equal(rows[1].scores[1].gap.toFixed(3), '0.100');
  assert.equal(rows[3].high, 'images/Neu_MB.png');
  assert.equal(compare(traits, example.F, 'F')[3].low, 'images/Neu_FA.png');
});
test('ties, reversals and missing data', () => {
  const pair = [traits[0]];
  const score = AgrA => ({ AgrA, AgrB: 0.25 });
  const [row] = compare(pair, [score(0), score(.5)], 'F');
  assert.equal(row.change, .5);
  assert.equal(compare(pair, [score(.25), score(0)], 'M')[0].scores[0].gap, 0);
  assert.throws(() => compare(pair, [{}, score(0)], 'M'));
});
test('the tighter crop preserves the centre, angle and pivot', () => {
  const face = { box: { x: 10, y: 20, w: 200, h: 200 }, angle: .1, pivot: {x: 110, y: 98} };
  assert.deepEqual(tighterFace(face), { ...face, box: {x: 20, y: 30, w: 180, h: 180} });
  assert.equal(face.box.w, 200);
});

test('single crops have no between-crop difference', () => {
  for (const set of example.M) {
    const [row] = compare(traits, [set], 'M');
    assert.equal(row.scores.length, 1);
    assert.equal(row.change, null);
  }
});

test('each mode selects only the requested model inputs', () => {
  const detected = { box: { x: 8, y: 7, w: 200, h: 200 }, angle: 0.1 };
  const canvas = { width: 240, height: 300 };
  for (const manual of [true, false]) {
    const pick = mode => selectedCrops(mode, detected, manual, canvas);
    const frame = manual ? { box: { x: 0, y: 0, w: 240, h: 300 }, angle: 0 } : detected;
    assert.deepEqual(pick('base'), [frame]);
    assert.deepEqual(pick('tight'), [tighterFace(frame)]);
    assert.deepEqual(pick('both'), [...pick('base'), ...pick('tight')]);
    if (manual) assert.deepEqual(pick('tight')[0].box, { x: 12, y: 15, w: 216, h: 270 });
  }
});
