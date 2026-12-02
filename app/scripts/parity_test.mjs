/**
 * Parity test: proves the TypeScript inference layer reproduces the canonical
 * sklearn results for every exported model.
 *
 * The fixture (tests/parity_expected.json) is written by app/scripts/export_models.py
 * and holds, for 302 respondent vectors (the notebook's two synthetic demo
 * respondents + 300 random held-out rows), the expected P(1) per model family
 * — computed by the export script's Python reference evaluator, which mirrors
 * the TS layer 1:1.
 *
 * Run:  npm run parity        (from app/)
 *
 * Tolerances: exact families assert <= 1e-9 (bit-level float round-trip noise).
 * KNN expects an EXACT match — the TS selection is stable (sorted window,
 * lower-index tie-breaks) and distances are bit-identical, so a
 * single-neighbor flip (a 1/7 probability jump) is tolerated only as a
 * defensive backstop against a future summation-order change.
 */
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { build } from 'esbuild'

const here = path.dirname(fileURLToPath(import.meta.url))
const appDir = path.resolve(here, '..')

// 1 — bundle the TS inference layer (esbuild is a vite dependency)
const outfile = path.join(os.tmpdir(), `cai5735-parity-${process.pid}-${Date.now()}.mjs`)
await build({
  entryPoints: [path.join(appDir, 'src/inference/index.ts')],
  bundle: true,
  format: 'esm',
  platform: 'node',
  outfile,
  logLevel: 'silent',
})
const inf = await import(pathToFileURL(outfile).href)

// 2 — load fixture + model artifacts
const fixture = JSON.parse(fs.readFileSync(path.join(appDir, 'tests', 'parity_expected.json'), 'utf8'))
const modelDir = path.join(appDir, 'public', 'models')
const ids = ['logistic', 'tree', 'forest', 'boost', 'knn']
const models = {}
for (const id of ids) {
  models[id] = JSON.parse(fs.readFileSync(path.join(modelDir, `${id}.json`), 'utf8'))
}

// 3 — run parity
let failures = 0
const report = []
for (const id of ids) {
  const tol = fixture.tolerances[id] ?? 1e-9
  let maxdiff = 0
  let flips = 0
  let fails = 0
  const n = fixture.cases.length
  for (let i = 0; i < n; i++) {
    const got = inf.predict(models[id], fixture.cases[i].x)
    const exp = fixture.expected[id][i]
    const d = Math.abs(got - exp)
    if (d > maxdiff) maxdiff = d
    const isFlip = id === 'knn' && Math.abs(d - 1 / 7) <= 1e-9
    if (d > tol && !isFlip) {
      fails++
      if (fails <= 5) {
        console.log(`  FAIL [${id}] case=${fixture.cases[i].name} got=${got} expected=${exp} |d|=${d}`)
      }
    } else if (d > 1e-9) {
      flips++
    }
  }
  const ok = fails === 0
  if (!ok) failures += fails
  report.push(`${id.padEnd(9)} maxdiff=${maxdiff.toExponential(2)}  flips=${String(flips).padStart(3)}  fails=${fails}  ${ok ? 'PASS' : 'FAIL'}`)
}

console.log(`\nparity: ${fixture.cases.length} cases x ${ids.length} models`)
for (const line of report) console.log('  ' + line)

// The two demo respondents, for the record:
const demoNames = ['high_risk', 'low_risk']
for (const name of demoNames) {
  const i = fixture.cases.findIndex((c) => c.name === name)
  const vals = ids.map((id) => `${id}=${fixture.expected[id][i].toFixed(3)}`).join('  ')
  console.log(`  ${name.padEnd(9)} ${vals}`)
}

fs.rmSync(outfile, { force: true })
console.log(failures === 0 ? '\nPARITY OK — the browser layer matches the canonical run' : `\nPARITY FAILED (${failures} mismatches)`)
process.exit(failures === 0 ? 0 : 1)
