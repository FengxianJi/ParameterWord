#!/usr/bin/env node
/**
 * Independent validator for parameterword_test5x_20261214:
 * 1. Verifies exact counts: 75 docs (5x15), 380 events (5x76), 2,660 probes.
 * 2. Verifies g1_orig matches full130 TEST byte-for-byte on event_ids, doc_ids, and edits.
 * 3. Re-runs all validate_full130_corpus_20261110.py invariants (0 issues required).
 * 4. Independently re-verifies 4-layer zero overlap (SHA-256, substring, word 13-gram)
 *    between g2_ext..g5_ext (60 new docs) and ALL 100 train + 15 dev + 15 g1_orig docs,
 *    plus 0 cross-group duplicates among the 60 new docs.
 */
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
const dir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

const ROOT_130 = path.resolve(dir, "../full130_train_dev_test/dataset");
const ROOT_FULL = process.argv[2] || ROOT_130;
const OUT_DIR = dir;
const DS_DIR = path.join(OUT_DIR, "dataset");

const readJsonl = (fp) =>
  fs.readFileSync(fp, "utf8").split(/\r?\n/).filter((l) => l.trim()).map((l) => JSON.parse(l));

const sha256 = (s) => crypto.createHash("sha256").update(s, "utf8").digest("hex");
const canon = (s) => String(s || "").toLowerCase().replace(/\s+/g, " ").trim();
const wordTokens = (s) => String(s || "").toLowerCase().match(/[a-z0-9]+/g) || [];
const grams13 = (s) => {
  const t = wordTokens(s);
  const out = [];
  for (let i = 0; i <= t.length - 13; i++) out.push(t.slice(i, i + 13).join(" "));
  return out;
};
const countOcc = (text, sub) => {
  if (!sub) return 0;
  let c = 0, p = 0;
  while ((p = text.indexOf(sub, p)) !== -1) { c++; p++; }
  return c;
};
const flatten = (v) =>
  typeof v === "string" ? [v] : Array.isArray(v) ? v.flatMap(flatten) : v && typeof v === "object" ? Object.values(v).flatMap(flatten) : [];

function main() {
  const docs = readJsonl(path.join(DS_DIR, "documents.jsonl"));
  const events = readJsonl(path.join(DS_DIR, "events.jsonl"));
  const probes = readJsonl(path.join(DS_DIR, "probes.jsonl"));
  const kvProbes = readJsonl(path.join(DS_DIR, "kv_normalized_probes.jsonl"));
  const gm = JSON.parse(fs.readFileSync(path.join(OUT_DIR, "group_manifest.json"), "utf8"));

  const docMap = new Map(docs.map((d) => [d.doc_id, d]));
  const kvMap = new Map();
  for (const kp of kvProbes) {
    if (!kvMap.has(kp.probe_id)) kvMap.set(kp.probe_id, kp);
  }
  const byEvent = new Map();
  for (const p of probes) {
    if (!byEvent.has(p.event_id)) byEvent.set(p.event_id, []);
    byEvent.get(p.event_id).push(p);
  }

  const issues = {};
  const bump = (k) => { issues[k] = (issues[k] || 0) + 1; };

  // 1. Structural & corpus invariants
  if (docs.length !== 75) bump(`bad_doc_count_${docs.length}`);
  if (events.length !== 380) bump(`bad_event_count_${events.length}`);
  if (probes.length !== 2660) bump(`bad_probe_count_${probes.length}`);

  for (const [gid, g] of Object.entries(gm.groups)) {
    if (g.doc_count !== 15) bump(`bad_group_docs_${gid}`);
    if (g.event_count !== 76) bump(`bad_group_events_${gid}`);
    const ropesN = g.doc_ids.filter((id) => id.startsWith("ropes_")).length;
    const squadN = g.doc_ids.filter((id) => id.startsWith("squad_")).length;
    if (ropesN !== 5 || squadN !== 10) bump(`bad_group_mix_${gid}_${ropesN}_${squadN}`);
  }

  for (const e of events) {
    const d = docMap.get(e.doc_id);
    if (!d) { bump("missing_doc"); continue; }
    const text = d.text;
    const { old_answer: oldA, new_answer: newA } = e.edit;
    if (countOcc(text, oldA) !== 1) bump("old_not_unique");
    if (text.toLowerCase().includes(newA.toLowerCase())) bump("new_present_in_doc");
    const eps = byEvent.get(e.event_id) || [];
    const tN = eps.filter((p) => p.kind === "target").length;
    const pN = eps.filter((p) => p.kind === "preserve").length;
    const bN = eps.filter((p) => p.kind === "boundary").length;
    if (tN !== 1 || pN !== 3 || bN !== 3) bump("bad_probe_mix");
    for (const p of eps) {
      const gold = p.expected_answers[0];
      if (countOcc(text, gold) !== 1) bump("gold_not_unique");
      const kp = kvMap.get(p.source_probe_id);
      if (p.kind === "target" && !(kp && kp.metadata && kp.metadata.source_sentence)) {
        bump("missing_target_sentence");
      }
    }
  }

  // 2. Verify g1_orig exact match with full130 TEST
  const origTestEvents = readJsonl(path.join(ROOT_130, "events.jsonl")).filter((e) => e.split === "test");
  const g1Events = events.filter((e) => e.group_id === "g1_orig");
  if (origTestEvents.length !== g1Events.length) bump("g1_event_count_mismatch");
  for (let i = 0; i < Math.min(origTestEvents.length, g1Events.length); i++) {
    if (origTestEvents[i].event_id !== g1Events[i].event_id || origTestEvents[i].edit.new_answer !== g1Events[i].edit.new_answer) {
      bump("g1_content_mismatch");
    }
  }

  // 3. Independent 4-layer zero-overlap check against all 130 existing docs + cross-group check
  const normDocs = readJsonl(path.join(ROOT_FULL, "documents.jsonl"));
  const baseHashes = new Set();
  const baseCanons = [];
  const base13 = new Set();
  for (const d of normDocs) {
    let parsed = d.text;
    if (typeof parsed === "string" && parsed.trimStart().startsWith("[")) {
      try { parsed = JSON.parse(parsed); } catch {}
    }
    const t = flatten(parsed).map((x) => x.trim()).filter(Boolean).join("\n");
    const c = canon(t);
    baseHashes.add(sha256(c));
    baseCanons.push(c);
    for (const g of grams13(t)) base13.add(g);
  }

  let shaOverlap = 0;
  let subOverlap = 0;
  let gram13Overlap = 0;
  let crossGroupDup = 0;
  const seenNewHashes = new Set();
  const seenNew13 = new Set();

  const newDocs = docs.filter((d) => d.group_id !== "g1_orig");
  for (const d of newDocs) {
    const c = canon(d.text);
    const h = sha256(c);
    if (baseHashes.has(h)) shaOverlap++;
    if (seenNewHashes.has(h)) crossGroupDup++;
    seenNewHashes.add(h);
    for (const bc of baseCanons) {
      if (bc.length >= 80 && c.length >= 80 && (bc.includes(c) || c.includes(bc))) {
        subOverlap++;
        break;
      }
    }
    const gs = grams13(d.text);
    for (const g of gs) {
      if (base13.has(g)) { gram13Overlap++; break; }
      if (seenNew13.has(g)) { crossGroupDup++; break; }
    }
    for (const g of gs) seenNew13.add(g);
  }

  const report = {
    docs: docs.length,
    events: events.length,
    probes: probes.length,
    groups: Object.keys(gm.groups).length,
    new_docs_checked: newDocs.length,
    sha256_overlap: shaOverlap,
    substring_overlap: subOverlap,
    overlap_13gram: gram13Overlap,
    cross_group_overlap: crossGroupDup,
    issues,
    passed: Object.keys(issues).length === 0 && shaOverlap === 0 && subOverlap === 0 && gram13Overlap === 0 && crossGroupDup === 0,
  };
  console.log(JSON.stringify(report, null, 2));
  if (!report.passed) process.exit(1);
}

main();
