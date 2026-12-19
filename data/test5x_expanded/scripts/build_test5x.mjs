#!/usr/bin/env node
/**
 * Build strictly leak-free 5x expanded ParameterWord TEST benchmark (test5x):
 *   - Group 1 (g1_orig): exact frozen original TEST (15 docs: 5 ROPES + 10 SQuAD, 76 events)
 *   - Groups 2-5 (g2_ext..g5_ext): 4 new balanced groups (15 docs: 5 ROPES + 10 SQuAD, 76 events each)
 *   - Total: 75 docs, 380 events, 2,660 probes
 *   - 4-layer deduplication gate against ALL 130 existing docs (100 train + 15 dev + 15 test)
 *     and all 891 existing events, plus cross-group deduplication.
 */
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
const dir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

if (!process.argv[2] || !process.argv[3]) throw new Error("Supply the normalized source directory and a new output directory");
const ROOT_130 = path.resolve(dir, "../full130_train_dev_test/dataset");
const ROOT_FULL = process.argv[2];
const OUT_DIR = process.argv[3];
const RAW_DIR = path.join(OUT_DIR, "raw");
const DS_DIR = path.join(OUT_DIR, "dataset");

const SEED = 20260901;
const MAX_EVENTS_PER_DOC = 8;
const MAX_ANSWER_CHARS = 40;
const TARGET_GROUPS = ["g2_ext", "g3_ext", "g4_ext", "g5_ext"];
const TARGET_ROPES_PER_GROUP = 5;
const TARGET_SQUAD_PER_GROUP = 10;
const TARGET_EVENTS_PER_GROUP = 76;

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function seededShuffle(arr, rng) {
  const a = arr.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

function sha256(str) {
  return crypto.createHash("sha256").update(str, "utf8").digest("hex");
}

function sha256File(filePath) {
  return crypto.createHash("sha256").update(fs.readFileSync(filePath)).digest("hex");
}

function canonicalText(text) {
  return String(text || "").toLowerCase().replace(/\s+/g, " ").trim();
}

function normalizeAnswer(s) {
  let t = String(s || "").toLowerCase();
  t = t.replace(/\b(a|an|the)\b/g, " ");
  t = t.replace(/[^a-z0-9\s]/g, " ");
  return t.replace(/\s+/g, " ").trim();
}

function wordTokens(text) {
  return String(text || "").toLowerCase().match(/[a-z0-9]+/g) || [];
}

function extract13Grams(text) {
  const toks = wordTokens(text);
  const grams = [];
  for (let i = 0; i <= toks.length - 13; i++) {
    grams.push(toks.slice(i, i + 13).join(" "));
  }
  return grams;
}

function countOccurrences(text, sub) {
  if (!sub) return 0;
  let count = 0;
  let pos = 0;
  while (true) {
    const idx = text.indexOf(sub, pos);
    if (idx === -1) break;
    count++;
    pos = idx + 1;
  }
  return count;
}

function sentenceFor(text, answer) {
  const re = /[^.!?]+[.!?]?/g;
  let m;
  const hits = [];
  while ((m = re.exec(text)) !== null) {
    const seg = m[0];
    if (seg.includes(answer)) {
      const trimmed = seg.trim();
      if (trimmed) hits.push(trimmed);
    }
  }
  const unique = hits.filter((s) => countOccurrences(text, s) === 1 && countOccurrences(s, answer) === 1);
  return unique.length > 0 ? unique[0] : null;
}

function flatten(val) {
  if (typeof val === "string") return [val];
  if (Array.isArray(val)) return val.flatMap(flatten);
  if (val && typeof val === "object") return Object.values(val).flatMap(flatten);
  return [];
}

function readJsonl(filePath) {
  return fs
    .readFileSync(filePath, "utf8")
    .split(/\r?\n/)
    .filter((l) => l.trim().length > 0)
    .map((l) => JSON.parse(l));
}

function main() {
  const rng = mulberry32(SEED);

  // 1. Load existing 130-doc corpus and full130 dataset
  const normDocs = readJsonl(path.join(ROOT_FULL, "documents.jsonl"));
  const existingDocIds = new Set();
  const existingHashes = new Set();
  const existingCanonTexts = [];
  const existing13Grams = new Set();

  for (const d of normDocs) {
    let parsed = d.text;
    if (typeof parsed === "string" && parsed.trimStart().startsWith("[")) {
      try {
        parsed = JSON.parse(parsed);
      } catch {
        // keep string
      }
    }
    const text = flatten(parsed).map((p) => p.trim()).filter(Boolean).join("\n");
    const canon = canonicalText(text);
    existingDocIds.add(d.doc_id);
    existingHashes.add(sha256(canon));
    existingCanonTexts.push(canon);
    for (const g of extract13Grams(text)) existing13Grams.add(g);
  }

  const docs130 = new Map(readJsonl(path.join(ROOT_130, "documents.jsonl")).map((d) => [d.doc_id, d]));
  const events130 = readJsonl(path.join(ROOT_130, "events.jsonl"));
  const probes130 = readJsonl(path.join(ROOT_130, "probes.jsonl"));
  const kvProbes130 = readJsonl(path.join(ROOT_130, "kv_normalized_probes.jsonl"));

  // Layer 4 index: existing event (question, old_answer) pairs
  const existingEventQAs = new Set();
  const targetQByEvent = new Map();
  for (const p of probes130) {
    if (p.kind === "target") targetQByEvent.set(p.event_id, p.question);
  }
  for (const e of events130) {
    const q = targetQByEvent.get(e.event_id) || "";
    existingEventQAs.add(`${normalizeAnswer(q)}|||${normalizeAnswer(e.edit.old_answer)}`);
  }

  // Extract Group 1 (frozen original TEST: 15 docs, 76 events)
  const g1Events = events130.filter((e) => e.split === "test");
  const g1EventIds = new Set(g1Events.map((e) => e.event_id));
  const g1DocIds = [...new Set(g1Events.map((e) => e.doc_id))].sort();
  const g1Docs = g1DocIds.map((id) => ({
    ...docs130.get(id),
    group_id: "g1_orig",
    source: id.startsWith("ropes_") ? "ropes" : "squad",
  }));
  const g1Probes = probes130.filter((p) => g1EventIds.has(p.event_id));
  const g1SourceProbeIds = new Set(g1Probes.map((p) => p.source_probe_id));
  const kvBySourceId = new Map();
  for (const kp of kvProbes130) {
    if (g1SourceProbeIds.has(kp.probe_id) && !kvBySourceId.has(kp.probe_id)) {
      kvBySourceId.set(kp.probe_id, kp);
    }
  }
  const g1KvProbes = g1Probes.map((p) => kvBySourceId.get(p.source_probe_id)).filter(Boolean);

  console.log(`Loaded existing 130 docs (${existing13Grams.size} 13-grams). Frozen g1_orig: ${g1Docs.length} docs, ${g1Events.length} events.`);

  // Dedup audit counters
  const audit = {
    existing_docs_indexed: normDocs.length,
    existing_events_indexed: events130.length,
    existing_13grams_indexed: existing13Grams.size,
    candidates_screened: { ropes: 0, squad: 0 },
    rejected_layer1_id_or_sha256: { ropes: 0, squad: 0 },
    rejected_layer2_substring_or_title: { ropes: 0, squad: 0 },
    rejected_layer3_13gram_overlap: { ropes: 0, squad: 0 },
    rejected_layer4_event_qa_dup: { ropes: 0, squad: 0 },
    rejected_insufficient_usable_events: { ropes: 0, squad: 0 },
    accepted_pool: { ropes: 0, squad: 0 },
  };

  // Accepted dedup state (prevents cross-group overlap as well)
  const acceptedHashes = new Set(existingHashes);
  const acceptedCanonTexts = existingCanonTexts.slice();
  const accepted13Grams = new Set(existing13Grams);
  const acceptedTitles = new Set();
  const acceptedEventQAs = new Set(existingEventQAs);

  function checkDocDedup(source, docId, titleKey, text) {
    audit.candidates_screened[source]++;
    const canon = canonicalText(text);
    const h = sha256(canon);
    if (existingDocIds.has(docId) || acceptedHashes.has(h)) {
      audit.rejected_layer1_id_or_sha256[source]++;
      return false;
    }
    if (titleKey && acceptedTitles.has(titleKey)) {
      audit.rejected_layer2_substring_or_title[source]++;
      return false;
    }
    if (canon.length >= 80) {
      for (const ex of acceptedCanonTexts) {
        if (ex.length >= 80 && (ex.includes(canon) || canon.includes(ex))) {
          audit.rejected_layer2_substring_or_title[source]++;
          return false;
        }
      }
    }
    const grams = extract13Grams(text);
    for (const g of grams) {
      if (accepted13Grams.has(g)) {
        audit.rejected_layer3_13gram_overlap[source]++;
        return false;
      }
    }
    return { canon, h, grams };
  }

  function registerAcceptedDoc(titleKey, dedupInfo) {
    acceptedHashes.add(dedupInfo.h);
    acceptedCanonTexts.push(dedupInfo.canon);
    if (titleKey) acceptedTitles.add(titleKey);
    for (const g of dedupInfo.grams) accepted13Grams.add(g);
  }

  // 2. Build ROPES candidate pool from ropes_validation.json + ropes_train.json
  const readJsonClean = (fp) => JSON.parse(fs.readFileSync(fp, "utf8").replace(/^\uFEFF/, ""));
  const ropesRows = [
    ...readJsonClean(path.join(RAW_DIR, "ropes_validation.json")),
    ...readJsonClean(path.join(RAW_DIR, "ropes_train.json")),
  ];
  const ropesByBg = new Map();
  const ropesAnswerPool = new Set();
  for (const r of ropesRows) {
    const bg = (r.background || "").trim();
    const sit = (r.situation || "").trim();
    const q = (r.question || "").trim();
    const ans = ((r.answers && r.answers.text && r.answers.text[0]) || "").trim();
    if (!bg || !q || !ans) continue;
    if (ans.length <= MAX_ANSWER_CHARS && /[A-Za-z0-9]/.test(ans)) ropesAnswerPool.add(ans);
    if (!ropesByBg.has(bg)) ropesByBg.set(bg, { bg, situations: new Set(), qas: [] });
    const entry = ropesByBg.get(bg);
    if (sit) entry.situations.add(sit);
    entry.qas.push({ id: r.id, question: q, answer: ans });
  }
  const sortedRopesAnswers = [...ropesAnswerPool].sort();

  const ropesCandidates = [];
  for (const [bg, entry] of ropesByBg.entries()) {
    const sits = [...entry.situations];
    const text = `Background: ${bg}\n\n${sits.map((s, i) => `Situation ${i + 1}: ${s}`).join("\n\n")}`;
    const docId = `ropes_ext_${sha256(bg).slice(0, 12)}`;
    ropesCandidates.push({ source: "ropes", docId, titleKey: `ropes:${sha256(canonicalText(bg))}`, text, qas: entry.qas });
  }

  // 3. Build SQuAD candidate pool from squad_dev_v1.1.json + squad_train_v1.1.json
  const squadData = [
    ...JSON.parse(fs.readFileSync(path.join(RAW_DIR, "squad_dev_v1.1.json"), "utf8")).data,
    ...JSON.parse(fs.readFileSync(path.join(RAW_DIR, "squad_train_v1.1.json"), "utf8")).data,
  ];
  const squadAnswerPool = new Set();
  const squadCandidates = [];
  for (const art of squadData) {
    const title = (art.title || "").trim();
    // Group first N paragraphs up to ~3500 chars so each article has rich unique-span QAs
    const paras = [];
    const qas = [];
    let totalLen = 0;
    for (const p of art.paragraphs || []) {
      const ctx = (p.context || "").trim();
      if (!ctx) continue;
      if (totalLen > 0 && totalLen + ctx.length > 3500 && qas.length >= 18) break;
      paras.push(ctx);
      totalLen += ctx.length;
      for (const qa of p.qas || []) {
        const q = (qa.question || "").trim();
        const ans = ((qa.answers && qa.answers[0] && qa.answers[0].text) || "").trim();
        if (ans && ans.length <= MAX_ANSWER_CHARS && /[A-Za-z0-9]/.test(ans)) {
          squadAnswerPool.add(ans);
        }
        if (q && ans) qas.push({ id: qa.id, question: q, answer: ans });
      }
      if (totalLen >= 3500) break;
    }
    const text = paras.join("\n\n");
    const docId = `squad_ext_${sha256(title + ":" + text.slice(0, 200)).slice(0, 12)}`;
    squadCandidates.push({ source: "squad", docId, titleKey: `squad:${canonicalText(title)}`, text, qas });
  }
  const sortedSquadAnswers = [...squadAnswerPool].sort();

  function buildDocEvents(cand, answerPool) {
    const text = cand.text;
    // Deduplicate QAs by question & answer within doc
    const seenQ = new Set();
    const usable = [];
    for (const qa of cand.qas) {
      const q = qa.question.trim();
      const ans = qa.answer.trim();
      if (!ans || !/[?？]$/.test(q)) continue;
      if (ans.length > MAX_ANSWER_CHARS || !/[A-Za-z0-9]/.test(ans)) continue;
      if (countOccurrences(text, ans) !== 1) continue;
      const qKey = normalizeAnswer(q);
      if (seenQ.has(qKey)) continue;
      seenQ.add(qKey);
      usable.push({ probe_id: `${cand.docId}_p_${qa.id || usable.length}`, question: q, answer: ans });
    }
    if (usable.length < 7) return null;

    const built = [];
    for (let idx = 0; idx < usable.length && built.length < MAX_EVENTS_PER_DOC; idx++) {
      const target = usable[idx];
      const qaKey = `${normalizeAnswer(target.question)}|||${normalizeAnswer(target.answer)}`;
      if (acceptedEventQAs.has(qaKey)) {
        audit.rejected_layer4_event_qa_dup[cand.source]++;
        continue;
      }
      const sent = sentenceFor(text, target.answer);
      if (!sent) continue;

      // Deterministic counterfactual replacement
      let replacement = null;
      const startOff = parseInt(sha256(cand.docId + ":" + target.probe_id).slice(0, 8), 16) % answerPool.length;
      for (let k = 0; k < answerPool.length; k++) {
        const c = answerPool[(startOff + k) % answerPool.length];
        if (
          c.toLowerCase() !== target.answer.toLowerCase() &&
          normalizeAnswer(c) !== normalizeAnswer(target.answer) &&
          !text.toLowerCase().includes(c.toLowerCase()) &&
          c.length <= MAX_ANSWER_CHARS
        ) {
          replacement = c;
          break;
        }
      }
      if (!replacement) continue;

      const others = usable.filter(
        (p) =>
          p.probe_id !== target.probe_id &&
          p.answer.toLowerCase() !== target.answer.toLowerCase() &&
          countOccurrences(text, p.answer) === 1
      );
      if (others.length < 6) continue;
      const preserve = others.slice(0, 3);
      const boundary = others.slice(3, 6);

      built.push({
        target,
        sentence: sent,
        replacement,
        preserve,
        boundary,
        qaKey,
      });
    }
    return built.length > 0 ? built : null;
  }

  // Screen ROPES candidates
  const shuffledRopes = seededShuffle(ropesCandidates, rng);
  const acceptedRopes = [];
  for (const cand of shuffledRopes) {
    if (acceptedRopes.length >= TARGET_ROPES_PER_GROUP * TARGET_GROUPS.length + 10) break;
    const dedupInfo = checkDocDedup("ropes", cand.docId, cand.titleKey, cand.text);
    if (!dedupInfo) continue;
    const evs = buildDocEvents(cand, sortedRopesAnswers);
    if (!evs || evs.length < 3) {
      audit.rejected_insufficient_usable_events.ropes++;
      continue;
    }
    registerAcceptedDoc(cand.titleKey, dedupInfo);
    for (const e of evs) acceptedEventQAs.add(e.qaKey);
    acceptedRopes.push({ ...cand, builtEvents: evs });
  }
  audit.accepted_pool.ropes = acceptedRopes.length;

  // Screen SQuAD candidates
  const shuffledSquad = seededShuffle(squadCandidates, rng);
  const acceptedSquad = [];
  for (const cand of shuffledSquad) {
    if (acceptedSquad.length >= TARGET_SQUAD_PER_GROUP * TARGET_GROUPS.length + 10) break;
    const dedupInfo = checkDocDedup("squad", cand.docId, cand.titleKey, cand.text);
    if (!dedupInfo) continue;
    const evs = buildDocEvents(cand, sortedSquadAnswers);
    if (!evs || evs.length < 5) {
      audit.rejected_insufficient_usable_events.squad++;
      continue;
    }
    registerAcceptedDoc(cand.titleKey, dedupInfo);
    for (const e of evs) acceptedEventQAs.add(e.qaKey);
    acceptedSquad.push({ ...cand, builtEvents: evs });
  }
  audit.accepted_pool.squad = acceptedSquad.length;

  console.log(`Accepted pool: ROPES=${acceptedRopes.length}, SQuAD=${acceptedSquad.length}`);
  if (acceptedRopes.length < 20 || acceptedSquad.length < 40) {
    console.error("ERROR: Insufficient unseen documents!", audit);
    process.exit(2);
  }

  // Sort by available events desc so we have plenty of headroom to hit exact 76 events/group
  const selRopes = acceptedRopes.slice(0, 20);
  const selSquad = acceptedSquad.slice(0, 40);

  // Partition into 4 balanced groups (5 ROPES + 10 SQuAD each)
  const finalDocs = [...g1Docs];
  const finalEvents = g1Events.map((e) => ({ ...e, group_id: "g1_orig" }));
  const finalProbes = [...g1Probes];
  const finalKvProbes = [...g1KvProbes];

  const groupManifest = {
    schema: "parameterword.test5x-group-manifest.v1",
    seed: SEED,
    groups: {
      g1_orig: {
        description: "Frozen original full130 TEST split (5 ROPES + 10 SQuAD)",
        doc_count: g1Docs.length,
        event_count: g1Events.length,
        doc_ids: g1DocIds,
        event_ids: g1Events.map((e) => e.event_id),
      },
    },
  };

  for (let gi = 0; gi < TARGET_GROUPS.length; gi++) {
    const gid = TARGET_GROUPS[gi];
    const gRopes = selRopes.slice(gi * 5, (gi + 1) * 5);
    const gSquad = selSquad.slice(gi * 10, (gi + 1) * 10);
    const gDocs = [...gRopes, ...gSquad];

    // Determine per-doc event allocation summing to exactly TARGET_EVENTS_PER_GROUP (76)
    const maxAvail = gDocs.map((d) => d.builtEvents.length);
    const totalAvail = maxAvail.reduce((a, b) => a + b, 0);
    if (totalAvail < TARGET_EVENTS_PER_GROUP) {
      console.error(`ERROR: Group ${gid} only has ${totalAvail} available events (< ${TARGET_EVENTS_PER_GROUP})`);
      process.exit(3);
    }
    const alloc = maxAvail.slice();
    let excess = totalAvail - TARGET_EVENTS_PER_GROUP;
    // Trim evenly from docs with largest allocation (>1)
    while (excess > 0) {
      let maxIdx = -1;
      let maxVal = 1;
      for (let i = 0; i < alloc.length; i++) {
        if (alloc[i] > maxVal) {
          maxVal = alloc[i];
          maxIdx = i;
        }
      }
      if (maxIdx === -1) break;
      alloc[maxIdx]--;
      excess--;
    }

    const gDocIds = [];
    const gEventIds = [];
    for (let di = 0; di < gDocs.length; di++) {
      const d = gDocs[di];
      gDocIds.push(d.docId);
      finalDocs.push({ doc_id: d.docId, text: d.text, group_id: gid, source: d.source });
      const chosen = d.builtEvents.slice(0, alloc[di]);
      for (let ei = 0; ei < chosen.length; ei++) {
        const ev = chosen[ei];
        const eventId = `pw-ext-${gid}-${d.docId.split("_").pop()}-${String(ei).padStart(2, "0")}`;
        gEventIds.push(eventId);
        finalEvents.push({
          event_id: eventId,
          doc_id: d.docId,
          split: "test",
          group_id: gid,
          edit: {
            unit_id: ev.target.probe_id,
            old_answer: ev.target.answer,
            new_answer: ev.replacement,
            statement: `In the updated document, the answer to "${ev.target.question}" is ${ev.replacement}.`,
          },
        });
        finalProbes.push({
          event_id: eventId,
          probe_id: `${eventId}:target:00`,
          kind: "target",
          question: ev.target.question,
          expected_answers: [ev.target.answer],
          source_probe_id: ev.target.probe_id,
        });
        finalKvProbes.push({
          probe_id: ev.target.probe_id,
          doc_id: d.docId,
          metadata: { source_sentence: ev.sentence },
        });
        ev.preserve.forEach((p, idx) => {
          finalProbes.push({
            event_id: eventId,
            probe_id: `${eventId}:preserve:${String(idx + 1).padStart(2, "0")}`,
            kind: "preserve",
            question: p.question,
            expected_answers: [p.answer],
            source_probe_id: p.probe_id,
          });
          finalKvProbes.push({
            probe_id: p.probe_id,
            doc_id: d.docId,
            metadata: { source_sentence: sentenceFor(d.text, p.answer) || "" },
          });
        });
        ev.boundary.forEach((p, idx) => {
          finalProbes.push({
            event_id: eventId,
            probe_id: `${eventId}:boundary:${String(idx + 4).padStart(2, "0")}`,
            kind: "boundary",
            question: p.question,
            expected_answers: [p.answer],
            source_probe_id: p.probe_id,
          });
          finalKvProbes.push({
            probe_id: p.probe_id,
            doc_id: d.docId,
            metadata: { source_sentence: sentenceFor(d.text, p.answer) || "" },
          });
        });
      }
    }

    groupManifest.groups[gid] = {
      description: `Unseen extension group ${gid} (5 ROPES + 10 SQuAD)`,
      doc_count: gDocIds.length,
      event_count: gEventIds.length,
      doc_ids: gDocIds,
      event_ids: gEventIds,
    };
  }

  // Write outputs
  fs.mkdirSync(DS_DIR, { recursive: true });
  const writeJsonl = (fp, arr) => fs.writeFileSync(fp, arr.map((x) => JSON.stringify(x)).join("\n") + "\n", "utf8");
  const docsPath = path.join(DS_DIR, "documents.jsonl");
  const eventsPath = path.join(DS_DIR, "events.jsonl");
  const probesPath = path.join(DS_DIR, "probes.jsonl");
  const kvPath = path.join(DS_DIR, "kv_normalized_probes.jsonl");
  const gmPath = path.join(OUT_DIR, "group_manifest.json");
  const dedupPath = path.join(OUT_DIR, "dedup_audit_receipt.json");
  const receiptPath = path.join(OUT_DIR, "receipt.json");

  writeJsonl(docsPath, finalDocs);
  writeJsonl(eventsPath, finalEvents);
  writeJsonl(probesPath, finalProbes);
  writeJsonl(kvPath, finalKvProbes);
  fs.writeFileSync(gmPath, JSON.stringify(groupManifest, null, 2) + "\n", "utf8");
  fs.writeFileSync(
    dedupPath,
    JSON.stringify(
      {
        schema: "parameterword.test5x-dedup-audit.v1",
        seed: SEED,
        verified_zero_overlap_layers: ["layer1_id_sha256", "layer2_substring_title", "layer3_word_13gram", "layer4_event_qa"],
        ...audit,
      },
      null,
      2
    ) + "\n",
    "utf8"
  );

  const receipt = {
    schema: "parameterword.test5x-corpus-receipt.v1",
    seed: SEED,
    total_documents: finalDocs.length,
    total_events: finalEvents.length,
    total_probes: finalProbes.length,
    total_kv_probes: finalKvProbes.length,
    groups: Object.fromEntries(
      Object.entries(groupManifest.groups).map(([k, v]) => [k, { docs: v.doc_count, events: v.event_count }])
    ),
    files: Object.fromEntries(
      [docsPath, eventsPath, probesPath, kvPath, gmPath, dedupPath].map((fp) => [
        path.basename(fp),
        { bytes: fs.statSync(fp).size, sha256: sha256File(fp) },
      ])
    ),
  };
  fs.writeFileSync(receiptPath, JSON.stringify(receipt, null, 2) + "\n", "utf8");
  console.log(JSON.stringify(receipt, null, 2));
}

main();
