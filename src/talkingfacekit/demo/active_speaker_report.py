"""Standalone HTML report for inspecting experimental active-speaker results."""

from __future__ import annotations

import html
import json
import math
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

from talkingfacekit.active_speaker import ActiveSpeakerResult, ActiveSpeakerScoreWindow
from talkingfacekit.sequence import TalkingFaceSequence
from talkingfacekit.synchronization import SynchronizationResult
from talkingfacekit.visual import VisualResult

_REPORT_TEMPLATE = r"""<!doctype html>
<html lang="es" data-theme="__REPORT_THEME__">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>__REPORT_TITLE__</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #101216;
      --panel: #1a1e24;
      --panel-2: #22272f;
      --text: #f3f5f7;
      --muted: #a7b0bc;
      --line: #353c46;
      --candidate: #f4ba43;
      --keep: #42c68a;
      --speech: #42c68a;
      --repair: #d474f2;
      --rejected: #f06a6a;
      --uncertain: #9aa7b8;
    }
    :root[data-theme=light] {
      color-scheme: light;
      --bg: #f7f5f0;
      --panel: #fffdfa;
      --panel-2: #f7f5f0;
      --text: #352b24;
      --muted: #68594d;
      --line: #ded6ca;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      color: var(--text);
      background: var(--bg);
      font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    header {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 16px;
      padding: 16px 20px;
      border-bottom: 1px solid var(--line);
      background: var(--panel);
    }
    h1, h2 { margin: 0; font-weight: 600; }
    h1 { font-size: 18px; }
    h2 { font-size: 14px; }
    .source-name { color: var(--muted); font-size: 13px; overflow-wrap: anywhere; }
    main {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 290px;
      gap: 14px;
      max-width: 1400px;
      margin: 0 auto;
      padding: 14px;
    }
    .panel {
      overflow: hidden;
      border: 1px solid var(--line);
      border-radius: 10px;
      background: var(--panel);
    }
    .video-wrap { position: relative; line-height: 0; background: #000; }
    video { display: block; width: 100%; height: auto; background: #000; }
    #overlay { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
    .speech-pill {
      position: absolute;
      top: 12px;
      left: 12px;
      padding: 7px 9px;
      border-radius: 6px;
      color: #09140f;
      background: var(--speech);
      font-size: 12px;
      font-weight: 600;
      line-height: 1;
    }
    .speech-pill.inactive { color: var(--text); background: var(--panel-2); }
    .side { padding: 14px; }
    .time {
      margin: 5px 0 14px;
      color: var(--muted);
      font-variant-numeric: tabular-nums;
      font-size: 13px;
    }
    .candidate {
      margin-bottom: 16px;
      padding: 11px;
      border-left: 3px solid var(--candidate);
      border-radius: 5px;
      background: rgb(244 186 67 / 10%);
    }
    .candidate strong { display: block; margin-bottom: 4px; font-size: 14px; }
    .candidate span { color: var(--muted); font-size: 12px; line-height: 1.4; }
    .candidate.rejected {
      border-left-color: var(--rejected);
      background: rgb(240 106 106 / 10%);
    }
    .candidate.keep {
      border-left-color: var(--keep);
      background: rgb(66 198 138 / 10%);
    }
    .candidate.uncertain {
      border-left-color: var(--uncertain);
      background: rgb(154 167 184 / 10%);
    }
    .score-row {
      display: grid;
      grid-template-columns: 10px 1fr auto;
      align-items: center;
      gap: 8px;
      padding: 9px 0;
      border-bottom: 1px solid var(--line);
      font-size: 13px;
    }
    .swatch { width: 9px; height: 9px; border-radius: 50%; }
    .score { font-variant-numeric: tabular-nums; font-weight: 600; }
    .empty { padding: 10px 0; color: var(--muted); font-size: 13px; }
    .note, .issues { color: var(--muted); font-size: 12px; line-height: 1.45; }
    .note { margin: 14px 0 0; }
    .issues { margin: 14px 0 0; padding-top: 12px; border-top: 1px solid var(--line); }
    .timeline { grid-column: 1 / -1; padding: 14px; }
    .timeline-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 8px;
    }
    .legend { display: flex; flex-wrap: wrap; justify-content: flex-end; gap: 11px; }
    .legend-item { display: flex; align-items: center; gap: 5px; color: var(--muted); font-size: 12px; }
    .legend-line { width: 15px; height: 3px; border-radius: 2px; }
    #timeline { display: block; width: 100%; height: 190px; touch-action: manipulation; cursor: crosshair; }
    .timeline-help { margin-top: 7px; color: var(--muted); font-size: 12px; }
    .decision-summary { grid-column: 1 / -1; padding: 14px; }
    .decision-summary-head {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 10px;
    }
    .decision-counts { color: var(--muted); font-size: 12px; }
    .decision-list {
      display: grid;
      gap: 7px;
      max-height: 360px;
      overflow: auto;
    }
    .decision-row {
      display: grid;
      grid-template-columns: minmax(150px, 0.8fr) minmax(130px, 0.7fr) minmax(260px, 2fr);
      gap: 12px;
      width: 100%;
      padding: 9px 11px;
      border: 1px solid var(--line);
      border-left: 4px solid var(--uncertain);
      border-radius: 6px;
      color: var(--text);
      background: var(--panel-2);
      font: inherit;
      text-align: left;
      cursor: pointer;
    }
    .decision-row:hover, .decision-row:focus-visible { border-color: var(--text); }
    .decision-row.keep { border-left-color: var(--keep); }
    .decision-row.discard { border-left-color: var(--rejected); }
    .decision-row.review { border-left-color: var(--uncertain); }
    .decision-primary { font-size: 13px; font-weight: 700; }
    .decision-interval { font-size: 13px; font-variant-numeric: tabular-nums; }
    .decision-evidence { color: var(--muted); font-size: 12px; line-height: 1.35; }
    @media (max-width: 820px) {
      header { align-items: flex-start; flex-direction: column; }
      main { grid-template-columns: 1fr; }
      .timeline { grid-column: 1; }
      .decision-summary { grid-column: 1; }
      .timeline-head { align-items: flex-start; flex-direction: column; }
      .legend { justify-content: flex-start; }
      .decision-summary-head { align-items: flex-start; flex-direction: column; }
      .decision-row { grid-template-columns: 1fr; gap: 4px; }
    }
  </style>
</head>
<body>
  <header>
    <h1>TalkingFaceKit · Active speaker report</h1>
    <div class="source-name" id="source-name"></div>
  </header>
  <main>
    <section class="panel" aria-label="Video con detecciones superpuestas">
      <div class="video-wrap">
        <video id="video" controls preload="metadata"></video>
        <canvas id="overlay" aria-label="Bounding boxes de rostros"></canvas>
        <div class="speech-pill inactive" id="speech-pill">Fuera del intervalo analizado</div>
      </div>
    </section>
    <aside class="panel side" aria-label="Evidencia del instante actual">
      <h2>Instante actual</h2>
      <div class="time" id="current-time">—</div>
      <div class="candidate" id="segment-decision">
        <strong id="candidate-title">Sin candidato</strong>
        <span id="candidate-detail">Reproducí el video para inspeccionar la decisión preliminar.</span>
      </div>
      <h2>Raw scores</h2>
      <div id="score-list" aria-live="polite"></div>
      <p class="note">“Top candidate” significa únicamente que ese rostro tiene el raw score más alto durante una ventana con voz. Y/P/R son yaw, pitch y roll de la cabeza en grados. El filtro visual, cuando está habilitado, evalúa orientación, tamaño y encuadre. Q sigue siendo diagnóstico. No se mide mirada ocular, nitidez ni oclusión.</p>
      <p class="issues" id="issues"></p>
    </aside>
    <section class="panel timeline" aria-label="Timeline de scores y voz">
      <div class="timeline-head">
        <h2>Timeline sincronizada</h2>
        <div class="legend" id="legend"></div>
      </div>
      <canvas id="timeline" role="img" aria-label="Raw scores por rostro, intervalos de voz, cortes de plano, reparaciones de audio y posición actual"></canvas>
      <div class="timeline-help">Hacé click para saltar a ese instante. Fondo verde: voz; líneas celestes: cortes; violetas: reparaciones de audio. Bandas de abajo hacia arriba: decisión instantánea, continuidad y sincronía, y selección con filtro visual cuando está habilitado.</div>
    </section>
    <section class="panel decision-summary" aria-label="Resumen de decisiones por segmento">
      <div class="decision-summary-head">
        <h2>Decisiones por segmento</h2>
        <div class="decision-counts" id="decision-counts"></div>
      </div>
      <div class="decision-list" id="decision-list"></div>
      <div class="timeline-help">Verde significa conservar en esta etapa; rojo, descartar; gris, revisar. Hacé click en una fila para saltar al comienzo del segmento.</div>
    </section>
    <section class="panel decision-summary" id="sync-panel" hidden>
      <h2>Sincronización de voz y labios</h2>
      <p class="note" id="sync-note"></p>
      <div class="decision-list" id="sync-windows"></div>
    </section>
    <section class="panel decision-summary" id="visual-panel" hidden>
      <h2>Orientación, tamaño y encuadre</h2>
      <p class="note" id="visual-note"></p>
      <p class="note" id="visual-current"></p>
      <div class="decision-list" id="visual-decisions"></div>
    </section>
  </main>
  <script>
    "use strict";
    const REPORT = __REPORT_DATA__;
    const COLORS = ["#66a6ff", "#f4ba43", "#e378b5", "#7ed7c4", "#ad8cff", "#ff8c69"];
    const video = document.getElementById("video");
    const overlay = document.getElementById("overlay");
    const timeline = document.getElementById("timeline");
    const overlayContext = overlay.getContext("2d");
    const timelineContext = timeline.getContext("2d");
    const palette = getComputedStyle(document.documentElement);
    const muted = palette.getPropertyValue("--muted").trim();
    const speechPill = document.getElementById("speech-pill");
    const scoreList = document.getElementById("score-list");
    const segmentDecision = document.getElementById("segment-decision");
    const candidateTitle = document.getElementById("candidate-title");
    const candidateDetail = document.getElementById("candidate-detail");
    const currentTimeLabel = document.getElementById("current-time");
    const decisionCounts = document.getElementById("decision-counts");
    const decisionList = document.getElementById("decision-list");
    let lastSideSignature = "";

    document.getElementById("source-name").textContent =
      `${REPORT.video.name} · ${REPORT.backend.name} ${REPORT.backend.version}`;
    document.getElementById("issues").textContent = REPORT.issues.length
      ? `Issues: ${REPORT.issues.join(", ")}`
      : "Issues: none";
    video.src = REPORT.video.url;

    function colorForFace(faceId) {
      const index = REPORT.faceIds.indexOf(faceId);
      return COLORS[(index < 0 ? 0 : index) % COLORS.length];
    }

    function formatTime(seconds) {
      if (!Number.isFinite(seconds)) return "—";
      const minutes = Math.floor(seconds / 60);
      const remaining = seconds - minutes * 60;
      return `${String(minutes).padStart(2, "0")}:${remaining.toFixed(2).padStart(5, "0")}`;
    }

    function formatScore(score) {
      return `${score >= 0 ? "+" : ""}${score.toFixed(3)}`;
    }

    function formatReasons(reasons) {
      const labels = {
        no_speech: "sin habla",
        no_visible_face: "sin rostro visible",
        multiple_visible_faces: "varios rostros visibles",
        face_identity_changed: "cambio de identidad visible",
        no_active_speaker_score: "sin score de active speaker",
        non_positive_active_speaker_score: "score de active speaker no positivo",
        active_speaker_score_below_threshold: `puntaje de hablante insuficiente (debe superar ${formatScore(REPORT.minimumRawScore)})`,
        non_positive_speaker_context: "el contexto de 1 s contradice al candidato breve",
        single_visible_face: "un solo rostro visible",
        positive_raw_active_speaker_score: "score crudo positivo",
        structural_policy_passed: "pasó duración, cobertura y estabilidad",
        candidate_too_short: "segmento demasiado corto",
        insufficient_face_coverage: "cobertura de rostro insuficiente",
        unstable_face_visibility: "visibilidad del rostro inestable",
        audio_video_offset: "desfase audiovisual confirmado",
        synchronization_passed: "pasó la verificación de sincronía",
        synchronization_not_verified: "sincronía no verificable: excluido de selección automática",
        inconsistent_audio_video_offsets: "el desfase cambia entre ventanas",
        sync_low_confidence: "confianza de sincronía insuficiente",
        sync_search_boundary: "óptimo en el límite del rango: desfase no confirmado",
        sync_window_too_short: "ventana demasiado corta para medir sincronía",
        sync_insufficient_evidence: "evidencia de sincronía insuficiente",
        sync_audio_timeline_discontinuity: "discontinuidad en timestamps de audio",
        sync_audio_incomplete: "audio incompleto",
        sync_audio_format_changed: "cambió el formato de audio",
        sync_face_track_missing: "falta el track de la cara",
        sync_face_track_gap: "faltan detecciones de la cara",
        sync_face_outside_frame: "cara fuera del cuadro",
        sync_video_missing: "faltan frames de video",
        sync_video_timestamp_gap: "faltan frames cercanos al tiempo esperado",
        visual_policy_passed: "pasó orientación, tamaño y encuadre",
        head_yaw_exceeded: "giro lateral de cabeza fuera de tolerancia",
        head_pitch_exceeded: "inclinación vertical de cabeza fuera de tolerancia",
        head_roll_exceeded: "inclinación hacia el hombro fuera de tolerancia",
        face_too_small_pixels: "rostro con resolución insuficiente",
        face_too_small_relative: "rostro demasiado pequeño en el encuadre",
        face_clipped: "rostro recortado por el borde",
        visual_pose_unavailable: "pose no medible",
        visual_face_evidence_missing: "faltan observaciones visuales",
        visual_evidence_insufficient: "cobertura de evidencia visual insuficiente",
        visual_passing_fraction_insufficient: "demasiado tiempo fuera de tolerancia visual",
        visual_segment_too_short: "tramo visual restante demasiado corto",
        brief_visual_gap_tolerated: "interrupción visual breve tolerada"
      };
      return reasons.map(reason => labels[reason] || reason).join(" · ");
    }

    function containingInterval(intervals, sourceTime) {
      let low = 0;
      let high = intervals.length - 1;
      while (low <= high) {
        const middle = Math.floor((low + high) / 2);
        const interval = intervals[middle];
        if (sourceTime < interval[0]) high = middle - 1;
        else if (sourceTime >= interval[1]) low = middle + 1;
        else return interval;
      }
      return null;
    }

    function speakerContextText(start, end, faceId, reasons) {
      if (!reasons.includes("non_positive_speaker_context")) return "";
      const first = containingInterval(REPORT.contextScoreWindows, start + 1e-6);
      const last = containingInterval(REPORT.contextScoreWindows, end - 1e-6);
      const scores = [...new Set([first, last])].flatMap(window => {
        const score = window?.[2].find(item => item[0] === faceId)?.[1];
        return score == null ? [] : [`${formatTime(window[0])}–${formatTime(window[1])} (${formatScore(score)})`];
      });
      return scores.length ? ` · contexto ASD ${scores.join(", ")}` : "";
    }

    function nearestFaceFrame(sourceTime) {
      const frames = REPORT.faceFrames;
      if (!frames.length) return null;
      let low = 0;
      let high = frames.length - 1;
      while (low <= high) {
        const middle = Math.floor((low + high) / 2);
        if (frames[middle][0] < sourceTime) low = middle + 1;
        else high = middle - 1;
      }
      const candidates = [];
      if (low < frames.length) candidates.push(frames[low]);
      if (low > 0) candidates.push(frames[low - 1]);
      if (!candidates.length) return null;
      const closest = candidates.reduce((best, frame) =>
        Math.abs(frame[0] - sourceTime) < Math.abs(best[0] - sourceTime) ? frame : best
      );
      return Math.abs(closest[0] - sourceTime) <= REPORT.faceFrameTolerance ? closest : null;
    }

    function currentEvidence(sourceTime) {
      const scoreWindow = containingInterval(REPORT.scoreWindows, sourceTime);
      const speech = containingInterval(REPORT.speechIntervals, sourceTime);
      const preliminarySegment = containingInterval(REPORT.preliminarySegments, sourceTime);
      const candidateRun = containingInterval(REPORT.candidateRuns, sourceTime);
      const syncDecision = (REPORT.synchronization?.decisions || []).find(item => item.source_start_seconds <= sourceTime && sourceTime < item.source_end_seconds);
      const visualDecision = (REPORT.visualFilter?.decisions || []).find(item => item.source_start_seconds <= sourceTime && sourceTime < item.source_end_seconds);
      const visualWindow = (REPORT.visualFilter?.windows || []).find(item => item.source_start_seconds <= sourceTime && sourceTime < item.source_end_seconds);
      const scores = scoreWindow ? scoreWindow[2] : [];
      const speechActive = speech !== null && speech[2] !== "rejected";
      let candidate = null;
      if (speechActive && scores.length) {
        candidate = scores.reduce((best, item) => item[1] > best[1] ? item : best);
      }
      return {
        scoreWindow, speech, preliminarySegment, candidateRun, syncDecision, visualDecision, visualWindow, scores, speechActive, candidate
      };
    }

    function sizeOverlay() {
      const width = video.videoWidth || REPORT.video.width;
      const height = video.videoHeight || REPORT.video.height;
      if (overlay.width !== width || overlay.height !== height) {
        overlay.width = width;
        overlay.height = height;
      }
    }

    function drawOverlay(sourceTime, evidence) {
      sizeOverlay();
      overlayContext.clearRect(0, 0, overlay.width, overlay.height);
      const frame = nearestFaceFrame(sourceTime);
      if (!frame) return;
      const lineWidth = Math.max(2, overlay.width / 480);
      const fontSize = Math.max(14, Math.round(overlay.width / 55));
      overlayContext.font = `600 ${fontSize}px ui-sans-serif, sans-serif`;
      overlayContext.textBaseline = "top";
      for (const face of frame[1]) {
        const [faceId, x, y, width, height, yaw, pitch, roll, quality] = face;
        const color = colorForFace(faceId);
        const isCandidate = evidence.candidate !== null && evidence.candidate[0] === faceId;
        overlayContext.strokeStyle = isCandidate ? "#f4ba43" : color;
        overlayContext.lineWidth = isCandidate ? lineWidth * 2 : lineWidth;
        overlayContext.strokeRect(x, y, width, height);
        const scoreItem = evidence.scores.find(item => item[0] === faceId);
        const scoreLabel = scoreItem
          ? `Face ${faceId} · ${formatScore(scoreItem[1])}${isCandidate ? " · top" : ""}`
          : `Face ${faceId} · no score`;
        const visualLabel = `Y/P/R ${yaw.toFixed(1)}/${pitch.toFixed(1)}/${roll.toFixed(1)}° · Q ${quality.toFixed(3)}`;
        const scoreMetrics = overlayContext.measureText(scoreLabel);
        const visualMetrics = overlayContext.measureText(visualLabel);
        const padding = Math.max(4, Math.round(fontSize * 0.32));
        const labelWidth = Math.max(scoreMetrics.width, visualMetrics.width);
        const labelHeight = fontSize * 2 + padding * 3;
        const labelY = Math.max(0, y - labelHeight);
        overlayContext.fillStyle = isCandidate ? "#f4ba43" : color;
        overlayContext.fillRect(x, labelY, labelWidth + padding * 2, labelHeight);
        overlayContext.fillStyle = "#101216";
        overlayContext.fillText(scoreLabel, x + padding, labelY + padding);
        overlayContext.fillText(visualLabel, x + padding, labelY + padding * 2 + fontSize);
      }
    }

    function updateSide(sourceTime, evidence) {
      const signature = JSON.stringify([
        Math.floor(sourceTime * 10), evidence.speech, evidence.preliminarySegment,
        evidence.candidateRun, evidence.syncDecision, evidence.visualDecision, evidence.visualWindow, evidence.scores
      ]);
      if (signature === lastSideSignature) return;
      lastSideSignature = signature;
      currentTimeLabel.textContent = `${formatTime(sourceTime)} · source time`;
      const inside = sourceTime >= REPORT.interval.start && sourceTime < REPORT.interval.end;
      segmentDecision.classList.remove("rejected", "uncertain", "keep");
      if (!inside) {
        speechPill.textContent = "Fuera del intervalo analizado";
        speechPill.classList.add("inactive");
        candidateTitle.textContent = "Sin candidato";
        candidateDetail.textContent = "Este instante no forma parte del análisis.";
      } else {
        if (evidence.speechActive) {
          speechPill.textContent = `Speech ${evidence.speech[2]}`;
          speechPill.classList.remove("inactive");
        } else {
          speechPill.textContent = evidence.speech ? `Speech ${evidence.speech[2]}` : "No speech";
          speechPill.classList.add("inactive");
        }
        if (evidence.candidateRun) {
          const run = evidence.candidateRun;
          const status = run[2];
          const bridgedGap = containingInterval(run[13], sourceTime);
          segmentDecision.classList.add(status === "candidate" ? "keep" : "rejected");
          const finalDecision = status === "candidate" ? "CONSERVAR" : "DESCARTAR";
          candidateTitle.textContent = bridgedGap
            ? `${finalDecision} POR CONTINUIDAD · Face ${run[3]}`
            : `${finalDecision} · Face ${run[3]}`;
          const instantaneous = bridgedGap && evidence.preliminarySegment
            ? ` · evidencia instantánea: ${formatReasons(evidence.preliminarySegment[4])}`
            : "";
          const bridgeSummary = run[13].length
            ? ` · puentes ${run[13].length} (${run[13].reduce((total, gap) => total + gap[1] - gap[0], 0).toFixed(2)}s)`
            : "";
          candidateDetail.textContent = `${formatReasons(run[4])}${instantaneous}${bridgeSummary} · duración ${run[5].toFixed(2)}s (mín. ${REPORT.candidatePolicy.minimumDurationSeconds.toFixed(2)}s) · cobertura ${(run[6] * 100).toFixed(1)}% (${run[11]}/${run[12]}, mín. ${(REPORT.candidatePolicy.minimumFaceCoverage * 100).toFixed(1)}%) · hueco máx. ${run[7].toFixed(3)}s (límite ${REPORT.candidatePolicy.maximumFaceGapSeconds.toFixed(3)}s)`;
          candidateDetail.textContent += speakerContextText(run[0], run[1], run[3], run[4]);
          if (evidence.syncDecision) {
            const sync = evidence.syncDecision;
            segmentDecision.classList.remove("keep", "rejected", "uncertain");
            segmentDecision.classList.add(sync.status === "candidate" ? "keep" : sync.status === "rejected" ? "rejected" : "uncertain");
            candidateTitle.textContent = `${sync.status === "candidate" ? "CANDIDATO CON SINCRONÍA VERIFICADA" : sync.status === "rejected" ? "DESCARTAR POR DESFASE" : "REVISAR SINCRONÍA"} · Face ${run[3]}`;
            candidateDetail.textContent += ` · ${formatReasons(sync.reason_codes)}${sync.estimated_offset_seconds === null ? "" : ` · offset ${(sync.estimated_offset_seconds * 1000).toFixed(0)} ms (positivo = audio atrasado)`}`;
          }
          if (evidence.visualDecision?.metrics) {
            const visual = evidence.visualDecision;
            segmentDecision.classList.remove("keep", "rejected", "uncertain");
            segmentDecision.classList.add(visual.status === "candidate" ? "keep" : visual.status === "rejected" ? "rejected" : "uncertain");
            candidateTitle.textContent = `${visual.status === "candidate" ? "CONSERVAR CON FILTRO VISUAL" : visual.status === "rejected" ? "DESCARTAR POR FILTRO VISUAL" : "REVISAR EVIDENCIA VISUAL"} · Face ${run[3]}`;
            candidateDetail.textContent += ` · ${formatReasons(visual.reason_codes)} · ${visualMetricsText(visual.metrics)}`;
          }
        } else if (evidence.preliminarySegment) {
          const segment = evidence.preliminarySegment;
          const status = segment[2];
          const faceId = segment[3];
          if (status !== "candidate") segmentDecision.classList.add(status);
          const decisionLabel = status === "rejected"
            ? "DESCARTAR"
            : status === "uncertain" ? "REVISAR" : "CANDIDATO PRELIMINAR";
          candidateTitle.textContent = `${decisionLabel}${faceId === null ? "" : ` · Face ${faceId}`}`;
          candidateDetail.textContent = formatReasons(segment[4]);
        } else {
          segmentDecision.classList.add("uncertain");
          candidateTitle.textContent = "Sin evaluación preliminar";
          candidateDetail.textContent = "No hay una ventana de score disponible en este instante.";
        }
      }

      if (REPORT.visualFilter) {
        const frame = nearestFaceFrame(sourceTime);
        const face = frame?.[1].find(item => item[0] === evidence.visualDecision?.face_id);
        document.getElementById("visual-current").textContent =
          `${formatTime(sourceTime)} · ${evidence.visualWindow ? formatReasons(evidence.visualWindow.reason_codes) : "Sin medición visual en este instante"}${face ? ` · Y/P/R ${face[5].toFixed(1)}/${face[6].toFixed(1)}/${face[7].toFixed(1)}° · rostro ${Math.min(face[3], face[4]).toFixed(0)} px · ancho ${(100 * Math.max(0, Math.min(REPORT.video.width, face[1] + face[3]) - Math.max(0, face[1])) / REPORT.video.width).toFixed(1)}%` : ""}`;
      }

      scoreList.replaceChildren();
      if (!evidence.scores.length) {
        const empty = document.createElement("div");
        empty.className = "empty";
        empty.textContent = "No hay scores para esta ventana.";
        scoreList.appendChild(empty);
        return;
      }
      for (const [faceId, score] of evidence.scores) {
        const row = document.createElement("div");
        row.className = "score-row";
        const swatch = document.createElement("span");
        swatch.className = "swatch";
        swatch.style.background = colorForFace(faceId);
        const name = document.createElement("span");
        name.textContent = `Face ${faceId}`;
        const value = document.createElement("span");
        value.className = "score";
        value.textContent = formatScore(score);
        row.append(swatch, name, value);
        scoreList.appendChild(row);
      }
    }

    function timelineGeometry() {
      const rect = timeline.getBoundingClientRect();
      const ratio = window.devicePixelRatio || 1;
      const width = Math.max(320, rect.width);
      const height = 190;
      const pixelWidth = Math.round(width * ratio);
      const pixelHeight = Math.round(height * ratio);
      if (timeline.width !== pixelWidth || timeline.height !== pixelHeight) {
        timeline.width = pixelWidth;
        timeline.height = pixelHeight;
      }
      timelineContext.setTransform(ratio, 0, 0, ratio, 0, 0);
      return { width, height, left: 45, right: 12, top: 12, bottom: 28 };
    }

    function drawTimeline(sourceTime) {
      const geometry = timelineGeometry();
      const { width, height, left, right, top, bottom } = geometry;
      const plotWidth = width - left - right;
      const plotHeight = height - top - bottom;
      const duration = REPORT.interval.end - REPORT.interval.start;
      const x = value => left + ((value - REPORT.interval.start) / duration) * plotWidth;
      let minimum = 0;
      let maximum = 0;
      let hasScores = false;
      for (const scoreWindow of REPORT.scoreWindows) {
        for (const item of scoreWindow[2]) {
          minimum = Math.min(minimum, item[1]);
          maximum = Math.max(maximum, item[1]);
          hasScores = true;
        }
      }
      if (!hasScores) { minimum = -1; maximum = 1; }
      if (maximum - minimum < 0.1) { minimum -= 0.5; maximum += 0.5; }
      const padding = (maximum - minimum) * 0.08;
      minimum -= padding;
      maximum += padding;
      const y = value => top + ((maximum - value) / (maximum - minimum)) * plotHeight;

      timelineContext.clearRect(0, 0, width, height);
      for (const interval of REPORT.speechIntervals) {
        if (interval[2] === "rejected") continue;
        timelineContext.fillStyle = "rgb(66 198 138 / 14%)";
        timelineContext.fillRect(x(interval[0]), top, x(interval[1]) - x(interval[0]), plotHeight);
      }
      for (const segment of REPORT.preliminarySegments) {
        const color = segment[2] === "candidate"
          ? "#f4ba43"
          : segment[2] === "rejected" ? "#f06a6a" : "#9aa7b8";
        timelineContext.fillStyle = color;
        timelineContext.fillRect(x(segment[0]), top + plotHeight - 7, x(segment[1]) - x(segment[0]), 7);
      }
      for (const run of REPORT.candidateRuns) {
        const sync = (REPORT.synchronization?.decisions || []).find(item => Math.abs(item.source_start_seconds - run[0]) < 1e-6 && item.face_id === run[3]);
        const status = sync?.status || run[2];
        timelineContext.fillStyle = status === "candidate" ? "#42c68a" : status === "uncertain" ? "#9aa7b8" : "#f06a6a";
        timelineContext.fillRect(x(run[0]), top + plotHeight - 16, x(run[1]) - x(run[0]), 7);
      }
      for (const item of REPORT.visualFilter?.decisions || []) {
        timelineContext.fillStyle = item.status === "candidate" ? "#42c68a" : item.status === "uncertain" ? "#9aa7b8" : "#f06a6a";
        timelineContext.fillRect(x(item.source_start_seconds), top + plotHeight - 25, x(item.source_end_seconds) - x(item.source_start_seconds), 7);
      }
      timelineContext.strokeStyle = palette.getPropertyValue("--line").trim();
      timelineContext.lineWidth = 1;
      timelineContext.fillStyle = muted;
      timelineContext.font = "12px ui-sans-serif, sans-serif";
      timelineContext.textAlign = "right";
      timelineContext.textBaseline = "middle";
      for (let index = 0; index < 4; index += 1) {
        const value = maximum - ((maximum - minimum) * index) / 3;
        const lineY = y(value);
        timelineContext.beginPath();
        timelineContext.moveTo(left, lineY);
        timelineContext.lineTo(width - right, lineY);
        timelineContext.stroke();
        timelineContext.fillText(value.toFixed(1), left - 7, lineY);
      }
      for (const repair of REPORT.repairs) {
        timelineContext.fillStyle = "#d474f2";
        timelineContext.fillRect(x(repair[1]) - 1, top, 3, plotHeight);
      }
      for (const faceId of REPORT.faceIds) {
        timelineContext.strokeStyle = colorForFace(faceId);
        timelineContext.lineWidth = 2;
        timelineContext.beginPath();
        let drawing = false;
        for (const scoreWindow of REPORT.scoreWindows) {
          const item = scoreWindow[2].find(entry => entry[0] === faceId);
          if (!item) { drawing = false; continue; }
          const startX = x(scoreWindow[0]);
          const endX = x(scoreWindow[1]);
          const scoreY = y(item[1]);
          if (!drawing) timelineContext.moveTo(startX, scoreY);
          else timelineContext.lineTo(startX, scoreY);
          timelineContext.lineTo(endX, scoreY);
          drawing = true;
        }
        timelineContext.stroke();
      }
      for (const boundary of REPORT.shotBoundaries) {
        timelineContext.fillStyle = "#45d6e8";
        timelineContext.fillRect(x(boundary) - 1, top, 2, plotHeight);
      }
      const clampedTime = Math.max(REPORT.interval.start, Math.min(REPORT.interval.end, sourceTime));
      timelineContext.strokeStyle = palette.getPropertyValue("--text").trim();
      timelineContext.lineWidth = 1.5;
      timelineContext.beginPath();
      timelineContext.moveTo(x(clampedTime), top);
      timelineContext.lineTo(x(clampedTime), top + plotHeight);
      timelineContext.stroke();
      timelineContext.fillStyle = muted;
      timelineContext.textAlign = "left";
      timelineContext.textBaseline = "top";
      timelineContext.fillText(formatTime(REPORT.interval.start), left, height - bottom + 8);
      timelineContext.textAlign = "right";
      timelineContext.fillText(formatTime(REPORT.interval.end), width - right, height - bottom + 8);
    }

    function render() {
      const sourceTime = Number.isFinite(video.currentTime) ? video.currentTime : REPORT.interval.start;
      const evidence = currentEvidence(sourceTime);
      drawOverlay(sourceTime, evidence);
      updateSide(sourceTime, evidence);
      drawTimeline(sourceTime);
      if (!video.paused && !video.ended) window.requestAnimationFrame(render);
    }

    function finalDecisions() {
      const decisions = REPORT.visualFilter ? REPORT.visualFilter.decisions.map(item => ({
        start: item.source_start_seconds, end: item.source_end_seconds,
        decision: item.status === "candidate" ? "keep" : item.status === "uncertain" ? "review" : "discard",
        faceId: item.face_id, reasons: item.reason_codes,
        duration: item.source_end_seconds - item.source_start_seconds,
        coverage: null, maximumGap: null, observedCount: null, expectedCount: null,
        bridgedGaps: item.tolerated_gap_intervals, kind: "run", visualMetrics: item.metrics
      })) : REPORT.candidateRuns.map(run => {
        const sync = (REPORT.synchronization?.decisions || []).find(item => Math.abs(item.source_start_seconds - run[0]) < 1e-6 && item.face_id === run[3]);
        const status = sync?.status || run[2];
        return ({
        start: run[0],
        end: run[1],
        decision: status === "candidate" ? "keep" : status === "uncertain" ? "review" : "discard",
        faceId: run[3],
        reasons: [...run[4], ...(sync?.reason_codes || [])],
        duration: run[5],
        coverage: run[6],
        maximumGap: run[7],
        observedCount: run[11],
        expectedCount: run[12],
        bridgedGaps: run[13],
        kind: "run"
      }); });
      for (const segment of REPORT.preliminarySegments) {
        if (segment[2] === "candidate") {
          const middle = (segment[0] + segment[1]) / 2;
          if (containingInterval(REPORT.candidateRuns, middle)) continue;
        }
        decisions.push({
          start: segment[0],
          end: segment[1],
          decision: segment[2] === "rejected" ? "discard" : "review",
          faceId: segment[3],
          reasons: segment[4],
          duration: segment[1] - segment[0],
          coverage: null,
          maximumGap: null,
          observedCount: null,
          expectedCount: null,
          bridgedGaps: [],
          kind: "preliminary"
        });
      }
      decisions.sort((left, right) => left.start - right.start || left.end - right.end);

      const merged = [];
      for (const decision of decisions) {
        const previous = merged[merged.length - 1];
        const samePreliminaryDecision = previous
          && previous.kind === "preliminary"
          && decision.kind === "preliminary"
          && previous.decision === decision.decision
          && previous.faceId === decision.faceId
          && previous.reasons.join("|") === decision.reasons.join("|")
          && Math.abs(previous.end - decision.start) <= 1e-6;
        if (samePreliminaryDecision) {
          previous.end = decision.end;
          previous.duration = previous.end - previous.start;
        } else {
          merged.push(decision);
        }
      }
      return merged;
    }

    function buildDecisionSummary() {
      const decisions = finalDecisions();
      const keepCount = decisions.filter(item => item.decision === "keep").length;
      const discardCount = decisions.filter(item => item.decision === "discard").length;
      const reviewCount = decisions.filter(item => item.decision === "review").length;
      decisionCounts.textContent = `${keepCount} conservar · ${discardCount} descartar · ${reviewCount} revisar`;

      if (!decisions.length) {
        const empty = document.createElement("div");
        empty.className = "empty";
        empty.textContent = "No hay regiones evaluadas.";
        decisionList.appendChild(empty);
        return;
      }
      for (const decision of decisions) {
        const row = document.createElement("button");
        row.type = "button";
        row.className = `decision-row ${decision.decision}`;
        const primary = document.createElement("span");
        primary.className = "decision-primary";
        const label = decision.decision === "keep"
          ? "CONSERVAR"
          : decision.decision === "discard" ? "DESCARTAR" : "REVISAR";
        const stage = decision.kind === "run" ? "FINAL" : "INSTANTÁNEO";
        primary.textContent = `${stage}: ${label}${decision.faceId === null ? "" : ` · Face ${decision.faceId}`}`;
        const interval = document.createElement("span");
        interval.className = "decision-interval";
        interval.textContent = `${formatTime(decision.start)} – ${formatTime(decision.end)} · ${decision.duration.toFixed(2)}s`;
        const evidence = document.createElement("span");
        evidence.className = "decision-evidence";
        const metrics = decision.coverage === null
          ? ""
          : ` · cobertura ${(decision.coverage * 100).toFixed(1)}% (${decision.observedCount}/${decision.expectedCount}) · hueco máx. ${decision.maximumGap.toFixed(3)}s${decision.bridgedGaps.length ? ` · puentes ${decision.bridgedGaps.map(gap => `${formatTime(gap[0])}–${formatTime(gap[1])}`).join(", ")}` : ""}`;
        evidence.textContent = `${formatReasons(decision.reasons)}${metrics}${decision.visualMetrics ? ` · ${visualMetricsText(decision.visualMetrics)}` : ""}`;
        evidence.textContent += speakerContextText(decision.start, decision.end, decision.faceId, decision.reasons);
        row.append(primary, interval, evidence);
        row.addEventListener("click", () => {
          video.currentTime = decision.start;
          render();
          video.scrollIntoView({ behavior: "smooth", block: "center" });
        });
        decisionList.appendChild(row);
      }
    }

    function buildLegend() {
      const legend = document.getElementById("legend");
      for (const [label, color] of [
        ["Conservar", "#42c68a"],
        ["Descartar", "#f06a6a"],
        ["Revisar", "#9aa7b8"]
      ]) {
        const item = document.createElement("span");
        item.className = "legend-item";
        const line = document.createElement("span");
        line.className = "legend-line";
        line.style.background = color;
        item.append(line, label);
        legend.appendChild(item);
      }
      for (const faceId of REPORT.faceIds) {
        const item = document.createElement("span");
        item.className = "legend-item";
        const line = document.createElement("span");
        line.className = "legend-line";
        line.style.background = colorForFace(faceId);
        item.append(line, `Face ${faceId}`);
        legend.appendChild(item);
      }
      if (REPORT.repairs.length) {
        const item = document.createElement("span");
        item.className = "legend-item";
        const line = document.createElement("span");
        line.className = "legend-line";
        line.style.background = "#d474f2";
        item.append(line, "Audio repair");
        legend.appendChild(item);
      }
      if (REPORT.shotBoundaries.length) {
        const item = document.createElement("span");
        item.className = "legend-item";
        const line = document.createElement("span");
        line.className = "legend-line";
        line.style.background = "#45d6e8";
        item.append(line, "Scene cut");
        legend.appendChild(item);
      }
    }

    function buildSynchronizationSummary() {
      const sync = REPORT.synchronization;
      if (!sync) return;
      document.getElementById("sync-panel").hidden = false;
      // Results saved before expected_offset_seconds existed were centered on zero.
      const expectedMs = (sync.policy.expected_offset_seconds ?? 0) * 1000;
      const center = Math.abs(expectedMs) < 0.5 ? "" : `${expectedMs > 0 ? "+" : ""}${expectedMs.toFixed(0)} `;
      document.getElementById("sync-note").textContent = `${sync.backend} · ${sync.elapsed_seconds.toFixed(2)} s de verificación · tolerancia ${center}±${(sync.policy.tolerance_seconds * 1000).toFixed(0)} ms · confianza mínima ${sync.policy.minimum_confidence}. Offset positivo: audio atrasado. Los casos inciertos quedan fuera de la selección automática. La etapa visual se informa por separado; mirada ocular y calidad de imagen no se certifican.`;
      const list = document.getElementById("sync-windows");
      for (const item of sync.windows) {
        const row = document.createElement("button");
        row.type = "button";
        row.className = `decision-row ${item.status === "synchronized" ? "keep" : item.status === "offset_detected" ? "discard" : "review"}`;
        const offset = item.estimated_offset_seconds === null ? "sin medición" : `${(item.estimated_offset_seconds * 1000).toFixed(0)} ms`;
        const confidence = item.confidence === null ? "—" : item.confidence.toFixed(2);
        const primary = document.createElement("span");
        primary.className = "decision-primary";
        primary.textContent = `${item.status === "synchronized" ? "SINCRONÍA VERIFICADA" : item.status === "offset_detected" ? "DESFASE CONFIRMADO" : "REVISAR"} · Face ${item.face_id}`;
        const interval = document.createElement("span");
        interval.className = "decision-interval";
        interval.textContent = `${formatTime(item.source_start_seconds)} – ${formatTime(item.source_end_seconds)}`;
        const evidence = document.createElement("span");
        evidence.className = "decision-evidence";
        evidence.textContent = `${offset}${item.status === "uncertain" && item.estimated_offset_seconds !== null ? " (no confirmado)" : ""} · confianza ${confidence} · ${formatReasons(item.reason_codes)}`;
        row.append(primary, interval, evidence);
        row.addEventListener("click", () => {video.currentTime = item.source_start_seconds; render();});
        list.append(row);
      }
    }

    function visualMetricsText(metrics) {
      const pose = metrics.maximum_absolute_yaw_pitch_roll_degrees;
      return `tiempo dentro de tolerancia ${(metrics.passing_fraction * 100).toFixed(1)}% · medido ${(metrics.observed_fraction * 100).toFixed(1)}%${pose ? ` · |Y/P/R| máx. ${pose.map(value => value.toFixed(1)).join("/")}°` : ""}${metrics.minimum_face_size_pixels === null ? "" : ` · tamaño mín. ${metrics.minimum_face_size_pixels.toFixed(0)} px · ancho mín. ${(metrics.minimum_face_width_fraction * 100).toFixed(1)}% · recorte máx. ${(metrics.maximum_clipped_fraction * 100).toFixed(1)}%`}`;
    }

    function buildVisualSummary() {
      const visual = REPORT.visualFilter;
      if (!visual) return;
      document.getElementById("visual-panel").hidden = false;
      const p = visual.policy;
      const before = REPORT.synchronization ? REPORT.synchronization.decisions : REPORT.candidateRuns.map(run => ({status: run[2], source_start_seconds: run[0], source_end_seconds: run[1]}));
      const selectedSeconds = items => items.filter(item => item.status === "candidate").reduce((sum, item) => sum + item.source_end_seconds - item.source_start_seconds, 0);
      document.getElementById("visual-note").textContent = `Filtro experimental de pose útil; admite vistas de tres cuartos. |Yaw| ≤ ${p.maximum_absolute_yaw_degrees}°, |Pitch| ≤ ${p.maximum_absolute_pitch_degrees}°, |Roll| ≤ ${p.maximum_absolute_roll_degrees}°. Rostro ≥ ${p.minimum_face_size_pixels} px; ancho visible ≥ ${(p.minimum_face_width_fraction * 100).toFixed(1)}%; recorte ≤ ${(p.maximum_clipped_fraction * 100).toFixed(1)}%. Interrupción breve ≤ ${p.maximum_bad_gap_seconds}s; duración mínima ${p.minimum_duration_seconds}s; tiempo medido ≥ ${(p.minimum_observed_fraction * 100).toFixed(0)}%; dentro de tolerancia ≥ ${(p.minimum_passing_fraction * 100).toFixed(0)}%. Antes: ${selectedSeconds(before).toFixed(2)}s; después: ${selectedSeconds(visual.decisions).toFixed(2)}s. No mide mirada ocular, nitidez ni oclusión. Q no se filtra.`;
      const list = document.getElementById("visual-decisions");
      for (const item of visual.decisions.filter(item => item.metrics)) {
        const row = document.createElement("button");
        row.type = "button";
        row.className = `decision-row ${item.status === "candidate" ? "keep" : item.status === "rejected" ? "discard" : "review"}`;
        const primary = document.createElement("span");
        primary.className = "decision-primary";
        primary.textContent = item.status === "candidate" ? "CONSERVAR" : item.status === "rejected" ? "DESCARTAR" : "REVISAR";
        const interval = document.createElement("span");
        interval.className = "decision-interval";
        interval.textContent = `${formatTime(item.source_start_seconds)} – ${formatTime(item.source_end_seconds)}`;
        const detail = document.createElement("span");
        detail.className = "decision-evidence";
        detail.textContent = `${formatReasons(item.reason_codes)} · ${visualMetricsText(item.metrics)}${item.tolerated_gap_intervals.length ? ` · interrupciones toleradas: ${item.tolerated_gap_intervals.map(gap => `${formatTime(gap[0])}–${formatTime(gap[1])}`).join(", ")}` : ""}`;
        row.append(primary, interval, detail);
        row.addEventListener("click", () => {video.currentTime = item.source_start_seconds; render();});
        list.appendChild(row);
      }
    }

    video.addEventListener("loadedmetadata", () => {
      if (video.currentTime < REPORT.interval.start || video.currentTime >= REPORT.interval.end) {
        video.currentTime = REPORT.interval.start;
      }
      render();
    });
    video.addEventListener("play", () => window.requestAnimationFrame(render));
    video.addEventListener("pause", render);
    video.addEventListener("seeked", render);
    video.addEventListener("timeupdate", () => {
      if (video.currentTime >= REPORT.interval.end && !video.paused) video.pause();
      render();
    });
    timeline.addEventListener("click", event => {
      const rect = timeline.getBoundingClientRect();
      const left = 45;
      const right = 12;
      const fraction = Math.max(0, Math.min(1, (event.clientX - rect.left - left) / (rect.width - left - right)));
      video.currentTime = REPORT.interval.start + fraction * (REPORT.interval.end - REPORT.interval.start);
    });
    window.addEventListener("resize", render);
    buildLegend();
    buildDecisionSummary();
    buildSynchronizationSummary();
    buildVisualSummary();
    render();
  </script>
</body>
</html>
"""


def render_active_speaker_report(
    sequence: TalkingFaceSequence,
    result: ActiveSpeakerResult,
    output_path: str | Path,
    *,
    overwrite: bool = False,
    synchronization: SynchronizationResult | None = None,
    visual_filter: VisualResult | None = None,
    relative_video_url: bool = False,
    light_theme: bool = False,
    video_name: str | None = None,
) -> Path:
    """Render a browser-based diagnostic report beside an unchanged source video.

    The report contains the analysis data and UI code in one HTML file. By default it references
    the original local video through a file URL. Playback time drives
    face boxes, raw head-pose and quality evidence, raw-score windows, VAD state, audio-repair
    markers, scene-cut boundaries, and the chart cursor. The largest raw score during a
    non-rejected speech interval is labelled only as a ``top candidate``. Pose and quality remain
    diagnostic backend values unless an explicit visual filter is supplied. Ocular gaze and
    image quality remain unmeasured by the geometry filter.

    Parameters
    ----------
    sequence
        Analyzed source and source-timeline interval.
    result
        Immutable DeepTalk observations produced for ``sequence``.
    output_path
        Destination ending in ``.html``. Its parent directory must already exist.
    overwrite
        Whether an existing regular file may be replaced after the complete report is built.
    synchronization
        Optional candidate verification. Decisions override structural selection in the UI;
        original raw evidence remains visible. Positive offsets mean late audio.
    visual_filter
        Optional geometry selection after structural/sync decisions. Raw evidence, thresholds,
        tolerated gaps and visual trimming remain inspectable alongside upstream decisions.
    relative_video_url
        Use a sibling video URL for playback when the report and video are served together.
    light_theme
        Render the report with the light viewer palette.
    video_name
        Display name to use when the source is stored under a temporary filename.

    Returns
    -------
    pathlib.Path
        The validated destination path.

    Raises
    ------
    FileNotFoundError
        If the source video or destination parent does not exist.
    FileExistsError
        If the destination exists and ``overwrite`` is false.
    IsADirectoryError
        If either file path refers to a directory where a regular file is required.
    TypeError
        If ``sequence`` or ``result`` has the wrong type.
    ValueError
        If the destination is not HTML or no positive report interval can be derived.
    """
    if not isinstance(sequence, TalkingFaceSequence):
        raise TypeError(f"sequence must be a TalkingFaceSequence, got {type(sequence).__name__}")
    if not isinstance(result, ActiveSpeakerResult):
        raise TypeError(f"result must be a ActiveSpeakerResult, got {type(result).__name__}")

    source_path = _validate_source_path(sequence.source.path)
    path = _validate_output_path(output_path, overwrite=overwrite)
    name = source_path.name if video_name is None else video_name
    video_url = quote(source_path.name) if relative_video_url else source_path.as_uri()
    payload = _build_report_payload(sequence, result, video_name=name, video_url=video_url)
    payload["synchronization"] = None if synchronization is None else asdict(synchronization)
    payload["visualFilter"] = None if visual_filter is None else asdict(visual_filter)
    report_title = f"TalkingFaceKit active speaker report · {name}"
    report_html = (
        _REPORT_TEMPLATE.replace("__REPORT_THEME__", "light" if light_theme else "dark")
        .replace("__REPORT_DATA__", _json_for_script(payload))
        .replace("__REPORT_TITLE__", html.escape(report_title), 1)
    )

    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp.html",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(report_html)
        temporary_path.replace(path)
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise

    return path


def _build_report_payload(
    sequence: TalkingFaceSequence,
    result: ActiveSpeakerResult,
    *,
    video_name: str,
    video_url: str,
) -> dict[str, object]:
    interval_end_seconds = _resolve_interval_end(sequence, result)
    grouped_faces: dict[float, list[list[int | float]]] = defaultdict(list)
    face_ids: set[int] = set()
    for observation in result.face_observations:
        face_ids.add(observation.face_id)
        grouped_faces[observation.source_timestamp_seconds].append(
            [
                observation.face_id,
                *(_rounded(value) for value in observation.bounding_box_xywh),
                *(_rounded(value) for value in observation.head_pose_yaw_pitch_roll_degrees),
                _rounded(observation.raw_face_quality_score),
            ]
        )
    for window in result.score_windows:
        face_ids.update(window.raw_scores)

    face_frames = [
        [_rounded(timestamp), sorted(faces, key=lambda face: int(face[0]))]
        for timestamp, faces in sorted(grouped_faces.items())
    ]
    speech_intervals = [
        [
            _rounded(interval.source_start_seconds),
            _rounded(interval.source_end_seconds),
            interval.status,
        ]
        for interval in sorted(
            result.speech_intervals,
            key=lambda item: item.source_start_seconds,
        )
    ]
    repairs = [
        [
            repair.kind,
            _rounded(repair.source_start_seconds),
            _rounded(repair.source_end_seconds),
            repair.adjusted_sample_count,
            repair.sample_rate_hz,
        ]
        for repair in sorted(
            result.audio_timeline_repairs,
            key=lambda item: item.source_start_seconds,
        )
    ]
    shot_boundaries = [
        _rounded(boundary.source_timestamp_seconds)
        for boundary in sorted(
            result.shot_boundaries,
            key=lambda item: item.source_timestamp_seconds,
        )
    ]
    preliminary_segments = [
        [
            _rounded(segment.source_start_seconds),
            _rounded(segment.source_end_seconds),
            segment.status,
            segment.face_id,
            list(segment.reason_codes),
            None if segment.raw_score is None else _rounded(segment.raw_score),
            list(segment.visible_face_ids),
        ]
        for segment in result.preliminary_segments
    ]
    candidate_runs = [
        [
            _rounded(run.source_start_seconds),
            _rounded(run.source_end_seconds),
            run.status,
            run.face_id,
            list(run.reason_codes),
            _rounded(run.duration_seconds),
            _rounded(run.face_visibility_fraction),
            _rounded(run.maximum_face_gap_seconds),
            _rounded(run.raw_score_min),
            _rounded(run.raw_score_mean),
            _rounded(run.raw_score_max),
            run.face_observation_count,
            run.expected_face_observation_count,
            [
                [_rounded(start_seconds), _rounded(end_seconds)]
                for start_seconds, end_seconds in run.bridged_gap_intervals
            ],
        ]
        for run in result.candidate_runs
    ]
    return {
        "video": {
            "name": video_name,
            "url": video_url,
            "width": sequence.source.metadata.width,
            "height": sequence.source.metadata.height,
        },
        "interval": {
            "start": _rounded(sequence.start_seconds),
            "end": _rounded(interval_end_seconds),
        },
        "faceFrameTolerance": max(0.025, 0.75 / result.provenance.video_sample_rate_hz),
        "faceIds": sorted(face_ids),
        "faceFrames": face_frames,
        "scoreWindows": _score_window_rows(result.score_windows),
        "contextScoreWindows": _score_window_rows(result.context_score_windows),
        "speechIntervals": speech_intervals,
        "preliminarySegments": preliminary_segments,
        "candidatePolicy": {
            "minimumDurationSeconds": _rounded(result.candidate_policy.minimum_duration_seconds),
            "minimumFaceCoverage": _rounded(result.candidate_policy.minimum_face_coverage),
            "maximumFaceGapSeconds": _rounded(result.candidate_policy.maximum_face_gap_seconds),
        },
        "candidateRuns": candidate_runs,
        "minimumRawScore": result.candidate_policy.minimum_raw_score,
        "shotBoundaries": shot_boundaries,
        "repairs": repairs,
        "issues": list(result.issues),
        "backend": {
            "name": "DeepTalk-ASD",
            "version": result.provenance.backend_version,
        },
    }


def _score_window_rows(windows: tuple[ActiveSpeakerScoreWindow, ...]) -> list[list[object]]:
    return [
        [
            _rounded(window.source_start_seconds),
            _rounded(window.source_end_seconds),
            [[face_id, _rounded(score)] for face_id, score in sorted(window.raw_scores.items())],
        ]
        for window in sorted(windows, key=lambda item: item.source_start_seconds)
    ]


def _resolve_interval_end(
    sequence: TalkingFaceSequence,
    result: ActiveSpeakerResult,
) -> float:
    if sequence.end_seconds is not None:
        return sequence.end_seconds

    observed_ends = [window.source_end_seconds for window in result.score_windows]
    observed_ends.extend(interval.source_end_seconds for interval in result.speech_intervals)
    observed_ends.extend(repair.source_end_seconds for repair in result.audio_timeline_repairs)
    observed_ends.extend(
        observation.source_timestamp_seconds for observation in result.face_observations
    )
    if sequence.source.metadata.stream_duration_seconds is not None:
        observed_ends.append(sequence.source.metadata.stream_duration_seconds)
    interval_end_seconds = max(observed_ends, default=sequence.start_seconds)
    if interval_end_seconds <= sequence.start_seconds:
        raise ValueError("active-speaker report requires a positive analyzed interval")
    return interval_end_seconds


def _rounded(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"active-speaker report received a non-finite value: {value}")
    return round(value, 6)


def _json_for_script(payload: dict[str, object]) -> str:
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return (
        serialized.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _validate_source_path(source_path: str | Path) -> Path:
    path = Path(source_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Active-speaker report source video not found: {path}")
    if path.is_dir():
        raise IsADirectoryError(f"Active-speaker report source video is a directory: {path}")
    if not path.is_file():
        raise ValueError(f"Active-speaker report source is not a regular file: {path}")
    return path


def _validate_output_path(output_path: str | Path, *, overwrite: bool) -> Path:
    path = Path(output_path)
    if path.suffix.lower() != ".html":
        raise ValueError(f"Active-speaker report output path must end in .html: {path}")
    if not path.parent.exists():
        raise FileNotFoundError(f"Active-speaker report output directory not found: {path.parent}")
    if not path.parent.is_dir():
        raise ValueError(f"Active-speaker report output parent is not a directory: {path.parent}")
    if path.is_dir():
        raise IsADirectoryError(f"Active-speaker report output path is a directory: {path}")
    if path.exists() and not overwrite:
        raise FileExistsError(f"Active-speaker report output already exists: {path}")
    return path
