/* EggScan frontend */
(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s);
  const API = '';
  const state = { file: null, demo: null, busy: false, data: null, conf: 0.25 };

  /* ---------------- hero carton animation ---------------- */
  const carton = $('#heroCarton');
  const EGG_IDX = [0, 2, 6];
  function buildCarton() {
    if (!carton) return;
    carton.innerHTML = '';
    for (let i = 0; i < 10; i++) {
      const cell = document.createElement('div');
      const isEgg = EGG_IDX.includes(i);
      cell.className = 'cell ' + (isEgg ? 'is-egg' : 'is-empty');
      cell.style.animationDelay = (i * 60) + 'ms';
      if (isEgg) {
        const egg = document.createElement('span');
        egg.className = 'egg-3d';
        egg.style.animationDelay = (300 + i * 70) + 'ms';
        cell.appendChild(egg);
      }
      const tag = document.createElement('span');
      tag.className = 'cell__tag';
      tag.textContent = isEgg ? 'яйцо' : 'пусто';
      cell.appendChild(tag);
      carton.appendChild(cell);
    }
  }
  buildCarton();

  /* ---------------- status + model ---------------- */
  async function loadHealth() {
    const pill = $('#statusPill'), text = $('#statusText');
    try {
      const r = await fetch(API + '/api/health');
      if (!r.ok) throw new Error('http ' + r.status);
      const j = await r.json();
      pill.classList.add('is-ok'); pill.classList.remove('is-err');
      text.textContent = 'Сервер онлайн';
      if (j.version) $('#versionHint') && ($('#versionHint').textContent = 'v' + j.version);
    } catch (e) {
      pill.classList.add('is-err'); pill.classList.remove('is-ok');
      text.textContent = 'Сервер недоступен';
    }
  }
  const fmt = (v, d = 2) => (typeof v === 'number' && isFinite(v) ? v.toFixed(d) : '—');
  async function loadModel() {
    try {
      const r = await fetch(API + '/api/model');
      if (!r.ok) return;
      const m = await r.json();
      const t = (m.metrics && m.metrics.test) || {};
      const cls = (m.metrics && m.metrics.classes) || {};
      const egg = cls.egg || {}, emp = (cls.empty_cell || cls['1'] || {});
      if (m.model_name) { $('#modelNameHint').textContent = m.model_name + ' · ' + m.format; }
      $('#heroMap').textContent = t.map50 != null ? fmt(t.map50, 2) : '—';
      $('#mMap50').textContent = t.map50 != null ? fmt(t.map50, 3) : '—';
      $('#mMap').textContent = t.map50_95 != null ? fmt(t.map50_95, 3) : '—';
      $('#mPrec').textContent = t.precision != null ? fmt(t.precision, 3) : '—';
      $('#mRec').textContent = t.recall != null ? fmt(t.recall, 3) : '—';
      const eggMap = egg.map50 != null ? egg.map50 : (Array.isArray(t.maps) ? t.maps[0] : null);
      const empMap = emp.map50 != null ? emp.map50 : (Array.isArray(t.maps) ? t.maps[1] : null);
      $('#mEgg').textContent = eggMap != null ? fmt(eggMap, 3) : '—';
      $('#mEmpty').textContent = empMap != null ? fmt(empMap, 3) : '—';
      if (m.metrics && m.metrics.test && m.metrics.test.images != null) {
        $('#modelNote').textContent = `Оценка на отложенной тестовой выборке из ${m.metrics.test.images} реальных фото (${m.metrics.test.instances || '—'} объектов). Модель: ${m.model_name}, вход ${m.input_size}×${m.input_size}, инференс CPU через ONNX Runtime.`;
      }
    } catch (e) { /* silent */ }
  }

  /* ---------------- examples ---------------- */
  async function loadExamples() {
    const wrap = $('#examplesList');
    try {
      const r = await fetch(API + '/api/examples');
      if (!r.ok) return;
      const j = await r.json();
      const list = (j.examples || []);
      if (!list.length) return;
      wrap.innerHTML = '';
      list.forEach((ex, i) => {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'example-btn' + (i === 0 ? ' is-active' : '');
        b.dataset.demo = String(i);
        b.title = ex.title + (ex.desc ? ' · ' + ex.desc : '');
        b.textContent = ex.title;
        wrap.appendChild(b);
      });
    } catch (e) { /* keep default */ }
  }
  let examplesCache = null;
  async function getExamples() {
    if (!examplesCache) {
      const r = await fetch(API + '/api/examples');
      examplesCache = r.ok ? (await r.json()).examples || [] : [];
    }
    return examplesCache;
  }
  async function runExample(idx, btn) {
    if (state.busy) return;
    const exs = await getExamples();
    const ex = exs[idx];
    if (!ex) return;
    document.querySelectorAll('.example-btn').forEach(b => b.classList.toggle('is-active', b === btn));
    try {
      const r = await fetch('examples/' + ex.file);
      if (!r.ok) throw new Error('example not found');
      const blob = await r.blob();
      const file = new File([blob], ex.file, { type: blob.type || 'image/jpeg' });
      await analyze(file, ex.title);
    } catch (e) {
      toast('Не удалось загрузить пример');
    }
  }

  /* ---------------- upload handlers ---------------- */
  const dropzone = $('#dropzone'), fileInput = $('#fileInput'), media = $('#media');
  const resultImage = $('#resultImage'), scanning = $('#scanning'), mediaBadge = $('#mediaBadge');
  const emptyState = $('#emptyState'), resultView = $('#resultView'), errorBox = $('#errorBox');
  const repeatBtn = $('#repeatBtn'), newPhotoBtn = $('#newPhotoBtn'), downloadBtn = $('#downloadBtn');

  dropzone.addEventListener('click', () => { if (!state.busy) fileInput.click(); });
  dropzone.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); if (!state.busy) fileInput.click(); } });
  fileInput.addEventListener('change', () => { const f = fileInput.files && fileInput.files[0]; if (f) handleFile(f); fileInput.value = ''; });
  ['dragenter', 'dragover'].forEach(ev => dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.add('is-drag'); }));
  ['dragleave', 'drop'].forEach(ev => dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.remove('is-drag'); }));
  dropzone.addEventListener('drop', (e) => { const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]; if (f) handleFile(f); });
  ['dragover', 'drop'].forEach(ev => window.addEventListener(ev, (e) => e.preventDefault()));
  $('#examplesList').addEventListener('click', (e) => {
    const btn = e.target.closest('.example-btn');
    if (btn) runExample(Number(btn.dataset.demo || 0), btn);
  });
  newPhotoBtn.addEventListener('click', resetUpload);
  $('#retryBtn').addEventListener('click', () => { if (state.file) analyze(state.file, state.demo); else if (state.demo) analyze(state.file, state.demo); });
  repeatBtn.addEventListener('click', () => { if (state.file) analyze(state.file, state.demo); });

  const confRange = $('#confRange'), confValue = $('#confValue');
  confRange.addEventListener('input', () => {
    state.conf = Number(confRange.value);
    confValue.textContent = state.conf.toFixed(2);
    confRange.style.setProperty('--fill', ((state.conf - 0.05) / 0.9 * 100) + '%');
  });
  confRange.dispatchEvent(new Event('input'));
  confRange.addEventListener('change', () => { if (state.file) analyze(state.file, state.demo); });

  function humanSize(b) { return b < 1024 * 1024 ? Math.max(1, Math.round(b / 1024)) + ' КБ' : (b / 1024 / 1024).toFixed(1) + ' МБ'; }
  function handleFile(file) {
    if (state.busy) return;
    const ok = /^image\//.test(file.type) || /\.(jpe?g|png|webp|bmp|heic|heif)$/i.test(file.name);
    if (!ok) { showError('Это не изображение. Поддерживаются JPG, PNG, WebP, BMP и HEIC/HEIF.'); return; }
    if (file.size > 20 * 1024 * 1024) { showError('Файл больше 20 МБ. Выберите фото меньшего размера.'); return; }
    document.querySelectorAll('.example-btn').forEach(b => b.classList.remove('is-active'));
    state.file = file; state.demo = null;
    $('#fileHint').textContent = file.name + ' · ' + humanSize(file.size);
    analyze(file, null);
  }

  function resetUpload() {
    if (state.busy) return;
    state.file = null; state.demo = null; state.data = null;
    media.hidden = true; resultImage.removeAttribute('src');
    resultView.hidden = true; emptyState.hidden = false; errorBox.hidden = true;
    repeatBtn.disabled = true; mediaBadge.hidden = true; downloadBtn.hidden = true;
    $('#fileHint').textContent = 'Файл не выбран';
    $('#resultHint').textContent = 'Ожидание фото';
    document.querySelectorAll('.example-btn').forEach(b => b.classList.remove('is-active'));
    $('#analyzer').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  function showError(msg) {
    errorBox.hidden = false; emptyState.hidden = true; resultView.hidden = true;
    $('#errorText').textContent = msg;
    $('#resultHint').textContent = 'Ошибка';
    $('#retryBtn').hidden = !state.file;
  }

  /* ---------------- analyze ---------------- */
  async function analyze(file, demoTitle) {
    if (!file && !state.file) return;
    if (demoTitle) { state.demo = demoTitle; }
    const f = file || state.file;
    state.busy = true;
    errorBox.hidden = true; emptyState.hidden = true; resultView.hidden = true;
    media.hidden = false; mediaBadge.hidden = true; downloadBtn.hidden = true;
    scanning.hidden = false;
    $('#scanText').textContent = 'Отправляем фото на сервер…';
    $('#resultHint').textContent = 'Анализ…';
    $('#fileHint').textContent = state.demo ? ('Пример · ' + state.demo) : (f.name + ' · ' + humanSize(f.size));
    if (!state.demo) {
      try { resultImage.src = URL.createObjectURL(f); } catch (e) { /* ignore */ }
      resultImage.style.opacity = '.55';
    } else {
      resultImage.removeAttribute('src'); resultImage.style.opacity = '.4';
      try { const exs = await getExamples(); const ex = exs.find(x => x.title === state.demo); if (ex) resultImage.src = 'examples/' + ex.file; } catch (e) { /* ignore */ }
    }
    repeatBtn.disabled = true;
    const fd = new FormData();
    fd.append('file', f, f.name || 'demo.jpg');
    fd.append('conf', String(state.conf));
    fd.append('iou', '0.45');
    const t0 = performance.now();
    const timer = setTimeout(() => { $('#scanText').textContent = 'Нейросеть YOLO26n анализирует изображение…'; }, 450);
    try {
      const r = await fetch(API + '/api/analyze', { method: 'POST', body: fd });
      let j = null;
      try { j = await r.json(); } catch (e) { /* ignore */ }
      if (!r.ok) {
        const msg = (j && (j.error || j.detail)) ? (typeof j.detail === 'string' ? j.detail : j.error) : ('Ошибка сервера (' + r.status + ')');
        throw new Error(msg || ('Ошибка сервера (' + r.status + ')'));
      }
      state.data = j;
      renderResult(j, f, demoTitle, Math.round(performance.now() - t0));
      state.busy = false; clearTimeout(timer);
      toast(`Готово: яиц ${j.counts.eggs}, пустых ячеек ${j.counts.empty_cells}`);
    } catch (e) {
      clearTimeout(timer); state.busy = false;
      scanning.hidden = true;
      const msg = (e && e.message && !/Failed to fetch|NetworkError|Load failed/i.test(e.message)) ? e.message : 'Не удалось связаться с сервером. Проверьте подключение и попробуйте ещё раз.';
      showError(msg);
      $('#fileHint').textContent = 'Файл не выбран';
      media.hidden = true; resultImage.style.opacity = '1';
    }
  }

  function renderResult(j, file, demo, clientMs) {
    scanning.hidden = true; media.hidden = false;
    resultImage.style.opacity = '1';
    resultImage.src = j.annotated_image;
    mediaBadge.hidden = false;
    downloadBtn.hidden = false;
    downloadBtn.href = j.annotated_image;
    const base = (state.demo || (file && file.name) || 'photo').replace(/\.[^.]+$/, '');
    downloadBtn.download = 'eggscan-' + base + '.jpg';
    emptyState.hidden = true; errorBox.hidden = true; resultView.hidden = false;
    repeatBtn.disabled = false;
    const c = j.counts;
    animateNum($('#cntEggs'), c.eggs);
    animateNum($('#cntEmpty'), c.empty_cells);
    animateNum($('#cntTotal'), c.total_cells);
    $('#occText').textContent = Math.round(c.occupancy_percent) + '%';
    $('#occFill').style.width = Math.max(0, Math.min(100, c.occupancy_percent)) + '%';
    $('#occBar').setAttribute('aria-valuenow', String(Math.round(c.occupancy_percent)));
    const m = j.measurements || {};
    const sz = (w, h) => (w != null && h != null) ? `${Math.round(w)}×${Math.round(h)} px` : '—';
    $('#eggSize').textContent = sz(m.egg_mean_width_px, m.egg_mean_height_px);
    $('#cellSize').textContent = sz(m.empty_cell_mean_width_px, m.empty_cell_mean_height_px);
    $('#inferTime').textContent = (j.inference_ms != null ? Math.round(j.inference_ms) + ' мс' : '—') + (clientMs ? ` · всего ${clientMs} мс` : '');
    $('#imgRes').textContent = j.image ? `${j.image.width}×${j.image.height}` : '—';
    $('#resultHint').textContent = 'Готово · ' + new Date().toLocaleTimeString('ru-RU');
    // detections list
    const list = $('#detList'); list.innerHTML = '';
    const dets = (j.detections || []).slice().sort((a, b) => (a.class_id - b.class_id) || (b.confidence - a.confidence));
    $('#detCount').textContent = String(dets.length);
    if (!dets.length) {
      const row = document.createElement('div'); row.className = 'det-row';
      row.innerHTML = '<span class="det-row__name" style="grid-column:1/-1;color:var(--muted)">Объекты не найдены — попробуйте снизить порог уверенности.</span>';
      list.appendChild(row);
    }
    dets.forEach((d, i) => {
      const row = document.createElement('div');
      row.className = 'det-row ' + (d.class_id === 0 ? 'det-row--egg' : 'det-row--empty');
      row.innerHTML = `<span class="det-row__dot"></span>
        <span class="det-row__name">${d.class_id === 0 ? 'Яйцо' : 'Пустая ячейка'} <small style="color:var(--muted-2);font-weight:500">#${i + 1}</small></span>
        <span class="det-row__size">${Math.round(d.width_px)}×${Math.round(d.height_px)} px</span>
        <span class="det-row__conf">${(d.confidence * 100).toFixed(0)}%</span>`;
      list.appendChild(row);
    });
  }

  function animateNum(el, to) {
    if (!el) return;
    const from = 0, dur = 520, t0 = performance.now();
    const step = (t) => {
      const p = Math.min(1, (t - t0) / dur), e = 1 - Math.pow(1 - p, 3);
      el.textContent = String(Math.round(from + (to - from) * e));
      if (p < 1) requestAnimationFrame(step);
    };
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) { el.textContent = String(to); return; }
    requestAnimationFrame(step);
  }

  /* ---------------- code tabs ---------------- */
  const snippets = {
    curl: `curl -X POST https://eggscan.vorune.shop/api/analyze \\
  -F "file=@eggs.jpg" \\
  -F "conf=0.25" \\
  -F "iou=0.45"`,
    js: `const form = new FormData();
form.append("file", fileInput.files[0]);
form.append("conf", "0.25");

const res = await fetch("https://eggscan.vorune.shop/api/analyze", {
  method: "POST",
  body: form
});
const data = await res.json();
console.log(data.counts);
// { eggs: 1, empty_cells: 9, total_cells: 10, occupancy_percent: 10 }`,
    resp: `{
  "success": true,
  "counts": {
    "eggs": 1,
    "occupied_cells": 1,
    "empty_cells": 9,
    "total_cells": 10,
    "occupancy_percent": 10.0
  },
  "detections": [
    {
      "class_id": 0,
      "class_name": "egg",
      "label": "Яйцо",
      "confidence": 0.94,
      "bbox": [302, 1835, 786, 2320],
      "bbox_norm": [0.1, 0.455, 0.26, 0.575],
      "width_px": 484,
      "height_px": 485
    }
  ],
  "measurements": {
    "egg_mean_width_px": 484,
    "egg_mean_height_px": 485
  },
  "annotated_image": "data:image/jpeg;base64,/9j/4AAQ...",
  "inference_ms": 820.4,
  "model": { "name": "YOLO26n", "version": "eggscan-yolo26n-v1" }
}`
  };
  let activeTab = 'curl';
  function renderCode() { const el = $('#codeBlock'); if (el) el.textContent = snippets[activeTab] || ''; }
  document.querySelectorAll('.code-tab').forEach(tab => {
    tab.addEventListener('click', () => {
      activeTab = tab.dataset.tab;
      document.querySelectorAll('.code-tab').forEach(t => { const on = t === tab; t.classList.toggle('is-active', on); t.setAttribute('aria-selected', String(on)); });
      renderCode();
    });
  });
  renderCode();
  const copyBtn = $('#copyBtn');
  copyBtn && copyBtn.addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(snippets[activeTab]); toast('Скопировано в буфер обмена'); }
    catch (e) { toast('Не удалось скопировать'); }
  });

  /* ---------------- toast ---------------- */
  let toastTimer = null;
  function toast(msg) {
    const el = $('#toast'); if (!el) return;
    el.textContent = msg; el.classList.add('is-show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove('is-show'), 3200);
  }

  /* ---------------- reveal + year ---------------- */
  const io = 'IntersectionObserver' in window ? new IntersectionObserver((entries) => {
    entries.forEach(en => { if (en.isIntersecting) { en.target.classList.add('is-visible'); io.unobserve(en.target); } });
  }, { threshold: 0.1 }) : null;
  document.querySelectorAll('.reveal').forEach((el, i) => {
    el.style.transitionDelay = Math.min(i % 6, 4) * 60 + 'ms';
    if (io) io.observe(el); else el.classList.add('is-visible');
  });
  const yr = $('#year'); if (yr) yr.textContent = String(new Date().getFullYear());

  loadHealth();
  loadModel();
  loadExamples();
  setInterval(() => { if (!document.hidden) loadHealth(); }, 60000);
})();
