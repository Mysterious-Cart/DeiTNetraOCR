/* DeiTNetraOCR training dashboard — self-contained, offline, no dependencies. */
(() => {
  'use strict';

  const COLORS = {
    teal: '#5eead4',
    amber: '#fbbf24',
    violet: '#a78bfa',
    rose: '#fb7185',
    blue: '#60a5fa',
    grid: 'rgba(148, 163, 184, 0.16)',
    axis: 'rgba(148, 163, 184, 0.6)',
    text: '#8da2bd',
  };
  const FONT = '10px ui-monospace, SFMono-Regular, Consolas, monospace';
  const MAX_LOG_LINES = 400;
  const MAX_CHART_POINTS = 400;
  const LR_NAMES = ['pixel', 'decoder', 'cross-attn'];
  const GATE_RE = /cos|entropy|gamma|gate|token/i;
  const GATE_SOURCES = ['gate', 'gate_metrics', 'gate_stats'];
  const LR_CONTROL_KEYS = ['pixel', 'decoder', 'xattn'];
  const LR_CONTROL_LABELS = { pixel: 'pixel', decoder: 'decoder', xattn: 'cross-attn' };
  const LR_SLIDER_MIN = -7;
  const LR_SLIDER_MAX = -2;
  const CONTROL_POLL_MS = 3000;
  const CONTROL_DEBOUNCE_MS = 300;
  const MAX_ATTENTION_IMAGES = 10;

  const state = {
    events: [],
    pending: new Map(),
    images: new Map(),
    thumbNodes: new Map(),
    renderedLogs: 0,
    streamOpen: false,
    lastEventTs: null,
    source: null,
  };

  const control = {
    snapshot: null,
    schema: null,
    schemaSignature: null,
    schemaLr: null,
    dirty: false,
    editSeq: 0,
    lr: { pixel: 5e-4, decoder: 5e-5, xattn: 5e-6 },
    freeze: new Set(),
    lrInputs: {},
    lrReadouts: {},
    freezeInputs: new Map(),
    shortcuts: {},
    debounce: null,
  };

  const $ = (id) => document.getElementById(id);
  const num = (value) => (typeof value === 'number' && Number.isFinite(value) ? value : null);

  let frameRequested = false;

  function schedule() {
    if (frameRequested) return;
    frameRequested = true;
    requestAnimationFrame(() => {
      frameRequested = false;
      render();
    });
  }

  // ---------------------------------------------------------------- formatting

  function fmtValue(value) {
    if (!Number.isFinite(value)) return '—';
    const abs = Math.abs(value);
    if (abs === 0) return '0';
    if (abs < 1e-3 || abs >= 1e5) return value.toExponential(2);
    if (abs < 1) return value.toFixed(4);
    if (abs < 100) return value.toFixed(3);
    return value.toLocaleString(undefined, { maximumFractionDigits: 1 });
  }

  function fmtAxis(value) {
    if (!Number.isFinite(value)) return '';
    const abs = Math.abs(value);
    if (abs === 0) return '0';
    if (abs < 1e-3 || abs >= 1e4) return value.toExponential(1);
    if (abs < 1) return value.toFixed(3);
    if (abs < 100) return value.toFixed(2);
    return Math.round(value).toLocaleString();
  }

  function fmtCompact(value) {
    if (!Number.isFinite(value)) return '—';
    const abs = Math.abs(value);
    if (abs >= 1e9) return (value / 1e9).toFixed(2) + 'G';
    if (abs >= 1e6) return (value / 1e6).toFixed(2) + 'M';
    if (abs >= 1e3) return (value / 1e3).toFixed(2) + 'k';
    return value.toFixed(1);
  }

  function clockOf(iso) {
    const parsed = Date.parse(iso);
    if (Number.isNaN(parsed)) return '';
    return new Date(parsed).toLocaleTimeString([], { hour12: false });
  }

  function timeAgo(timestamp) {
    const seconds = Math.max(0, Math.round((Date.now() - timestamp) / 1000));
    if (seconds < 60) return seconds + 's ago';
    const minutes = Math.floor(seconds / 60);
    if (minutes < 60) return minutes + 'm ago';
    const hours = Math.floor(minutes / 60);
    if (hours < 24) return hours + 'h ago';
    return Math.floor(hours / 24) + 'd ago';
  }

  // ---------------------------------------------------------------- ingest

  function pushPoint(points, x, y) {
    if (!Number.isFinite(x) || !Number.isFinite(y)) return;
    points.push({ x, y });
  }

  function addImage(path, fallbackLabel) {
    if (typeof path !== 'string' || !path) return;
    let rel = path.replace(/\\/g, '/');
    const marker = rel.indexOf('attention/');
    if (marker >= 0) {
      rel = rel.slice(marker);
    } else if (/^[a-zA-Z]:\//.test(rel) || rel.startsWith('/')) {
      return; // absolute path without an attention/ segment cannot be routed
    }
    if (!/\.(png|jpe?g|webp|gif|svg)$/i.test(rel)) return;
    if (rel.startsWith('../') || rel.includes('/../')) return;
    if (state.images.has(rel)) return;
    state.images.set(rel, fallbackLabel || rel);
  }

  function collectImagePaths(value, out) {
    if (typeof value === 'string') {
      if (/\.(png|jpe?g|webp|gif|svg)$/i.test(value)) out.push(value);
    } else if (Array.isArray(value)) {
      value.forEach((item) => collectImagePaths(item, out));
    } else if (value && typeof value === 'object') {
      Object.values(value).forEach((item) => collectImagePaths(item, out));
    }
  }

  function ingestDiagnostics(event) {
    const paths = [];
    ['artifacts', 'paths', 'images', 'attention'].forEach((key) => {
      if (event[key] != null) collectImagePaths(event[key], paths);
    });
    paths.forEach((path) => addImage(path));
  }

  function ingestSnapshot(event) {
    state.events.push(event);
    const signature = JSON.stringify(event);
    state.pending.set(signature, (state.pending.get(signature) || 0) + 1);
    if (event.event === 'diagnostics') ingestDiagnostics(event);
  }

  function ingestStream(event) {
    const signature = JSON.stringify(event);
    const pending = state.pending.get(signature) || 0;
    if (pending > 0) {
      state.pending.set(signature, pending - 1);
      return; // already shown via /api/state
    }
    state.events.push(event);
    if (event.event === 'diagnostics') ingestDiagnostics(event);
    schedule();
  }

  // ---------------------------------------------------------------- derive

  function collectGate(event) {
    const rows = [];
    const seen = new Set();
    const sources = [event];
    GATE_SOURCES.forEach((key) => {
      if (event[key] && typeof event[key] === 'object') sources.push(event[key]);
    });
    sources.forEach((source) => {
      Object.entries(source).forEach(([key, value]) => {
        if (seen.has(key)) return;
        if (typeof value === 'number' && Number.isFinite(value) && GATE_RE.test(key)) {
          seen.add(key);
          rows.push([key, value]);
        }
      });
    });
    return rows;
  }

  function flattenNumbers(value, prefix, out, depth) {
    if (depth > 3 || out.length >= 40) return out;
    if (typeof value === 'number') {
      if (Number.isFinite(value)) out.push([prefix || 'value', value]);
      return out;
    }
    if (Array.isArray(value)) {
      if (value.every((item) => typeof item === 'number')) {
        if (value.length) out.push([prefix || 'values', value.slice(0, 64)]);
      } else {
        value.forEach((item, index) => {
          flattenNumbers(item, prefix ? `${prefix} ${index + 1}` : `layer ${index + 1}`, out, depth + 1);
        });
      }
      return out;
    }
    if (value && typeof value === 'object') {
      Object.entries(value).forEach(([key, item]) => {
        flattenNumbers(item, prefix ? `${prefix} · ${key}` : key, out, depth + 1);
      });
    }
    return out;
  }

  function collectEncoder(event) {
    for (const key of ['encoder', 'encoder_stats', 'enc_stats', 'stats']) {
      if (event[key] && typeof event[key] === 'object' && !Array.isArray(event[key])) {
        const rows = flattenNumbers(event[key], '', [], 0);
        if (rows.length) return rows.slice(0, 24);
      }
    }
    const rows = [];
    Object.entries(event).forEach(([key, value]) => {
      if (GATE_RE.test(key)) return;
      if (!/(^|_)(enc|layer|norm|cos|patch)/i.test(key)) return;
      if (typeof value === 'number' && Number.isFinite(value)) rows.push([key, value]);
      if (Array.isArray(value) && value.length && value.every((item) => typeof item === 'number')) {
        rows.push([key, value.slice(0, 64)]);
      }
    });
    return rows.slice(0, 24);
  }

  function lrRows(lr) {
    if (lr == null) return [];
    if (typeof lr === 'number') return [['lr', lr]];
    const rows = [];
    if (Array.isArray(lr)) {
      lr.forEach((entry, index) => {
        const value = num(entry) ?? num(entry && entry.lr) ?? num(entry && entry.learning_rate);
        if (value === null) return;
        const name = (entry && entry.name) || LR_NAMES[index] || `group ${index + 1}`;
        rows.push([name, value]);
      });
    } else if (typeof lr === 'object') {
      Object.entries(lr).forEach(([key, entry]) => {
        const value = num(entry) ?? num(entry && entry.lr) ?? num(entry && entry.learning_rate);
        if (value !== null) rows.push([key, value]);
      });
    }
    return rows;
  }

  function derive() {
    const d = {
      status: null,
      message: '',
      runId: null,
      totalEpochs: null,
      epoch: null,
      step: null,
      stepCount: 0,
      loss: null,
      cerTeacher: null,
      cerGreedy: null,
      lr: null,
      lastStep: null,
      lastError: null,
      lastTs: null,
      minEpoch: Infinity,
      zeroBased: false,
      epochDisplay: null,
      lossPoints: [],
      epochLossPoints: [],
      gradPoints: [],
      throughputPoints: [],
      cerPoints: [],
      gateRows: [],
      encoderRows: [],
    };

    for (const event of state.events) {
      if (!event || typeof event !== 'object') continue;
      const type = String(event.event || '');
      if (event.run_id && d.runId === null) d.runId = String(event.run_id);
      const parsedTs = Date.parse(event.ts);
      if (!Number.isNaN(parsedTs)) d.lastTs = parsedTs;

      if (type === 'run_start') {
        if (event.run_id) d.runId = String(event.run_id);
        d.status = 'running';
        const config = event.config && event.config.train;
        const configured = num(config && config.epochs) ?? num(event.epochs);
        if (configured !== null) d.totalEpochs = configured;
      } else if (type === 'status') {
        const status = String(event.state ?? event.status ?? '').toLowerCase();
        if (status) d.status = status;
        d.message = event.message ? String(event.message) : '';
      } else if (type === 'error') {
        d.lastError = event.message ? String(event.message) : 'error';
      } else if (type === 'epoch_start') {
        const epoch = num(event.epoch);
        if (epoch !== null) {
          d.epoch = epoch;
          d.minEpoch = Math.min(d.minEpoch, epoch);
          d.step = 0;
        }
        if (event.lr != null) d.lr = event.lr;
      } else if (type === 'step') {
        d.stepCount += 1;
        const epoch = num(event.epoch);
        if (epoch !== null) {
          d.epoch = epoch;
          d.minEpoch = Math.min(d.minEpoch, epoch);
        }
        const step = num(event.step);
        if (step !== null) d.step = step;
        const loss = num(event.loss);
        if (loss !== null) {
          d.loss = loss;
          pushPoint(d.lossPoints, d.stepCount, loss);
        }
        const grad = num(event.grad_norm);
        if (grad !== null) pushPoint(d.gradPoints, d.stepCount, grad);
        const seconds = num(event.seconds);
        const tokens = num(event.tokens);
        const images = num(event.images);
        d.lastStep = { seconds, tokens, images };
        if (seconds !== null && seconds > 0 && tokens !== null) {
          pushPoint(d.throughputPoints, d.stepCount, tokens / seconds);
        }
        if (event.lr != null) d.lr = event.lr;
      } else if (type === 'epoch_end') {
        const epoch = num(event.epoch);
        if (epoch !== null) {
          d.epoch = epoch;
          d.minEpoch = Math.min(d.minEpoch, epoch);
        }
        const teacher = num(event.cer_teacher);
        const greedy = num(event.cer_greedy);
        const cer = num(event.cer);
        if (teacher !== null) d.cerTeacher = teacher;
        if (greedy !== null) d.cerGreedy = greedy;
        if (teacher === null && greedy === null && cer !== null) d.cerTeacher = cer;
        if (teacher !== null || greedy !== null) {
          d.cerPoints.push({ epoch, teacher, greedy });
        }
        const trainLoss = num(event.train_loss);
        if (trainLoss !== null) pushPoint(d.epochLossPoints, Math.max(1, d.stepCount), trainLoss);
        const gate = collectGate(event);
        if (gate.length) d.gateRows = gate;
        const encoder = collectEncoder(event);
        if (encoder.length) d.encoderRows = encoder;
      } else if (type === 'diagnostics') {
        const encoder = collectEncoder(event);
        if (encoder.length) d.encoderRows = encoder;
        if (event.artifacts != null || event.paths != null) ingestDiagnostics(event);
      }
    }

    d.zeroBased = d.minEpoch === 0;
    if (d.epoch !== null) d.epochDisplay = d.zeroBased ? d.epoch + 1 : d.epoch;
    d.cerPoints = d.cerPoints.map((point, index) => {
      let epoch = point.epoch;
      if (epoch === null || epoch === undefined) epoch = index + 1;
      else if (d.zeroBased) epoch += 1;
      return { epoch, teacher: point.teacher, greedy: point.greedy };
    });
    return d;
  }

  // ---------------------------------------------------------------- charts

  function downsample(points) {
    if (points.length <= MAX_CHART_POINTS) return points;
    const stride = Math.ceil(points.length / MAX_CHART_POINTS);
    const out = [];
    for (let i = 0; i < points.length; i += stride) out.push(points[i]);
    const last = points[points.length - 1];
    if (out[out.length - 1] !== last) out.push(last);
    return out;
  }

  function chart(canvas, series, options) {
    if (!canvas) return;
    const opts = options || {};
    const dpr = window.devicePixelRatio || 1;
    const width = Math.max(220, canvas.clientWidth || 320);
    const height = Math.max(90, canvas.clientHeight || 150);
    const pixelWidth = Math.round(width * dpr);
    const pixelHeight = Math.round(height * dpr);
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const prepared = series.map((entry) => ({
      color: entry.color,
      dots: Boolean(entry.dots),
      points: downsample((entry.points || []).filter(
        (point) => Number.isFinite(point.x) && Number.isFinite(point.y)
      )),
    }));
    const all = prepared.reduce((acc, entry) => acc.concat(entry.points), []);

    if (!all.length) {
      ctx.fillStyle = COLORS.text;
      ctx.font = '12px system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(opts.empty || 'Waiting for data…', width / 2, height / 2);
      return;
    }

    const pad = { left: 48, right: 12, top: 12, bottom: 22 };
    const plotWidth = Math.max(10, width - pad.left - pad.right);
    const plotHeight = Math.max(10, height - pad.top - pad.bottom);
    let xMin = Infinity;
    let xMax = -Infinity;
    let yMin = Infinity;
    let yMax = -Infinity;
    all.forEach((point) => {
      xMin = Math.min(xMin, point.x);
      xMax = Math.max(xMax, point.x);
      yMin = Math.min(yMin, point.y);
      yMax = Math.max(yMax, point.y);
    });
    if (xMin === xMax) {
      xMin -= 1;
      xMax += 1;
    }
    if (yMin === yMax) {
      const delta = Math.abs(yMin) * 0.1 || 1;
      yMin -= delta;
      yMax += delta;
    }
    const yPad = (yMax - yMin) * 0.08;
    yMin -= yPad;
    yMax += yPad;
    if (opts.zeroBasedY && yMin < 0) yMin = 0;

    const xTo = (x) => pad.left + ((x - xMin) / (xMax - xMin)) * plotWidth;
    const yTo = (y) => pad.top + (1 - (y - yMin) / (yMax - yMin)) * plotHeight;

    ctx.font = FONT;
    ctx.strokeStyle = COLORS.grid;
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i += 1) {
      const value = yMax - ((yMax - yMin) * i) / 4;
      const y = pad.top + (plotHeight * i) / 4;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(width - pad.right, y);
      ctx.stroke();
      ctx.fillStyle = COLORS.text;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(fmtAxis(value), pad.left - 8, y);
    }
    for (let i = 0; i <= 4; i += 1) {
      const value = xMin + ((xMax - xMin) * i) / 4;
      const x = pad.left + (plotWidth * i) / 4;
      ctx.fillStyle = COLORS.text;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(fmtAxis(value), x, height - pad.bottom + 6);
    }

    prepared.forEach((entry) => {
      if (!entry.points.length) return;
      ctx.strokeStyle = entry.color;
      ctx.lineWidth = 1.6;
      ctx.lineJoin = 'round';
      ctx.beginPath();
      entry.points.forEach((point, index) => {
        const x = xTo(point.x);
        const y = yTo(point.y);
        if (index === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      if (entry.dots || entry.points.length === 1) {
        ctx.fillStyle = entry.color;
        entry.points.forEach((point) => {
          ctx.beginPath();
          ctx.arc(xTo(point.x), yTo(point.y), 2.6, 0, Math.PI * 2);
          ctx.fill();
        });
      }
    });
  }

  function legend(element, items) {
    if (!element) return;
    element.textContent = '';
    items.forEach((item) => {
      const wrap = document.createElement('span');
      wrap.className = 'item';
      const swatch = document.createElement('span');
      swatch.className = 'swatch';
      swatch.style.background = item.color;
      const label = document.createElement('span');
      label.textContent = item.label;
      wrap.append(swatch, label);
      if (item.tip) {
        wrap.style.cursor = 'help';
        wrap.addEventListener('mouseenter', () => showTip(wrap, item.tip));
        wrap.addEventListener('mouseleave', hideTip);
      }
      element.appendChild(wrap);
    });
  }

  // ---------------------------------------------------------------- legend tooltip

  let tipEl = null;

  function tipNode() {
    if (!tipEl) {
      tipEl = document.createElement('div');
      tipEl.className = 'legend-tip';
      tipEl.hidden = true;
      document.body.appendChild(tipEl);
    }
    return tipEl;
  }

  function showTip(anchor, lines) {
    const el = tipNode();
    el.textContent = '';
    lines.forEach(([name, value]) => {
      const row = document.createElement('div');
      row.className = 'tip-row';
      const key = document.createElement('span');
      key.textContent = name;
      const val = document.createElement('b');
      val.textContent = value;
      row.append(key, val);
      el.appendChild(row);
    });
    el.hidden = false;
    const rect = anchor.getBoundingClientRect();
    let left = rect.left;
    let top = rect.bottom + 6;
    if (left + el.offsetWidth > window.innerWidth - 4) {
      left = Math.max(4, window.innerWidth - el.offsetWidth - 4);
    }
    if (top + el.offsetHeight > window.innerHeight - 4) {
      top = Math.max(4, rect.top - el.offsetHeight - 6);
    }
    el.style.left = left + 'px';
    el.style.top = top + 'px';
  }

  function hideTip() {
    if (tipEl) tipEl.hidden = true;
  }

  function seriesStats(points) {
    const ys = (points || []).map((point) => point.y);
    if (!ys.length) return null;
    let min = Infinity;
    let max = -Infinity;
    ys.forEach((y) => {
      if (y < min) min = y;
      if (y > max) max = y;
    });
    return { last: ys[ys.length - 1], min, max, count: ys.length };
  }

  function lossTip(points) {
    const stats = seriesStats(points);
    if (!stats) return [['status', 'no data']];
    return [
      ['latest', fmtValue(stats.last)],
      ['min', fmtValue(stats.min)],
      ['max', fmtValue(stats.max)],
      ['points', String(stats.count)],
    ];
  }

  function cerTip(points, key) {
    const rows = (points || [])
      .filter((point) => Number.isFinite(point[key]))
      .map((point) => ['ep ' + point.epoch, (point[key] * 100).toFixed(2) + '%']);
    if (!rows.length) return [['status', 'no data']];
    const values = rows.map((row) => parseFloat(row[1]));
    rows.push(['min', Math.min(...values).toFixed(2) + '%']);
    rows.push(['max', Math.max(...values).toFixed(2) + '%']);
    return rows;
  }

  // ---------------------------------------------------------------- metrics

  function renderMetricList(container, rows, emptyText) {
    if (!container) return;
    if (!rows || !rows.length) {
      container.classList.add('empty');
      container.textContent = emptyText;
      return;
    }
    container.classList.remove('empty');
    container.textContent = '';

    const scales = rows.map((row) => {
      if (Array.isArray(row[1])) {
        return Math.max(...row[1].map((value) => Math.abs(value)), 0);
      }
      return Math.abs(row[1]);
    });
    const max = Math.max(...scales, 1e-9);
    const fragment = document.createDocumentFragment();

    rows.slice(0, 24).forEach(([label, value]) => {
      const row = document.createElement('div');
      row.className = 'metric';

      const name = document.createElement('span');
      name.className = 'metric-name';
      name.textContent = label;
      name.title = label;
      row.appendChild(name);

      if (Array.isArray(value)) {
        const mini = document.createElement('span');
        mini.className = 'minibars';
        const localMax = Math.max(...value.map((item) => Math.abs(item)), 1e-9);
        value.slice(0, 48).forEach((item) => {
          const bar = document.createElement('i');
          bar.style.height = Math.max(2, (Math.abs(item) / localMax) * 22) + 'px';
          bar.title = fmtValue(item);
          mini.appendChild(bar);
        });
        row.appendChild(mini);
      } else {
        const bar = document.createElement('span');
        bar.className = 'metric-bar';
        const fill = document.createElement('i');
        fill.style.width = Math.max(0, Math.min(100, (Math.abs(value) / max) * 100)) + '%';
        bar.appendChild(fill);
        row.appendChild(bar);
      }

      const number = document.createElement('span');
      number.className = 'metric-value';
      number.textContent = Array.isArray(value) ? `${value.length} pts` : fmtValue(value);
      row.appendChild(number);

      fragment.appendChild(row);
    });

    container.appendChild(fragment);
  }

  function renderThroughput(d) {
    const container = $('throughput-stats');
    if (!container) return;
    container.textContent = '';
    const last = d.lastStep || {};
    const hasTokens = last.tokens !== null && last.tokens !== undefined && last.seconds;
    const hasImages = last.images !== null && last.images !== undefined && last.seconds;
    const entries = [
      ['Tokens/s', hasTokens ? fmtCompact(last.tokens / last.seconds) : '—'],
      ['Images/s', hasImages ? fmtCompact(last.images / last.seconds) : '—'],
      ['Step time', last.seconds ? last.seconds.toFixed(2) + ' s' : '—'],
    ];
    entries.forEach(([label, value]) => {
      const stat = document.createElement('div');
      stat.className = 'stat';
      const name = document.createElement('span');
      name.textContent = label;
      const bold = document.createElement('b');
      bold.textContent = value;
      stat.append(name, bold);
      container.appendChild(stat);
    });
  }

  // ---------------------------------------------------------------- attention

  function artifactUrl(relative) {
    return '/artifacts/' + relative.split('/').map(encodeURIComponent).join('/');
  }

  function syncAttention() {
    const grid = $('attention-grid');
    if (!grid) return;
    const all = Array.from(state.images.keys()).sort();
    const rels = all.slice(-MAX_ATTENTION_IMAGES);
    // Forget thumbs that fell out of the latest window.
    state.thumbNodes.forEach((node, rel) => {
      if (!rels.includes(rel)) {
        node.remove();
        state.thumbNodes.delete(rel);
      }
    });
    const empty = grid.querySelector('.empty');
    if (!rels.length) {
      if (!empty) {
        const note = document.createElement('p');
        note.className = 'empty';
        note.textContent = 'No attention artifacts yet.';
        grid.appendChild(note);
      }
      const count = $('attention-count');
      if (count) count.textContent = '';
      return;
    }
    if (empty) empty.remove();

    rels.forEach((rel) => {
      if (state.thumbNodes.has(rel)) return;
      const parts = rel.split('/');
      const label = parts.length > 1 ? `${parts[parts.length - 2]} · ${parts[parts.length - 1]}` : rel;
      const link = document.createElement('a');
      link.className = 'thumb';
      link.href = artifactUrl(rel);
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      const image = document.createElement('img');
      image.loading = 'lazy';
      image.src = artifactUrl(rel);
      image.alt = label;
      const caption = document.createElement('span');
      caption.textContent = label;
      caption.title = rel;
      link.append(image, caption);
      state.thumbNodes.set(rel, link);
      grid.appendChild(link);
    });

    const count = $('attention-count');
    if (count) {
      count.textContent = all.length > rels.length
        ? `latest ${rels.length} of ${all.length} images`
        : `${rels.length} image${rels.length === 1 ? '' : 's'}`;
    }
  }

  // ---------------------------------------------------------------- log tail

  function logBody(event) {
    const copy = {};
    Object.entries(event).forEach(([key, value]) => {
      if (key === 'ts' || key === 'run_id' || key === 'event') return;
      copy[key] = value;
    });
    return JSON.stringify(copy);
  }

  function syncLog() {
    const tail = $('log-tail');
    if (!tail) return;
    if (state.renderedLogs === 0 && state.events.length > MAX_LOG_LINES) {
      state.renderedLogs = state.events.length - MAX_LOG_LINES;
    }
    const pinned = tail.scrollHeight - tail.scrollTop - tail.clientHeight < 48;
    const follow = $('follow-log') ? $('follow-log').checked : true;

    while (state.renderedLogs < state.events.length) {
      const event = state.events[state.renderedLogs];
      state.renderedLogs += 1;
      if (!event || typeof event !== 'object') continue;

      const line = document.createElement('div');
      line.className = 'log-line log-' + String(event.event || 'unknown');

      const time = document.createElement('span');
      time.className = 'log-time';
      time.textContent = clockOf(event.ts) || '—';

      const name = document.createElement('span');
      name.className = 'log-event';
      name.textContent = String(event.event || '?');

      const body = document.createElement('span');
      body.className = 'log-body';
      body.textContent = logBody(event);

      line.append(time, name, body);
      tail.appendChild(line);
    }

    while (tail.childElementCount > MAX_LOG_LINES) {
      tail.removeChild(tail.firstElementChild);
    }
    if (follow || pinned) tail.scrollTop = tail.scrollHeight;
  }

  // ---------------------------------------------------------------- render

  function render() {
    const d = derive();
    state.lastEventTs = d.lastTs || state.lastEventTs;

    const runId = $('run-id');
    if (runId) runId.textContent = d.runId ? `run ${d.runId}` : 'run —';

    const status = d.status || (state.events.length ? 'unknown' : 'idle');
    const badge = $('status-badge');
    if (badge) {
      const known = ['running', 'completed', 'failed', 'idle', 'unknown'];
      badge.className = 'badge ' + (known.includes(status) ? status : 'unknown');
      badge.textContent = status;
    }

    const message = $('status-message');
    if (message) message.textContent = d.message || d.lastError || '';

    const epochValue = $('epoch-value');
    if (epochValue) epochValue.textContent = d.epochDisplay !== null ? String(d.epochDisplay) : '—';

    const fraction = $('epoch-fraction');
    if (fraction) {
      fraction.textContent = d.totalEpochs
        ? `${d.epochDisplay || 0} / ${d.totalEpochs}`
        : d.epochDisplay !== null
          ? String(d.epochDisplay)
          : '—';
    }

    const bar = $('epoch-bar');
    if (bar) {
      let percent = 0;
      if (d.totalEpochs) {
        percent = ((d.epochDisplay || 0) / d.totalEpochs) * 100;
      } else if (status === 'completed') {
        percent = 100;
      }
      bar.style.width = Math.max(0, Math.min(100, percent)) + '%';
    }

    const stepValue = $('step-value');
    if (stepValue) {
      stepValue.textContent = d.step !== null
        ? `${d.step}${d.stepCount ? ` · ${d.stepCount} total` : ''}`
        : '—';
    }

    const lossValue = $('loss-value');
    if (lossValue) lossValue.textContent = d.loss !== null ? fmtValue(d.loss) : '—';

    const cerValue = $('cer-value');
    if (cerValue) {
      const teacher = d.cerTeacher !== null ? (d.cerTeacher * 100).toFixed(2) + '%' : '—';
      const greedy = d.cerGreedy !== null ? (d.cerGreedy * 100).toFixed(2) + '%' : '—';
      cerValue.textContent = `${teacher} / ${greedy}`;
    }

    legend($('loss-legend'), [
      { label: 'step loss', color: COLORS.teal, tip: lossTip(d.lossPoints) },
      { label: 'epoch train', color: COLORS.amber, tip: lossTip(d.epochLossPoints) },
    ]);
    legend($('cer-legend'), [
      { label: 'teacher', color: COLORS.teal, tip: cerTip(d.cerPoints, 'teacher') },
      { label: 'greedy', color: COLORS.violet, tip: cerTip(d.cerPoints, 'greedy') },
    ]);

    chart($('loss-chart'), [
      { points: d.lossPoints, color: COLORS.teal },
      { points: d.epochLossPoints, color: COLORS.amber, dots: true },
    ], { empty: 'Waiting for step / epoch_end events…' });

    chart($('cer-chart'), [
      {
        points: d.cerPoints
          .filter((point) => point.teacher !== null)
          .map((point) => ({ x: point.epoch, y: point.teacher * 100 })),
        color: COLORS.teal,
        dots: true,
      },
      {
        points: d.cerPoints
          .filter((point) => point.greedy !== null)
          .map((point) => ({ x: point.epoch, y: point.greedy * 100 })),
        color: COLORS.violet,
        dots: true,
      },
    ], { empty: 'Waiting for epoch_end CER…', zeroBasedY: true });

    chart($('grad-chart'), [
      { points: d.gradPoints, color: COLORS.rose },
    ], { empty: 'Waiting for step grad_norm…', zeroBasedY: true });

    chart($('throughput-chart'), [
      { points: d.throughputPoints, color: COLORS.blue },
    ], { empty: 'Waiting for throughput…', zeroBasedY: true });

    renderThroughput(d);
    renderMetricList($('lr-groups'), lrRows(d.lr), 'Waiting for epoch_start…');
    renderMetricList($('gate-metrics'), d.gateRows, 'Waiting for epoch_end…');
    renderMetricList($('encoder-metrics'), d.encoderRows, 'Waiting for diagnostics…');

    syncAttention();
    syncLog();
    syncControlSchema();
    updateControlButtons();
    updateControlStatus();

    const updated = $('updated');
    if (updated) {
      if (d.lastTs) {
        updated.textContent = 'last event ' + timeAgo(d.lastTs) + (state.streamOpen ? '' : ' · reconnecting');
      } else {
        updated.textContent = state.streamOpen ? 'stream connected' : 'no events yet';
      }
    }
  }

  // ------------------------------------------------------------ controls

  function lrFromSlider(value) {
    return Math.pow(10, Number(value));
  }

  function sliderFromLr(lr) {
    const value = Number(lr);
    const exponent = Math.log10(Number.isFinite(value) && value > 0 ? value : 1e-7);
    return Math.min(LR_SLIDER_MAX, Math.max(LR_SLIDER_MIN, exponent));
  }

  function fmtSci(value) {
    return Number.isFinite(value) ? value.toExponential(2) : '—';
  }

  function groupFamily(groupId) {
    const id = String(groupId || '');
    if (id.startsWith('encoder')) return 'encoder';
    if (id.startsWith('decoder')) return 'decoder';
    return 'other';
  }

  function buildLrControls() {
    const host = $('lr-controls');
    if (!host || host.dataset.ready === '1') return;
    host.dataset.ready = '1';
    host.textContent = '';
    LR_CONTROL_KEYS.forEach((key) => {
      const row = document.createElement('div');
      row.className = 'lr-row';

      const label = document.createElement('label');
      label.textContent = LR_CONTROL_LABELS[key];
      label.htmlFor = 'lr-slider-' + key;

      const input = document.createElement('input');
      input.type = 'range';
      input.id = 'lr-slider-' + key;
      input.min = String(LR_SLIDER_MIN);
      input.max = String(LR_SLIDER_MAX);
      input.step = '0.01';
      input.value = String(sliderFromLr(control.lr[key]));

      const output = document.createElement('output');
      output.textContent = fmtSci(control.lr[key]);

      input.addEventListener('input', () => {
        const value = lrFromSlider(input.value);
        control.lr[key] = value;
        output.textContent = fmtSci(value);
        markControlDirty();
        scheduleStagedPost();
      });
      input.addEventListener('change', () => {
        const value = lrFromSlider(input.value);
        control.lr[key] = value;
        output.textContent = fmtSci(value);
        markControlDirty();
        flushStaged();
      });

      control.lrInputs[key] = input;
      control.lrReadouts[key] = output;
      row.append(label, input, output);
      host.appendChild(row);
    });
  }

  function syncShortcuts() {
    Object.entries(control.shortcuts).forEach(([family, box]) => {
      if (!box) return;
      let total = 0;
      let checked = 0;
      control.freezeInputs.forEach((input, id) => {
        if (groupFamily(id) !== family) return;
        total += 1;
        if (input.checked) checked += 1;
      });
      box.checked = total > 0 && checked === total;
      box.indeterminate = checked > 0 && checked < total;
    });
  }

  function buildFreezeControls(groups) {
    const host = $('freeze-controls');
    if (!host) return;
    host.textContent = '';
    host.classList.remove('empty');
    control.freezeInputs.clear();
    control.shortcuts = {};

    const families = [
      ['encoder', 'Encoder'],
      ['decoder', 'Decoder'],
      ['other', 'Other'],
    ];
    families.forEach(([family, title]) => {
      const items = groups.filter(
        (group) => group && typeof group === 'object' && groupFamily(group.id) === family
      );
      if (!items.length) return;

      const row = document.createElement('div');
      row.className = 'freeze-row';
      const heading = document.createElement('div');
      heading.className = 'freeze-family';
      heading.textContent = title;
      row.appendChild(heading);

      const list = document.createElement('div');
      list.className = 'freeze-items';
      items.forEach((group) => {
        const id = String(group.id);
        if (control.freezeInputs.has(id)) return;
        const label = document.createElement('label');
        label.className = 'freeze-item';
        const box = document.createElement('input');
        box.type = 'checkbox';
        box.value = id;
        box.checked = control.freeze.has(id);
        box.addEventListener('change', () => {
          if (box.checked) control.freeze.add(id);
          else control.freeze.delete(id);
          syncShortcuts();
          markControlDirty();
          flushStaged();
        });
        const text = document.createElement('span');
        text.textContent = String(group.label || id);
        const count = num(group.params);
        if (count !== null) text.title = `${id} · ${Math.round(count).toLocaleString()} params`;
        label.append(box, text);
        list.appendChild(label);
        control.freezeInputs.set(id, box);
      });
      row.appendChild(list);
      host.appendChild(row);
    });

    const shortcuts = document.createElement('div');
    shortcuts.className = 'freeze-shortcuts';
    [['encoder', 'Freeze all encoder'], ['decoder', 'Freeze all decoder']].forEach(
      ([family, text]) => {
        const label = document.createElement('label');
        label.className = 'freeze-item';
        const box = document.createElement('input');
        box.type = 'checkbox';
        box.addEventListener('change', () => {
          control.freezeInputs.forEach((input, id) => {
            if (groupFamily(id) !== family) return;
            input.checked = box.checked;
            if (box.checked) control.freeze.add(id);
            else control.freeze.delete(id);
          });
          syncShortcuts();
          markControlDirty();
          flushStaged();
        });
        control.shortcuts[family] = box;
        const span = document.createElement('span');
        span.textContent = text;
        label.append(box, span);
        shortcuts.appendChild(label);
      }
    );
    host.appendChild(shortcuts);
    syncShortcuts();
  }

  function syncControlSchema() {
    if (control.schema) return;
    for (let index = state.events.length - 1; index >= 0; index -= 1) {
      const event = state.events[index];
      if (!event || event.event !== 'control_schema') continue;
      const groups = Array.isArray(event.groups) ? event.groups : [];
      if (!groups.length) return;
      control.schema = groups;
      control.schemaSignature = JSON.stringify(groups);
      if (event.lr && typeof event.lr === 'object') control.schemaLr = event.lr;
      buildFreezeControls(groups);
      if (control.snapshot) applyControlSnapshot(control.snapshot, !control.dirty);
      return;
    }
  }

  function updateControlButtons() {
    const pause = $('btn-pause');
    if (!pause) return;
    const paused = Boolean(control.snapshot && control.snapshot.paused);
    pause.textContent = paused ? 'Resume' : 'Pause';
    pause.dataset.paused = paused ? '1' : '0';
  }

  function latestControlEvent() {
    const start = Math.max(0, state.events.length - 500);
    for (let index = state.events.length - 1; index >= start; index -= 1) {
      const event = state.events[index];
      if (event && event.event === 'control' && event.action) return event;
    }
    return null;
  }

  function updateControlStatus() {
    const status = $('control-status');
    const dirtyBadge = $('control-dirty');
    if (dirtyBadge) dirtyBadge.hidden = !control.dirty;
    if (!status) return;
    const snapshot = control.snapshot;
    if (!snapshot) {
      status.textContent = 'connecting…';
      return;
    }
    let line = 'running';
    if (snapshot.stop) {
      line = snapshot.stop === 'restart' ? 'stopping · restart pending' : 'stopping';
    } else if (snapshot.paused) {
      line = 'paused';
    }
    const bits = [line, `seq ${snapshot.seq != null ? snapshot.seq : 0}`];
    const event = latestControlEvent();
    if (event && (event.action === 'paused' || event.action === 'resumed')) {
      bits.push(`last ${event.action}${event.step != null ? ` @ step ${event.step}` : ''}`);
    }
    if (control.dirty) bits.push('staged');
    status.textContent = bits.join(' · ');
  }

  function stagedLrFromSnapshot(snapshot) {
    const staged = snapshot && snapshot.staged && typeof snapshot.staged === 'object'
      ? snapshot.staged
      : {};
    const lr = staged.lr && typeof staged.lr === 'object' ? staged.lr : {};
    const useSchema = Number(snapshot && snapshot.seq) === 0 ? control.schemaLr : null;
    const out = {};
    LR_CONTROL_KEYS.forEach((key) => {
      const source = useSchema && useSchema[key] != null ? useSchema[key] : lr[key];
      const value = Number(source);
      if (Number.isFinite(value) && value > 0) out[key] = value;
    });
    return out;
  }

  function applyControlSnapshot(snapshot, force) {
    if (!snapshot || typeof snapshot !== 'object') return;
    control.snapshot = snapshot;
    if (force || !control.dirty) {
      const lr = stagedLrFromSnapshot(snapshot);
      LR_CONTROL_KEYS.forEach((key) => {
        if (!(key in lr)) return;
        control.lr[key] = lr[key];
        const input = control.lrInputs[key];
        if (input) input.value = String(sliderFromLr(lr[key]));
        const output = control.lrReadouts[key];
        if (output) output.textContent = fmtSci(lr[key]);
      });
      const staged = snapshot.staged && typeof snapshot.staged === 'object'
        ? snapshot.staged
        : {};
      const freeze = Array.isArray(staged.freeze) ? staged.freeze : [];
      control.freeze = new Set(freeze.map(String));
      control.freezeInputs.forEach((input, id) => {
        input.checked = control.freeze.has(id);
      });
      syncShortcuts();
      control.dirty = false;
    }
    updateControlButtons();
    updateControlStatus();
  }

  async function fetchControl() {
    try {
      const response = await fetch('/api/control', { cache: 'no-store' });
      if (!response.ok) return null;
      return await response.json();
    } catch (error) {
      return null;
    }
  }

  async function postControl(payload) {
    try {
      const response = await fetch('/api/control', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      let data = null;
      try {
        data = await response.json();
      } catch (error) {
        data = null;
      }
      return { ok: response.ok, data };
    } catch (error) {
      return { ok: false, data: null };
    }
  }

  function markControlDirty() {
    control.dirty = true;
    control.editSeq += 1;
    updateControlStatus();
  }

  function stagedPayload() {
    return {
      action: 'staged',
      lr: {
        pixel: control.lr.pixel,
        decoder: control.lr.decoder,
        xattn: control.lr.xattn,
      },
      freeze: Array.from(control.freeze).sort(),
    };
  }

  async function flushStaged() {
    if (control.debounce) {
      clearTimeout(control.debounce);
      control.debounce = null;
    }
    const submitted = control.editSeq;
    const { ok, data } = await postControl(stagedPayload());
    if (!ok) {
      updateControlStatus();
      return;
    }
    if (data) control.snapshot = data;
    if (data && submitted === control.editSeq) {
      applyControlSnapshot(data, true);
    }
    updateControlStatus();
  }

  function scheduleStagedPost() {
    if (control.debounce) clearTimeout(control.debounce);
    control.debounce = setTimeout(() => {
      control.debounce = null;
      flushStaged();
    }, CONTROL_DEBOUNCE_MS);
  }

  async function refreshControl() {
    const data = await fetchControl();
    if (data) applyControlSnapshot(data, false);
  }

  async function controlAction(action, question) {
    if (question && typeof window.confirm === 'function' && !window.confirm(question)) {
      return;
    }
    const { ok, data } = await postControl({ action });
    if (ok && data) {
      control.dirty = false;
      applyControlSnapshot(data, true);
    }
  }

  function bootControls() {
    buildLrControls();

    const pause = $('btn-pause');
    if (pause) {
      pause.addEventListener('click', () => {
        const paused = Boolean(control.snapshot && control.snapshot.paused);
        controlAction(paused ? 'resume' : 'pause');
      });
    }
    const stop = $('btn-stop');
    if (stop) {
      stop.addEventListener('click', () => {
        controlAction('stop', 'Stop training? It will stop after the current step and save last.pth.');
      });
    }
    const restart = $('btn-restart');
    if (restart) {
      restart.addEventListener('click', () => {
        controlAction(
          'restart',
          'Restart from scratch with the staged LR/freeze changes?\n\nThis WIPES the run directory (checkpoints, logs, attention images) and trains from epoch 0.'
        );
      });
    }
    const reset = $('btn-reset');
    if (reset) {
      reset.addEventListener('click', async () => {
        if (control.debounce) {
          clearTimeout(control.debounce);
          control.debounce = null;
        }
        control.dirty = false;
        const data = await fetchControl();
        if (data) applyControlSnapshot(data, true);
      });
    }

    updateControlStatus();
    refreshControl();
    setInterval(refreshControl, CONTROL_POLL_MS);
  }

  // ---------------------------------------------------------------- boot

  async function loadSnapshot() {
    try {
      const response = await fetch('/api/state', { cache: 'no-store' });
      if (!response.ok) return;
      const payload = await response.json();
      (payload.events || []).forEach((event) => {
        if (event && typeof event === 'object') ingestSnapshot(event);
      });
      (payload.files || []).forEach((path) => addImage(path));
    } catch (error) {
      // A missing snapshot is fine; the SSE stream still fills the page.
      console.warn('dashboard: snapshot unavailable', error);
    }
  }

  function connectEvents() {
    if (typeof EventSource === 'undefined') return;
    const source = new EventSource('/events');
    state.source = source;

    source.onopen = () => {
      state.streamOpen = true;
      schedule();
    };
    source.onerror = () => {
      state.streamOpen = false;
      schedule(); // EventSource retries automatically
    };
    source.onmessage = (message) => {
      state.streamOpen = true;
      let event;
      try {
        event = JSON.parse(message.data);
      } catch (error) {
        return;
      }
      if (event && typeof event === 'object') ingestStream(event);
    };
  }

  function boot() {
    setInterval(() => {
      if (state.lastEventTs) {
        const updated = $('updated');
        if (updated) {
          updated.textContent = 'last event ' + timeAgo(state.lastEventTs)
            + (state.streamOpen ? '' : ' · reconnecting');
        }
      }
    }, 1000);

    window.addEventListener('resize', schedule);
    const follow = $('follow-log');
    if (follow) {
      follow.addEventListener('change', () => {
        const tail = $('log-tail');
        if (follow.checked && tail) tail.scrollTop = tail.scrollHeight;
      });
    }

    loadSnapshot().then(() => {
      render();
      bootControls();
      connectEvents();
    });
  }

  boot();
})();
