/* Herbert UI: JS vanilla (ES2020). Todo texto externo se inserta con textContent / nodos DOM. */
(function () {
  'use strict';

  const t = (k, v) => window.I18N.t(k, v);
  const $ = (id) => document.getElementById(id);

  const ADVERT_MAX = 50000;
  const MESSAGE_MAX = 20000;

  /* ======================= Iconos (SVG por DOM) ======================= */
  const ICONS = {
    menu: ['M2 4h12', 'M2 8h12', 'M2 12h12'],
    grid: ['M2 2h5v5H2z', 'M9 2h5v5H9z', 'M2 9h5v5H2z', 'M11.5 9v5', 'M9 11.5h5'],
    search: ['M7 12A5 5 0 1 0 7 2a5 5 0 0 0 0 10z', 'M11 11l3.5 3.5'],
    plus: ['M8 3v10', 'M3 8h10'],
    x: ['M3.5 3.5l9 9', 'M12.5 3.5l-9 9'],
    minimize: ['M3 8h10'],
    maximize: ['M3.5 3.5h9v9h-9z'],
    restore: ['M5.5 5.5h7v7h-7z', 'M3.5 10.5v-7h7'],
    chevron: ['M4 6l4 4 4-4'],
    arrowUp: ['M8 13V3', 'M3.5 7.5L8 3l4.5 4.5'],
    up: ['M4 10l4-4 4 4'],
    down: ['M4 6l4 4 4-4'],
    pencil: ['M10.5 2.5l3 3L5 14H2v-3z'],
    check: ['M3 8.5l3.5 3.5L13 4.5'],
    upload: ['M8 11V2', 'M4.5 5.5L8 2l3.5 3.5', 'M2.5 11v2.5h11V11'],
    doc: ['M4 2h5l3 3v9H4z', 'M9 2v3h3']
  };
  const FILLED = { stop: ['M4 4h8v8H4z'] };

  function icon(name) {
    const NS = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(NS, 'svg');
    svg.setAttribute('viewBox', '0 0 16 16');
    svg.setAttribute('aria-hidden', 'true');
    svg.setAttribute('focusable', 'false');
    const filled = FILLED[name];
    const paths = filled || ICONS[name] || [];
    svg.setAttribute('fill', filled ? 'currentColor' : 'none');
    if (!filled) {
      svg.setAttribute('stroke', 'currentColor');
      svg.setAttribute('stroke-width', '1.4');
      svg.setAttribute('stroke-linecap', 'round');
      svg.setAttribute('stroke-linejoin', 'round');
    }
    paths.forEach((d) => {
      const p = document.createElementNS(NS, 'path');
      p.setAttribute('d', d);
      svg.appendChild(p);
    });
    return svg;
  }

  /* ======================= Helper DOM ======================= */
  function el(tag, props, ...children) {
    const e = document.createElement(tag);
    if (props) {
      for (const [k, v] of Object.entries(props)) {
        if (v == null || v === false) continue;
        if (k === 'class') e.className = v;
        else if (k === 'text') e.textContent = v;
        else if (k === 'on') for (const [ev, fn] of Object.entries(v)) e.addEventListener(ev, fn);
        else if (k === 'dataset') Object.assign(e.dataset, v);
        else e.setAttribute(k, v === true ? '' : String(v));
      }
    }
    for (const c of children) {
      if (c == null || c === false) continue;
      e.append(c instanceof Node ? c : document.createTextNode(String(c)));
    }
    return e;
  }

  /* ======================= Estado ======================= */
  const S = {
    sessions: [],
    activeId: null,
    providers: [],
    anonModel: '',
    lang: 'es',
    messages: {},       // sid -> Message[]
    loaded: new Set(),  // sid con mensajes cargados
    drafts: {},         // sid -> texto
    scrolls: {},        // sid -> scrollTop
    nums: {},           // sid -> número de sesión por defecto
    numCounter: 0,
    maximized: false,
    search: { open: false, q: '', idx: -1 },
    cmd: { items: [], sel: 0, mode: null, start: 0 },
    kb: null,           // KbStatus
    kbPending: false
  };

  const active = () => S.sessions.find((s) => s.id === S.activeId) || null;
  const providerOf = (id) => S.providers.find((p) => p.id === id) || null;

  function sessionTitle(s) {
    if (s.title) return s.title;
    if (!S.nums[s.id]) S.nums[s.id] = ++S.numCounter;
    return t('session.default', { n: S.nums[s.id] });
  }

  function upsertSession(info) {
    if (!info || !info.id) return;
    if (!S.nums[info.id]) S.nums[info.id] = ++S.numCounter;
    const i = S.sessions.findIndex((s) => s.id === info.id);
    if (i >= 0) {
      if (!info.usage && S.sessions[i].usage) info.usage = S.sessions[i].usage; // el evento puede omitirlo
      S.sessions[i] = info;
    } else S.sessions.push(info);
  }

  /* ======================= API ======================= */
  async function callApi(method, args, quiet) {
    let res;
    try {
      res = await window.pywebview.api[method](...args);
    } catch (e) {
      res = { ok: false, error: { code: 'internal', detail: String((e && e.message) || e) } };
    }
    if (!res || typeof res !== 'object') res = { ok: false, error: { code: 'internal' } };
    if (!res.ok && !quiet) toastError(res.error);
    return res;
  }
  const api = (method, ...args) => callApi(method, args, false);
  const apiQuiet = (method, ...args) => callApi(method, args, true);

  /* ======================= Toasts ======================= */
  function toast(kind, msg, detail) {
    const box = $('toasts');
    const node = el('div', { class: 'toast ' + kind, role: kind === 'info' ? 'status' : 'alert' },
      el('div', { class: 't-body' },
        el('div', { text: msg }),
        detail ? el('div', { class: 't-detail', text: String(detail).slice(0, 240) }) : null),
      el('button', { class: 'icon-btn sm', type: 'button', 'aria-label': t('aria.dismiss'), title: t('aria.dismiss'),
        on: { click: () => node.remove() } }, icon('x')));
    box.appendChild(node);
    while (box.children.length > 4) box.firstChild.remove();
    setTimeout(() => node.remove(), kind === 'info' ? 4500 : 8000);
  }
  function toastError(err) {
    const code = err && err.code;
    toast('error', window.I18N.errorText(code), err && err.detail);
  }

  /* ======================= Popovers ======================= */
  let pop = null;
  function openPopover(anchor, build, opts) {
    opts = opts || {};
    if (pop && pop.anchor === anchor) { closePopover(); return null; }
    closePopover();
    const p = el('div', { class: 'popover', role: 'dialog' });
    if (opts.width) p.style.width = opts.width + 'px';
    $('popoverHost').appendChild(p);
    pop = { el: p, anchor, up: !!opts.up, onClose: opts.onClose };
    pop.reposition = () => {
      const r = anchor.getBoundingClientRect();
      const pw = p.offsetWidth, ph = p.offsetHeight;
      let left = opts.alignRight ? r.right - pw : r.left;
      left = Math.max(8, Math.min(left, window.innerWidth - pw - 8));
      let top = pop.up ? r.top - ph - 6 : r.bottom + 6;
      if (top + ph > window.innerHeight - 8) top = Math.max(8, window.innerHeight - ph - 8);
      if (top < 8) top = 8;
      p.style.left = left + 'px';
      p.style.top = top + 'px';
    };
    build(p);
    pop.reposition();
    anchor.setAttribute('aria-expanded', 'true');
    return p;
  }
  function closePopover() {
    if (!pop) return;
    const { el: e, anchor, onClose } = pop;
    pop = null;
    e.remove();
    anchor.setAttribute('aria-expanded', 'false');
    if (onClose) onClose();
  }

  /* ======================= Modales ======================= */
  let modalPrevFocus = null;
  let modalOnClose = null;
  function openModal(build, onClose) {
    closeModal();
    modalPrevFocus = document.activeElement;
    modalOnClose = onClose || null;
    const ov = $('overlay');
    const box = el('div', { class: 'modal', role: 'dialog', 'aria-modal': 'true' });
    build(box);
    ov.replaceChildren(box);
    ov.hidden = false;
    ov.onmousedown = (e) => { if (e.target === ov) closeModal(); };
    const first = box.querySelector('textarea, input, button.primary, button');
    if (first) first.focus();
  }
  function closeModal() {
    const ov = $('overlay');
    if (ov.hidden) return;
    ov.hidden = true;
    ov.replaceChildren();
    const cb = modalOnClose; modalOnClose = null;
    if (cb) cb();
    if (modalPrevFocus && modalPrevFocus.focus) { try { modalPrevFocus.focus(); } catch (e) { /* noop */ } }
    modalPrevFocus = null;
  }
  function confirmModal(title, msg, okLabel) {
    return new Promise((resolve) => {
      let done = false;
      const finish = (v) => { if (done) return; done = true; resolve(v); closeModal(); };
      openModal((box) => {
        box.append(
          el('h3', { text: title }),
          el('p', { text: msg }),
          el('div', { class: 'modal-actions' },
            el('button', { class: 'btn', type: 'button', text: t('common.cancel'), on: { click: () => finish(false) } }),
            el('button', { class: 'btn danger', type: 'button', text: okLabel, on: { click: () => finish(true) } })));
      }, () => { if (!done) { done = true; resolve(false); } });
    });
  }

  /* ======================= Logo (bloques) ======================= */
  const GLYPHS = {
    h: ['X...', 'X...', 'XXX.', 'X..X', 'X..X', 'X..X', 'X..X'],
    e: ['....', '....', '.XX.', 'X--X', 'XXXX', 'X...', '.XXX'],
    r: ['....', '....', 'X.XX', 'XX..', 'X...', 'X...', 'X...'],
    b: ['X...', 'X...', 'XXX.', 'X--X', 'X--X', 'X--X', 'XXX.'],
    t: ['.X..', '.X..', 'XXX.', '.X..', '.X..', '.X..', '.XX.']
  };
  function buildLogo() {
    const NS = 'http://www.w3.org/2000/svg';
    const word = 'herbert';
    const cols = word.length * 5 - 1;
    const svg = document.createElementNS(NS, 'svg');
    svg.setAttribute('viewBox', '0 0 ' + cols + ' 7');
    svg.setAttribute('shape-rendering', 'crispEdges');
    svg.setAttribute('aria-hidden', 'true');
    [...word].forEach((ch, li) => {
      GLYPHS[ch].forEach((row, y) => {
        [...row].forEach((c, x) => {
          if (c === '.') return;
          const r = document.createElementNS(NS, 'rect');
          r.setAttribute('x', String(li * 5 + x));
          r.setAttribute('y', String(y));
          r.setAttribute('width', '1');
          r.setAttribute('height', '1');
          r.setAttribute('fill', c === '-' ? '#1f1f1f' : '#2e2e2e');
          svg.appendChild(r);
        });
      });
    });
    $('logo').replaceChildren(svg);
  }

  /* ======================= i18n estático ======================= */
  function applyStaticI18n() {
    document.documentElement.lang = S.lang;
    document.querySelectorAll('[data-i18n-aria]').forEach((n) => {
      const v = t(n.getAttribute('data-i18n-aria'));
      n.setAttribute('aria-label', v);
      if (n.tagName === 'BUTTON') n.setAttribute('title', v);
    });
    document.querySelectorAll('[data-i18n-ph]').forEach((n) => n.setAttribute('placeholder', t(n.getAttribute('data-i18n-ph'))));
  }
  function applyIcons() {
    document.querySelectorAll('[data-icon]').forEach((n) => {
      if (!n.firstChild) n.appendChild(icon(n.getAttribute('data-icon')));
    });
  }

  /* ======================= Render ======================= */
  function renderAll() {
    renderTopbar();
    renderThread();
    renderComposer();
  }

  function renderTopbar() {
    const s = active();
    $('modelLabel').textContent = (s && s.model) ? s.model : t('tab.noModel');

    const tabs = $('tabs');
    tabs.replaceChildren();
    S.sessions.forEach((x) => {
      const title = sessionTitle(x);
      const isActive = x.id === S.activeId;
      const tab = el('div', { class: 'tab', role: 'presentation', dataset: { active: String(isActive), sid: x.id } },
        el('button', { class: 't-main', type: 'button', role: 'tab', 'aria-selected': String(isActive), tabindex: isActive ? '0' : '-1',
          on: { click: () => switchSession(x.id) } },
          icon('pencil'),
          el('span', { class: 't-title', text: title }),
          (x.generating && !isActive) ? el('span', { class: 'dot-gen', role: 'img', 'aria-label': t('aria.generatingBg'), title: t('aria.generatingBg') }) : null),
        el('button', { class: 't-close', type: 'button', 'aria-label': t('aria.closeSession', { title }), title: t('aria.closeSession', { title }),
          on: { click: (e) => { e.stopPropagation(); closeSession(x.id); } } }, icon('x')));
      tabs.appendChild(tab);
    });

    document.querySelectorAll('.lang button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.lang === S.lang)));
    const mx = $('btnMax');
    mx.replaceChildren(icon(S.maximized ? 'restore' : 'maximize'));
    const lbl = t(S.maximized ? 'aria.restore' : 'aria.maximize');
    mx.setAttribute('aria-label', lbl);
    mx.setAttribute('title', lbl);
  }

  function lastAssistant(msgs) {
    for (let i = msgs.length - 1; i >= 0; i--) if (msgs[i].role === 'assistant') return msgs[i];
    return null;
  }

  function exportReason(s, lastA) {
    if (s.exporting || s.generating || s.validating) return t('reason.busy');
    const v = s.validation;
    if (!v || !lastA || v.draft_id !== lastA.id) return t('reason.noValidation');
    if (v.status === 'failed') return t('reason.failed');
    return t('reason.pending');
  }

  function renderThread() {
    const s = active();
    const scroll = $('scroll');
    const thread = $('thread');
    const prevTop = scroll.scrollTop;
    const nearBottom = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 90;
    thread.replaceChildren();
    if (!s) { $('panel').classList.add('empty'); return; }
    const msgs = S.messages[s.id] || [];
    $('panel').classList.toggle('empty', msgs.length === 0 && !s.generating);
    const lastA = lastAssistant(msgs);

    msgs.forEach((m) => {
      if (m.role === 'user') {
        thread.appendChild(el('div', { class: 'msg msg-user', text: m.content }));
      } else if (m.role === 'system_note') {
        thread.appendChild(el('div', { class: 'msg msg-note', text: m.content }));
      } else {
        const wrap = el('div', { class: 'msg msg-assistant' });
        const md = el('div', { class: 'md' });
        window.HerbertMD.render(m.content, md);
        wrap.appendChild(md);
        if (m.unmatched && m.unmatched.length) {
          wrap.appendChild(el('div', { class: 'msg-warn', text: t('msg.unmatched', { n: m.unmatched.length }) }));
        }
        if (lastA && m.id === lastA.id) appendActions(wrap, s, lastA);
        thread.appendChild(wrap);
      }
    });

    if (s.generating) {
      thread.appendChild(el('div', { class: 'msg msg-assistant' },
        el('div', { class: 'thinking', role: 'status' },
          el('span', { class: 'dots', 'aria-hidden': 'true' }, el('i'), el('i'), el('i')),
          el('span', { text: t('thinking') }))));
    }

    if (S.pendingBottom === s.id) { scroll.scrollTop = scroll.scrollHeight; S.pendingBottom = null; }
    else if (S.restoreScroll === s.id) { scroll.scrollTop = S.scrolls[s.id] != null ? S.scrolls[s.id] : scroll.scrollHeight; S.restoreScroll = null; }
    else scroll.scrollTop = nearBottom && s.generating ? scroll.scrollHeight : prevTop;
    applySearch(false);
  }

  function appendActions(wrap, s, lastA) {
    const busy = s.generating || s.validating;
    const canExport = s.can_export && !s.exporting && !s.generating;
    const reason = canExport ? '' : exportReason(s, lastA);

    const exportBtn = (fmt, key) => {
      const b = el('button', { class: 'btn', type: 'button', 'aria-disabled': String(!canExport),
        title: reason || null, text: s.exporting ? t('actions.exporting') : t(key),
        on: { click: () => { if (canExport) api('export', s.id, fmt); } } });
      return b;
    };
    wrap.appendChild(el('div', { class: 'actions' },
      el('button', { class: 'btn', type: 'button', 'aria-disabled': String(busy),
        text: s.validating ? t('actions.validating') : t('actions.validate'),
        on: { click: () => { if (!busy) api('validate', s.id); } } }),
      exportBtn('docx', 'actions.exportDocx'),
      exportBtn('pdf', 'actions.exportPdf')));

    const v = s.validation;
    if (v && v.draft_id === lastA.id) wrap.appendChild(validationPanel(s, v));
  }

  function validationPanel(s, v) {
    const box = el('section', { class: 'vpanel', 'aria-label': t('validation.title') });
    box.appendChild(el('h4', { text: t('validation.title') }));
    if (v.status === 'failed') {
      box.appendChild(el('div', { class: 'v-fail', role: 'alert' },
        el('span', { text: t('validation.failed') }),
        el('button', { class: 'btn', type: 'button', text: t('validation.retry'),
          'aria-disabled': String(!!s.validating), on: { click: () => { if (!s.validating) api('validate', s.id); } } })));
      if (v.detail) box.appendChild(el('div', { class: 'v-detail', text: window.I18N.errorText(v.detail) }));
      return box;
    }
    const items = v.items || [];
    if (v.status === 'ok' && !items.length) {
      box.appendChild(el('div', { class: 'v-ok', text: t('validation.ok') }));
    } else {
      box.appendChild(el('div', { class: 'v-warn', text: t('validation.unbacked') }));
      const list = el('ul', { class: 'vlist' });
      items.forEach((it) => {
        const cb = el('input', { type: 'checkbox', on: { change: async () => {
          cb.disabled = true;
          const res = await api('acknowledge', s.id, [it.id]);
          if (res.ok && res.validation) {
            const ss = S.sessions.find((x) => x.id === s.id);
            if (ss) {
              ss.validation = res.validation;
              ss.can_export = computeCanExport(ss);
            }
          }
          renderThread();
        } } });
        cb.checked = !!it.acknowledged;
        if (it.acknowledged) cb.disabled = true; // el contrato solo permite aceptar
        list.appendChild(el('li', { class: 'vitem' },
          el('label', null, cb,
            el('span', { class: 'v-text' },
              el('span', { text: it.text }),
              el('span', { class: 'v-meta', text: t('validation.kind.' + it.kind) + ' · ' + t('validation.source.' + it.source) + ' · ' + t('validation.accept') })))));
      });
      box.appendChild(list);
    }
    if (v.detail) box.appendChild(el('div', { class: 'v-detail', text: v.detail }));
    return box;
  }

  // Estimación local entre eventos (Python es la fuente de verdad y lo corrige con el evento session).
  function computeCanExport(s) {
    const v = s.validation;
    if (!v || v.status === 'failed') return false;
    return (v.items || []).every((i) => i.acknowledged);
  }

  function renderComposer() {
    const s = active();
    $('btnModelLabel').textContent = (s && s.model) ? s.model : t('tab.noModel');
    const send = $('btnSend');
    const gen = !!(s && s.generating);
    const mode = gen ? 'stop' : 'send';
    if (send.dataset.mode !== mode) {
      send.dataset.mode = mode;
      send.replaceChildren(icon(gen ? 'stop' : 'arrowUp'));
      send.classList.toggle('stop', gen);
    }
    const lbl = t(gen ? 'aria.stop' : 'aria.send');
    send.setAttribute('aria-label', lbl);
    send.setAttribute('title', lbl);
    send.disabled = gen ? false : $('input').value.trim() === '';

    const parts = [];
    if (s) {
      parts.push(s.cv_name || t('status.noCv'));
      parts.push(s.has_advert ? t('status.advertYes') : t('status.advertNo'));
      const p = providerOf(s.provider);
      if (p) parts.push(p.label);
    }
    $('statusText').textContent = parts.join(' · ');
    renderUsage();
    renderAnon();
  }

  /* ----- Progreso de anonimización local (por sesión) ----- */
  S.anon = {}; // sid -> { done, total }
  function renderAnon() {
    let box = document.getElementById('anonProgress');
    if (!box) {
      const row = document.querySelector('.status-row');
      if (!row || !row.parentNode) return;
      const bar = el('progress', { class: 'anon-bar', max: '1', value: '0', 'aria-hidden': 'true' });
      box = el('div', { id: 'anonProgress', class: 'anon-progress', role: 'status', hidden: true },
        el('span', { class: 'spinner', 'aria-hidden': 'true' }), el('span', { class: 'anon-text' }), bar);
      row.parentNode.insertBefore(box, row);
    }
    const a = S.activeId ? S.anon[S.activeId] : null;
    if (!a) { box.hidden = true; return; }
    const total = Math.max(1, a.total);
    const txt = t('anon.progress', { done: Math.min(a.done, total), total });
    const tn = box.querySelector('.anon-text');
    if (tn.textContent !== txt) tn.textContent = txt;
    const bar = box.querySelector('.anon-bar');
    bar.max = total; bar.value = Math.min(a.done, total);
    box.hidden = false;
  }
  function clearAnon(sid) {
    if (sid) delete S.anon[sid]; else S.anon = {};
    renderAnon();
  }

  /* ----- Uso / coste ----- */
  function fmtTok(n) {
    n = Number(n) || 0;
    if (n >= 1e6) return (n / 1e6).toFixed(1) + 'M';
    if (n >= 1000) return (n / 1000).toFixed(1) + 'k';
    return String(Math.round(n));
  }
  function fmtCost(c) {
    c = Number(c) || 0;
    return '$' + (c > 0 && c < 0.01 ? c.toFixed(4) : c.toFixed(3));
  }
  const fmtBudget = (b) => '$' + (Number(b) || 0).toFixed(2);

  function usageLevel(u) {
    const b = Number(u.budget_usd) || 0;
    if (b <= 0) return '';
    const r = (Number(u.cost_usd) || 0) / b;
    return r >= 1 ? 'err' : (r >= 0.8 ? 'warn' : '');
  }

  function renderUsage() {
    const pill = $('usagePill');
    const s = active();
    const u = s && s.usage;
    const show = !!u && (s.provider === 'anthropic' || u.requests > 0 || u.input_tokens > 0 || u.output_tokens > 0);
    pill.hidden = !show;
    if (!show) { if (pop && pop.anchor === pill) closePopover(); return; }
    const txt = t('usage.pill', { in: fmtTok(u.input_tokens), out: fmtTok(u.output_tokens), cache: fmtTok(u.cache_read_tokens),
      cost: fmtCost(u.cost_usd), budget: fmtBudget(u.budget_usd) });
    pill.textContent = txt;
    const lvl = usageLevel(u);
    pill.classList.toggle('warn', lvl === 'warn');
    pill.classList.toggle('err', lvl === 'err');
    const lbl = t('usage.aria', { text: txt }) + (lvl === 'err' ? ' ' + t('usage.exceeded') : lvl === 'warn' ? ' ' + t('usage.near') : '');
    pill.setAttribute('aria-label', lbl);
    pill.setAttribute('title', lbl);
  }

  function setSessionUsage(sid, usage) {
    const ss = S.sessions.find((x) => x.id === sid);
    if (!ss || !usage) return;
    ss.usage = usage;
    if (sid === S.activeId) renderUsage();
  }

  function openBudgetPopover(anchor) {
    const s = active(); if (!s || !s.usage) return;
    const sid = s.id;
    openPopover(anchor, (p) => {
      p.style.width = '300px';
      const input = el('input', { class: 'field', type: 'text', inputmode: 'decimal', autocomplete: 'off', spellcheck: 'false',
        'aria-label': t('usage.budgetLabel'), maxlength: '8' });
      input.value = (Number(s.usage.budget_usd) || 0).toFixed(2);
      const msg = el('div', { class: 'pop-msg err', role: 'alert', hidden: true });
      const save = el('button', { class: 'btn primary', type: 'button', text: t('settings.save') });
      const submit = async () => {
        const v = Number(input.value.trim().replace(',', '.'));
        if (!Number.isFinite(v) || v <= 0 || v > 100) {
          msg.textContent = window.I18N.errorText('invalid_budget');
          msg.hidden = false;
          return;
        }
        msg.hidden = true;
        save.disabled = true;
        const res = await api('set_budget', sid, v);
        save.disabled = false;
        if (res.ok) {
          setSessionUsage(sid, res.usage);
          toast('info', t('toast.budgetSaved'));
          closePopover();
        }
      };
      save.addEventListener('click', submit);
      input.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); submit(); } });
      p.append(el('div', { class: 'pop-title', text: t('usage.budgetTitle') }),
        el('div', { class: 'pop-manual' }, input, save), msg,
        el('div', { class: 'pop-msg', text: t('usage.budgetHint') }));
      input.focus(); input.select();
    }, { up: true, alignRight: true });
  }

  /* ======================= Sesiones ======================= */
  async function loadMessages(sid) {
    const res = await api('get_messages', sid);
    if (res.ok) {
      S.messages[sid] = res.messages || [];
      S.loaded.add(sid);
      if (sid === S.activeId) renderThread();
    }
  }

  function switchSession(id) {
    if (id === S.activeId) return;
    saveViewState();
    closeAllTransient();
    S.activeId = id;
    const input = $('input');
    input.value = S.drafts[id] || '';
    autosize();
    S.restoreScroll = id;
    S.search.idx = -1;
    renderAll();
    if (!S.loaded.has(id)) loadMessages(id);
    apiQuiet('get_usage', id).then((res) => { if (res.ok) setSessionUsage(id, res.usage); });
    input.focus();
  }

  function saveViewState() {
    if (!S.activeId) return;
    S.drafts[S.activeId] = $('input').value;
    S.scrolls[S.activeId] = $('scroll').scrollTop;
  }

  async function newSession() {
    const res = await api('new_session');
    if (res.ok && res.session) {
      upsertSession(res.session);
      S.messages[res.session.id] = [];
      S.loaded.add(res.session.id);
      switchSession(res.session.id);
      renderAll();
    }
  }

  async function closeSession(id) {
    const s = S.sessions.find((x) => x.id === id);
    if (!s) return;
    const ok = await confirmModal(t('confirm.closeTitle'), t('confirm.closeMsg'), t('confirm.closeOk'));
    if (!ok) return;
    const res = await api('close_session', id);
    if (!res.ok && !(res.error && res.error.code === 'unknown_session')) return;
    const idx = S.sessions.findIndex((x) => x.id === id);
    S.sessions.splice(idx, 1);
    delete S.messages[id]; delete S.drafts[id]; delete S.scrolls[id];
    S.loaded.delete(id);
    if (S.activeId === id) {
      const next = S.sessions[Math.min(idx, S.sessions.length - 1)];
      S.activeId = null;
      if (next) {
        $('input').value = S.drafts[next.id] || '';
        autosize();
        S.activeId = next.id;
        S.restoreScroll = next.id;
        if (!S.loaded.has(next.id)) loadMessages(next.id);
      }
    }
    if (!S.sessions.length) { await newSession(); return; }
    renderAll();
  }

  function cycleSession(dir) {
    if (S.sessions.length < 2) return;
    const i = S.sessions.findIndex((x) => x.id === S.activeId);
    const n = (i + dir + S.sessions.length) % S.sessions.length;
    switchSession(S.sessions[n].id);
  }

  /* ======================= Acciones ======================= */
  async function pickCv() {
    const s = active(); if (!s) return;
    const res = await api('pick_cv', s.id);
    if (!res.ok || res.cancelled) return;
    if (res.session) upsertSession(res.session);
    toast('info', t('toast.cvLoaded', { chars: res.chars != null ? res.chars : 0 }));
    if (res.warning === 'scanned_pdf') toast('warn', t('warn.scanned_pdf'));
    renderAll();
  }

  function openAdvertModal() {
    const s = active(); if (!s) return;
    const sid = s.id;
    openModal((box) => {
      const ta = el('textarea', { class: 'adv-text', 'aria-label': t('advert.title'), placeholder: t('advert.placeholder'), spellcheck: 'false' });
      const counter = el('div', { class: 'counter' });
      const save = el('button', { class: 'btn primary', type: 'button', text: t('advert.save') });
      const upd = () => {
        const n = ta.value.length;
        counter.textContent = t('advert.counter', { n: n.toLocaleString(S.lang), max: ADVERT_MAX.toLocaleString(S.lang) });
        counter.classList.toggle('over', n > ADVERT_MAX);
        save.disabled = n === 0 || n > ADVERT_MAX;
      };
      ta.addEventListener('input', upd);
      save.addEventListener('click', async () => {
        save.disabled = true;
        const res = await api('set_advert', sid, ta.value);
        if (res.ok) {
          if (res.session) upsertSession(res.session);
          toast('info', t('toast.advertSaved'));
          closeModal();
          renderAll();
        } else upd();
      });
      box.append(el('h3', { text: t('advert.title') }), ta, counter,
        el('div', { class: 'modal-actions' },
          el('button', { class: 'btn', type: 'button', text: t('common.cancel'), on: { click: closeModal } }), save));
      upd();
    });
  }

  function openPlusMenu(anchor) {
    openPopover(anchor, (p) => {
      p.setAttribute('role', 'menu');
      const item = (iconName, label, fn) => el('button', { class: 'pop-item', type: 'button', role: 'menuitem',
        on: { click: () => { closePopover(); fn(); } } }, icon(iconName), el('span', { text: label }));
      p.append(item('upload', t('menu.loadCv'), pickCv), item('doc', t('menu.pasteAdvert'), openAdvertModal));
      p.querySelector('button').focus();
    }, { up: !$('panel').classList.contains('empty') ? true : false });
  }

  /* ----- Selector de modelo ----- */
  function openModelPopover(anchor) {
    const s = active(); if (!s) return;
    let provider = s.provider || (S.providers[0] && S.providers[0].id) || 'local';
    openPopover(anchor, (p) => {
      p.style.width = '340px';
      const seg = el('div', { class: 'pop-seg', role: 'group', 'aria-label': t('model.provider') });
      const body = el('div');
      p.append(seg, body);

      const renderSeg = () => {
        seg.replaceChildren();
        S.providers.forEach((pr) => seg.appendChild(el('button', { type: 'button', text: pr.label, 'aria-pressed': String(pr.id === provider),
          on: { click: () => { provider = pr.id; renderSeg(); renderBody(); } } })));
      };

      const choose = async (model) => {
        const res = await api('set_model', s.id, provider, model);
        if (res.ok) {
          if (res.session) upsertSession(res.session);
          closePopover();
          renderAll();
        }
      };

      let reqToken = 0;
      const renderBody = async () => {
        const token = ++reqToken;
        body.replaceChildren();
        const pr = providerOf(provider);
        const list = el('div', { class: 'pop-list', role: 'listbox' });
        const manualInput = el('input', { type: 'text', 'aria-label': t('model.manual'), placeholder: t('model.manualPlaceholder'), maxlength: '200', spellcheck: 'false', autocomplete: 'off' });
        const useBtn = el('button', { class: 'btn', type: 'button', text: t('model.use') });
        const doManual = () => { const v = manualInput.value.trim(); if (v) choose(v); };
        useBtn.addEventListener('click', doManual);
        manualInput.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); doManual(); } });

        if (pr && pr.cloud && !pr.has_key) {
          body.appendChild(el('div', { class: 'pop-msg err', text: t('model.needKey', { provider: pr.label }) }));
          body.appendChild(el('button', { class: 'link-btn', type: 'button', text: t('model.setKey'),
            on: { click: () => { closePopover(); openSettings(provider); } } }));
        }
        body.append(list, el('div', { class: 'pop-title', text: t('model.manual') }), el('div', { class: 'pop-manual' }, manualInput, useBtn));
        list.appendChild(el('div', { class: 'pop-msg', text: t('model.loading') }));
        if (pop) pop.reposition();

        if (pr && pr.cloud && !pr.has_key) { list.replaceChildren(); if (pop) pop.reposition(); return; }
        const res = await apiQuiet('list_models', provider);
        if (token !== reqToken || !pop) return;
        list.replaceChildren();
        if (!res.ok) {
          list.appendChild(el('div', { class: 'pop-msg err', text: window.I18N.errorText(res.error && res.error.code) }));
        } else if (!res.models || !res.models.length) {
          list.appendChild(el('div', { class: 'pop-msg', text: t('model.empty') }));
        } else {
          res.models.forEach((m) => {
            const sel = s.provider === provider && s.model === m;
            list.appendChild(el('button', { class: 'pop-item', type: 'button', role: 'option', 'aria-selected': String(sel),
              on: { click: () => choose(m) } }, el('span', { text: m }),
              modelHint(provider, m) ? el('span', { class: 'sub' + (/opus/i.test(m) ? ' pricey' : ''), text: modelHint(provider, m) }) : null,
              sel ? el('span', { class: 'check' }, icon('check')) : null));
          });
        }
        pop.reposition();
      };
      renderSeg();
      renderBody();
    }, { up: !$('panel').classList.contains('empty') });
  }

  function modelHint(provider, m) {
    if (provider !== 'anthropic') return '';
    if (/opus/i.test(m)) return t('model.expensive');
    if (m === 'claude-sonnet-5-5') return t('model.default');
    return '';
  }

  function openSessionsPopover(anchor) {
    openPopover(anchor, (p) => {
      p.setAttribute('role', 'listbox');
      p.append(el('div', { class: 'pop-title', text: t('sessions.title') }));
      S.sessions.forEach((x) => {
        const isA = x.id === S.activeId;
        p.appendChild(el('button', { class: 'pop-item', type: 'button', role: 'option', 'aria-selected': String(isA),
          on: { click: () => { closePopover(); switchSession(x.id); } } },
          el('span', { text: sessionTitle(x) }),
          el('span', { class: 'sub', text: x.model || t('tab.noModel') })));
      });
    });
  }

  /* ======================= Ajustes ======================= */
  function openSettings(focusProvider) {
    closePopover();
    const st = $('settings');
    st.hidden = false;
    $('btnMenu').setAttribute('aria-expanded', 'true');
    buildSettings(focusProvider);
  }
  function closeSettings() {
    const st = $('settings');
    if (st.hidden) return;
    st.hidden = true;
    st.replaceChildren();
    $('btnMenu').setAttribute('aria-expanded', 'false');
  }
  async function refreshProviders() {
    const res = await apiQuiet('get_state');
    if (res.ok) { S.providers = res.providers || S.providers; S.anonModel = res.anonymisation_model || ''; }
  }

  function buildSettings(focusProvider) {
    const st = $('settings');
    if (st.hidden) return;
    st.replaceChildren();
    st.append(el('header', null,
      el('h2', { id: 'settingsTitle', text: t('settings.title') }),
      el('button', { class: 'icon-btn', type: 'button', 'aria-label': t('aria.closePanel'), title: t('aria.closePanel'), on: { click: closeSettings } }, icon('x'))));

    // Idioma
    const langSel = el('select', { class: 'field', id: 'setLang', 'aria-label': t('settings.language') },
      el('option', { value: 'es', text: 'Español' }), el('option', { value: 'en', text: 'English' }));
    langSel.value = S.lang;
    langSel.addEventListener('change', () => setLang(langSel.value));
    st.append(el('h3', { text: t('settings.language') }), langSel);

    // API keys
    st.append(el('h3', { text: t('settings.apiKeys') }));
    let focusEl = null;
    S.providers.filter((p) => p.cloud).forEach((p) => {
      const input = el('input', { class: 'field', type: 'password', autocomplete: 'new-password', spellcheck: 'false',
        'aria-label': p.label + ' API key', placeholder: t('settings.keyPlaceholder') });
      const save = el('button', { class: 'btn', type: 'button', text: t('settings.save') });
      save.addEventListener('click', async () => {
        const key = input.value;
        if (!key.trim()) return;
        save.disabled = true;
        const res = await api('set_api_key', p.id, key);
        input.value = '';
        save.disabled = false;
        if (res.ok) {
          await refreshProviders();
          toast('info', t('toast.keySaved'));
          buildSettings();
          renderComposer();
        }
      });
      input.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); save.click(); } });
      const row = el('div', { class: 'key-row' },
        el('div', { class: 'key-head' },
          el('strong', { text: p.label }),
          el('span', { class: 'key-state' + (p.has_key ? ' on' : ''), text: p.has_key ? t('settings.keyConfigured') : t('settings.keyMissing') })),
        el('div', { class: 'key-input' }, input, save,
          p.has_key ? el('button', { class: 'btn', type: 'button', text: t('settings.remove'), on: { click: async () => {
            const res = await api('set_api_key', p.id, '');
            if (res.ok) { await refreshProviders(); toast('info', t('toast.keyRemoved')); buildSettings(); renderComposer(); }
          } } }) : null));
      if (p.id === 'anthropic') row.appendChild(el('p', { class: 'hint warn-note', text: t('settings.anthropicNote') }));
      st.appendChild(row);
      if (focusProvider === p.id) focusEl = input;
    });
    st.append(el('p', { class: 'hint', text: t('settings.keyHint') }));

    // Modelo de anonimización
    const anon = el('select', { class: 'field', 'aria-label': t('settings.anonModel') });
    const addOpt = (v) => anon.appendChild(el('option', { value: v, text: v }));
    if (S.anonModel) addOpt(S.anonModel);
    anon.value = S.anonModel || '';
    const anonHint = el('p', { class: 'hint', text: t('settings.anonHint') });
    anon.addEventListener('change', async () => {
      const res = await api('set_anonymisation_model', anon.value);
      if (res.ok) S.anonModel = anon.value;
    });
    st.append(el('h3', { text: t('settings.anonModel') }), anon, anonHint);
    apiQuiet('list_models', 'local').then((res) => {
      if (st.hidden || !anon.isConnected) return;
      if (!res.ok) { anonHint.textContent = t('settings.modelsFail') + ' ' + window.I18N.errorText(res.error && res.error.code); return; }
      const models = res.models || [];
      anon.replaceChildren();
      const all = S.anonModel && !models.includes(S.anonModel) ? [S.anonModel, ...models] : models;
      all.forEach(addOpt);
      anon.value = S.anonModel || '';
    });

    // Base de conocimiento
    st.append(el('h3', { text: t('kb.title') }), el('div', { id: 'kbBox', class: 'kb-box' }));
    renderKb();
    apiQuiet('kb_status').then((res) => { if (res.ok && res.kb) setKb(res.kb); });

    // Privacidad
    st.append(el('h3', { text: t('settings.privacyTitle') }), el('div', { class: 'privacy', text: t('settings.privacyBody') }));

    (focusEl || st.querySelector('button')).focus();
  }

  /* ----- Base de conocimiento ----- */
  function setKb(k) {
    if (!k || typeof k !== 'object') return;
    S.kb = k;
    renderKb();
  }

  function kbErrorText(v) {
    if (!v) return '';
    const key = 'err.' + v;
    return window.I18N.DICT[S.lang][key] ? t(key) : String(v).slice(0, 240);
  }

  function renderKb() {
    const box = $('kbBox');
    if (!box) return;
    box.replaceChildren();
    const k = S.kb;
    if (!k) { box.appendChild(el('p', { class: 'hint', text: t('kb.loading') })); return; }
    const busy = !!k.indexing || S.kbPending;

    box.appendChild(el('div', { class: 'kb-row' }, el('span', { class: 'kb-k', text: t('kb.path') }),
      el('span', { class: 'kb-v kb-path', text: k.path || '-' })));
    box.appendChild(el('div', { class: 'kb-row' }, el('span', { class: 'kb-k', text: t('kb.contents') }),
      el('span', { class: 'kb-v', text: t('kb.counts', { docs: k.docs || 0, chunks: k.chunks || 0 }) })));
    box.appendChild(el('div', { class: 'kb-row' }, el('span', { class: 'kb-k', text: t('kb.embed') }),
      el('span', { class: 'kb-v' }, el('span', { class: 'kb-mono', text: k.embed_model || '-' }), ' ',
        el('span', { class: 'key-state' + (k.embed_available ? ' on' : ' bad'), text: k.embed_available ? t('kb.embedOk') : t('kb.embedMissing') }))));
    if (!k.embed_available) box.appendChild(el('p', { class: 'hint warn-note', text: window.I18N.errorText('embed_model_unavailable') }));
    if (k.indexing) {
      box.appendChild(el('div', { class: 'kb-indexing', role: 'status' }, el('span', { class: 'spinner', 'aria-hidden': 'true' }), el('span', { text: t('kb.indexing') })));
    }
    if (k.last_error) box.appendChild(el('p', { class: 'hint err-note', role: 'alert', text: kbErrorText(k.last_error) }));
    if (!k.indexing && !k.docs) box.appendChild(el('p', { class: 'hint', text: t('kb.empty') }));

    const act = (method, confirmFirst) => async () => {
      if (busy) return;
      if (confirmFirst && !(await confirmModal(t('kb.clearTitle'), t('kb.clearMsg'), t('kb.clearOk')))) return;
      S.kbPending = true; renderKb();
      const res = await api(method);
      S.kbPending = false;
      if (res.ok && !res.cancelled && res.kb) setKb(res.kb); else renderKb();
    };
    const btn = (label, fn, cls) => el('button', { class: 'btn' + (cls ? ' ' + cls : ''), type: 'button', text: label,
      'aria-disabled': String(busy), on: { click: fn } });
    box.appendChild(el('div', { class: 'kb-actions' },
      btn(t('kb.add'), act('kb_add_files', false)),
      btn(t('kb.reindex'), act('kb_reindex', false)),
      btn(t('kb.clear'), act('kb_clear', true), 'danger')));
    box.appendChild(el('p', { class: 'hint', text: t('kb.note') }));
  }

  function setLang(l) {
    S.lang = l === 'en' ? 'en' : 'es';
    window.I18N.setLang(S.lang);
    applyStaticI18n();
    closePopover();
    renderAll();
    buildSettings();
    updateCmdPopup();
  }

  /* ======================= Búsqueda ======================= */
  function clearMarks() {
    $('thread').querySelectorAll('mark.hit').forEach((m) => {
      const parent = m.parentNode;
      m.replaceWith(document.createTextNode(m.textContent));
      parent.normalize();
    });
  }
  function highlightIn(root, q) {
    const lower = q.toLowerCase();
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    const nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    nodes.forEach((n) => {
      const txt = n.nodeValue;
      const low = txt.toLowerCase();
      let i = low.indexOf(lower);
      if (i < 0) return;
      const frag = document.createDocumentFragment();
      let last = 0;
      while (i >= 0) {
        if (i > last) frag.append(txt.slice(last, i));
        frag.append(el('mark', { class: 'hit', text: txt.slice(i, i + q.length) }));
        last = i + q.length;
        i = low.indexOf(lower, last);
      }
      if (last < txt.length) frag.append(txt.slice(last));
      n.replaceWith(frag);
    });
  }
  function applySearch(jump) {
    clearMarks();
    const q = S.search.open ? S.search.q : '';
    const count = $('searchCount');
    if (!q) { count.textContent = ''; return; }
    $('thread').querySelectorAll('.md, .msg-user, .msg-note').forEach((r) => highlightIn(r, q));
    const hits = $('thread').querySelectorAll('mark.hit');
    if (!hits.length) { count.textContent = t('search.none'); S.search.idx = -1; return; }
    if (S.search.idx < 0 || S.search.idx >= hits.length) S.search.idx = 0;
    hits.forEach((h, i) => h.classList.toggle('current', i === S.search.idx));
    count.textContent = (S.search.idx + 1) + ' / ' + hits.length;
    if (jump) hits[S.search.idx].scrollIntoView({ block: 'center' });
  }
  function stepSearch(dir) {
    const hits = $('thread').querySelectorAll('mark.hit');
    if (!hits.length) return;
    S.search.idx = (S.search.idx + dir + hits.length) % hits.length;
    applySearch(true);
  }
  function openSearch() {
    S.search.open = true;
    $('searchBar').hidden = false;
    $('panel').classList.add('searching');
    $('searchInput').focus();
    $('searchInput').select();
  }
  function closeSearch() {
    if (!S.search.open) return;
    S.search.open = false;
    $('searchBar').hidden = true;
    $('panel').classList.remove('searching');
    applySearch(false);
    $('input').focus();
  }

  /* ======================= Composer, comandos y contexto ======================= */
  const CMD_ALIASES = {
    validar: 'validate', validate: 'validate',
    exportar: 'export', export: 'export',
    aviso: 'advert', advert: 'advert',
    cv: 'cv',
    fin: 'end', end: 'end'
  };

  function runCommand(name, arg) {
    const s = active(); if (!s) return;
    switch (name) {
      case 'validate': api('validate', s.id); break;
      case 'export': api('export', s.id, arg || 'docx'); break;
      case 'advert': openAdvertModal(); break;
      case 'cv': pickCv(); break;
      case 'end': closeSession(s.id); break;
      default: break;
    }
  }

  function slashItems() {
    const es = S.lang === 'es';
    const n = (esName, enName) => '/' + (es ? esName : enName);
    return [
      { label: n('validar', 'validate'), desc: t('cmd.validate'), run: () => runCommand('validate') },
      { label: n('exportar', 'export') + ' docx', desc: t('cmd.exportDocx'), run: () => runCommand('export', 'docx') },
      { label: n('exportar', 'export') + ' pdf', desc: t('cmd.exportPdf'), run: () => runCommand('export', 'pdf') },
      { label: n('aviso', 'advert'), desc: t('cmd.advert'), run: () => runCommand('advert') },
      { label: '/cv', desc: t('cmd.cv'), run: () => runCommand('cv') },
      { label: n('fin', 'end'), desc: t('cmd.end'), run: () => runCommand('end') }
    ];
  }
  function atItems() {
    return [
      { label: '@cv', desc: t('cmd.ctxCv') },
      { label: S.lang === 'es' ? '@aviso' : '@advert', desc: t('cmd.ctxAdvert') }
    ];
  }

  function updateCmdPopup() {
    const input = $('input');
    const pop_ = $('cmdPopup');
    const val = input.value;
    const caret = input.selectionStart == null ? val.length : input.selectionStart;
    const before = val.slice(0, caret);
    let items = [], mode = null, start = 0;
    if (/^\/[^\n]*$/.test(before) && caret === val.length) {
      mode = 'slash';
      const q = before.toLowerCase().trimStart();
      items = slashItems().filter((i) => i.label.startsWith(q));
    } else {
      const m = /(?:^|\s)@([\wáéíóúñ]*)$/i.exec(before);
      if (m) {
        mode = 'at';
        start = caret - m[1].length - 1;
        const q = ('@' + m[1]).toLowerCase();
        items = atItems().filter((i) => i.label.startsWith(q));
      }
    }
    if (!items.length) { hideCmdPopup(); return; }
    S.cmd = { items, sel: Math.min(S.cmd.sel, items.length - 1), mode, start };
    if (S.cmd.sel < 0) S.cmd.sel = 0;
    pop_.replaceChildren();
    items.forEach((it, i) => {
      pop_.appendChild(el('button', { class: 'cmd-item', type: 'button', role: 'option', 'aria-selected': String(i === S.cmd.sel), tabindex: '-1',
        on: { mousedown: (e) => { e.preventDefault(); S.cmd.sel = i; chooseCmd(); } } },
        el('span', { class: 'c-name', text: it.label }), el('span', { class: 'c-desc', text: it.desc })));
    });
    pop_.hidden = false;
  }
  function hideCmdPopup() {
    $('cmdPopup').hidden = true;
    S.cmd = { items: [], sel: 0, mode: null, start: 0 };
  }
  function cmdVisible() { return !$('cmdPopup').hidden; }

  function chooseCmd() {
    const it = S.cmd.items[S.cmd.sel];
    if (!it) return;
    const input = $('input');
    if (S.cmd.mode === 'slash') {
      input.value = '';
      hideCmdPopup();
      autosize();
      renderComposer();
      it.run();
    } else {
      const caret = input.selectionStart;
      const before = input.value.slice(0, S.cmd.start);
      const after = input.value.slice(caret);
      input.value = before + it.label + ' ' + after;
      const pos = (before + it.label + ' ').length;
      input.setSelectionRange(pos, pos);
      hideCmdPopup();
      autosize();
      renderComposer();
      input.focus();
    }
  }

  function autosize() {
    const ta = $('input');
    ta.style.height = 'auto';
    ta.style.height = Math.min(ta.scrollHeight, 220) + 'px';
  }

  async function sendCurrent() {
    const s = active(); if (!s) return;
    if (s.generating) return;
    const input = $('input');
    const text = input.value.trim();
    if (!text) return;

    const cm = /^\/([A-Za-zñÑ]+)(?:\s+(\S+))?\s*$/.exec(text);
    if (cm) {
      const name = CMD_ALIASES[cm[1].toLowerCase()];
      const arg = cm[2] ? cm[2].toLowerCase() : '';
      if (name && (name !== 'export' || !arg || arg === 'docx' || arg === 'pdf')) {
        input.value = ''; hideCmdPopup(); autosize(); renderComposer();
        runCommand(name, arg);
        return;
      }
      toast('warn', t('cmd.unknown', { cmd: '/' + cm[1] + (cm[2] ? ' ' + cm[2] : '') }));
      return;
    }
    if (text.length > MESSAGE_MAX) { toastError({ code: 'message_too_long' }); return; }

    const sid = s.id;
    $('btnSend').disabled = true;
    const res = await api('send', sid, text);
    if (res.ok) {
      if (!S.messages[sid]) S.messages[sid] = [];
      if (res.message && !S.messages[sid].some((m) => m.id === res.message.id)) S.messages[sid].push(res.message);
      S.loaded.add(sid);
      const ss = S.sessions.find((x) => x.id === sid);
      if (ss) ss.generating = true;
      if (sid === S.activeId) {
        if ($('input').value.trim() === text) { $('input').value = ''; autosize(); }
        S.pendingBottom = sid;
        hideCmdPopup();
        renderAll();
      } else S.drafts[sid] = '';
    } else renderComposer();
  }

  function stopCurrent() {
    const s = active(); if (!s) return;
    api('cancel', s.id).then((res) => {
      if (res.ok) { s.generating = false; renderAll(); }
    });
  }

  /* ======================= Eventos Python -> JS ======================= */
  function onEvent(evt) {
    if (!evt || typeof evt !== 'object') return;
    switch (evt.type) {
      case 'session':
        if (evt.session) {
          const isNew = !S.sessions.some((s) => s.id === evt.session.id);
          upsertSession(evt.session);
          if (isNew && !S.activeId) { S.activeId = evt.session.id; }
          { const ss = evt.session; if (!ss.generating && !ss.validating && !ss.exporting) delete S.anon[ss.id]; }
          renderTopbar();
          if (evt.session.id === S.activeId) { renderThread(); renderComposer(); }
        }
        break;
      case 'message': {
        const sid = evt.session_id;
        if (sid && evt.message) {
          if (S.loaded.has(sid)) {
            const list = S.messages[sid] || (S.messages[sid] = []);
            if (!list.some((m) => m.id === evt.message.id)) list.push(evt.message);
          }
          if (sid === S.activeId) { S.pendingBottom = sid; renderThread(); }
        }
        clearAnon(sid);
        break;
      }
      case 'anon_progress': {
        const sid = evt.session_id;
        const done = Number(evt.done), total = Number(evt.total);
        if (!sid || !Number.isFinite(done) || !Number.isFinite(total)) break;
        if (total > 0 && done >= total) delete S.anon[sid];
        else S.anon[sid] = { done: Math.max(0, done), total: Math.max(1, total) };
        renderAnon();
        break;
      }
      case 'error':
        clearAnon(evt.session_id);
        toastError(evt.error);
        break;
      case 'validation': {
        const s = S.sessions.find((x) => x.id === evt.session_id);
        if (s) { s.validation = evt.validation; s.validating = false; }
        if (evt.session_id === S.activeId) renderThread();
        clearAnon(evt.session_id);
        break;
      }
      case 'export':
        clearAnon(evt.session_id);
        if (evt.cancelled) break;
        if (evt.ok) toast('info', t('toast.exported', { path: evt.path || '' }));
        else toastError(evt.error);
        break;
      case 'usage':
        setSessionUsage(evt.session_id, evt.usage);
        break;
      case 'kb':
        setKb(evt.kb);
        break;
      case 'window':
        S.maximized = !!evt.maximized;
        renderTopbar();
        break;
      default: break;
    }
  }
  window.herbert = { onEvent };

  /* ======================= Cierres globales ======================= */
  function closeAllTransient() {
    closePopover();
    hideCmdPopup();
  }

  /* ======================= Wiring ======================= */
  function wire() {
    $('btnMenu').addEventListener('click', () => { if ($('settings').hidden) openSettings(); else closeSettings(); });
    $('btnSessions').addEventListener('click', (e) => openSessionsPopover(e.currentTarget));
    $('btnSearch').addEventListener('click', () => (S.search.open ? closeSearch() : openSearch()));
    $('btnNew').addEventListener('click', newSession);
    $('projectTab').addEventListener('click', (e) => openModelPopover(e.currentTarget));
    $('btnModel').addEventListener('click', (e) => openModelPopover(e.currentTarget));
    $('usagePill').addEventListener('click', (e) => openBudgetPopover(e.currentTarget));
    $('btnPlus').addEventListener('click', (e) => openPlusMenu(e.currentTarget));
    $('btnMin').addEventListener('click', () => api('window_minimize'));
    $('btnMax').addEventListener('click', () => api('window_toggle_maximize'));
    $('btnClose').addEventListener('click', () => api('window_close'));
    $('dragBg').addEventListener('dblclick', () => api('window_toggle_maximize'));
    document.querySelectorAll('.lang button').forEach((b) => b.addEventListener('click', () => setLang(b.dataset.lang)));

    $('btnSend').addEventListener('click', () => { if (active() && active().generating) stopCurrent(); else sendCurrent(); });

    const input = $('input');
    input.addEventListener('input', () => { autosize(); renderComposer(); updateCmdPopup(); if (S.activeId) S.drafts[S.activeId] = input.value; });
    input.addEventListener('click', updateCmdPopup);
    input.addEventListener('blur', () => setTimeout(hideCmdPopup, 120));
    input.addEventListener('keydown', (e) => {
      if (cmdVisible()) {
        if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
          e.preventDefault();
          const n = S.cmd.items.length;
          S.cmd.sel = (S.cmd.sel + (e.key === 'ArrowDown' ? 1 : -1) + n) % n;
          updateCmdPopup();
          return;
        }
        if (e.key === 'Enter' || e.key === 'Tab') {
          if (!e.shiftKey && !e.isComposing) { e.preventDefault(); chooseCmd(); return; }
        }
      }
      if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        sendCurrent();
      }
    });

    const si = $('searchInput');
    si.addEventListener('input', () => { S.search.q = si.value; S.search.idx = -1; applySearch(true); });
    si.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') { e.preventDefault(); stepSearch(e.shiftKey ? -1 : 1); }
    });
    $('searchPrev').addEventListener('click', () => stepSearch(-1));
    $('searchNext').addEventListener('click', () => stepSearch(1));
    $('searchClose').addEventListener('click', closeSearch);

    document.addEventListener('mousedown', (e) => {
      if (pop && !pop.el.contains(e.target) && !pop.anchor.contains(e.target)) closePopover();
    });
    window.addEventListener('resize', () => { if (pop) pop.reposition(); });

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        if (cmdVisible()) { hideCmdPopup(); return; }
        if (pop) { const a = pop.anchor; closePopover(); a.focus(); return; }
        if (!$('overlay').hidden) { closeModal(); return; }
        if (!$('settings').hidden) { closeSettings(); $('btnMenu').focus(); return; }
        if (S.search.open) { closeSearch(); return; }
        return;
      }
      if (e.ctrlKey && !e.altKey) {
        const k = e.key.toLowerCase();
        if (k === 't') { e.preventDefault(); newSession(); }
        else if (k === 'w') { e.preventDefault(); if (S.activeId) closeSession(S.activeId); }
        else if (k === 'f') { e.preventDefault(); openSearch(); }
        else if (e.key === 'Tab') { e.preventDefault(); cycleSession(e.shiftKey ? -1 : 1); }
      }
    });
  }

  /* ======================= Init ======================= */
  async function init() {
    buildLogo();
    applyIcons();
    wire();
    const res = await api('get_state');
    if (res.ok) {
      S.lang = res.lang === 'en' ? 'en' : 'es';
      window.I18N.setLang(S.lang);
      S.providers = res.providers || [];
      S.anonModel = res.anonymisation_model || '';
      (res.sessions || []).forEach(upsertSession);
      S.activeId = res.active_id && S.sessions.some((s) => s.id === res.active_id) ? res.active_id : (S.sessions[0] && S.sessions[0].id) || null;
    } else {
      window.I18N.setLang(S.lang);
    }
    applyStaticI18n();
    renderAll();
    if (!S.sessions.length) await newSession();
    else if (S.activeId) await loadMessages(S.activeId);
    renderAll();
    $('input').focus();
  }

  /* ======================= Arranque ======================= */
  function hardenNavigation() {
    ['dragenter', 'dragover', 'drop'].forEach((ev) => window.addEventListener(ev, (e) => {
      e.preventDefault();
      if (e.dataTransfer) e.dataTransfer.dropEffect = 'none';
    }, true));
    document.addEventListener('click', (e) => {
      const a = e.target && e.target.closest ? e.target.closest('a[href]') : null;
      if (a) e.preventDefault();
    }, true);
    window.open = () => null;
  }

  function showFatal() {
    const l = (navigator.language || 'es').toLowerCase().startsWith('es') ? 'es' : 'en';
    window.I18N.setLang(l);
    document.documentElement.lang = l;
    const ov = $('overlay');
    ov.replaceChildren(el('div', { class: 'modal', role: 'alertdialog', 'aria-modal': 'true' },
      el('h3', { text: 'Herbert' }),
      el('p', { text: t('fatal.connect') })));
    ov.hidden = false;
  }

  function boot() {
    hardenNavigation();
    let started = false;
    const go = () => { if (started) return; started = true; clearInterval(poll); clearTimeout(timer); init(); };
    const ready = () => window.pywebview && window.pywebview.api && typeof window.pywebview.api.get_state === 'function';
    let poll = null, timer = null;
    if (/[?&]mock=1(?:&|$)/.test(location.search)) {
      const sc = document.createElement('script');
      sc.src = 'mock.js';
      sc.onload = go;
      sc.onerror = showFatal;
      document.head.appendChild(sc);
      return;
    }
    if (ready()) { go(); return; }
    window.addEventListener('pywebviewready', go);
    poll = setInterval(() => { if (ready()) go(); }, 100);
    timer = setTimeout(() => { if (!started) { clearInterval(poll); showFatal(); } }, 10000);
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
