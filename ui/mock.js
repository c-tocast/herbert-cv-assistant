/* Herbert mock backend: SOLO desarrollo. Se carga dinámicamente con ?mock=1; no se incluye en el ejecutable. */
(function () {
  'use strict';
  function installMock() {
    console.info('[Herbert] backend no detectado: usando mock');
    document.title = 'Herbert (mock)';
    let n = 0;
    let maxed = false;
    const ADVERT_MAX = 50000;
    const sessions = {};
    const msgs = {};
    const keys = { groq: false, google: false, anthropic: false };
    const providers = () => [
      { id: 'local', label: 'Local (Ollama)', cloud: false, has_key: true },
      { id: 'groq', label: 'Groq', cloud: true, has_key: keys.groq },
      { id: 'google', label: 'Google Gemini', cloud: true, has_key: keys.google },
      { id: 'anthropic', label: 'Anthropic (Claude)', cloud: true, has_key: keys.anthropic }
    ];
    let anon = 'llama3.2:3b';
    const wait = (ms) => new Promise((r) => setTimeout(r, ms));
    const emit = (e) => window.herbert.onEvent(JSON.parse(JSON.stringify(e)));
    const lastA = (sid) => [...msgs[sid]].reverse().find((m) => m.role === 'assistant');
    const canExp = (s) => { const a = lastA(s.id); const v = s.validation; return !!(a && v && v.draft_id === a.id && v.status !== 'failed' && v.items.every((i) => i.acknowledged)); };
    const push = (sid) => { const s = sessions[sid]; s.can_export = canExp(s); emit({ type: 'session', session: s }); };
    const mk = () => { const id = 's' + (++n); sessions[id] = { id, title: '', provider: 'local', model: '', cv_name: null, has_advert: false, generating: false, validating: false, exporting: false, can_export: false, validation: null, usage: newUsage() }; msgs[id] = []; return sessions[id]; };
    const ok = (o) => Object.assign({ ok: true }, JSON.parse(JSON.stringify(o || {})));
    const err = (code) => ({ ok: false, error: { code, detail: 'mock' } });
    const gone = (sid) => !sessions[sid];
    let cancelled = {};
    const newUsage = () => ({ input_tokens: 0, output_tokens: 0, cache_read_tokens: 0, cache_write_tokens: 0, cost_usd: 0, budget_usd: 0.5, requests: 0, provider: null });
    // Coste simulado por llamada de chat (USD): alto a propósito para ver los estados 80% / 100%.
    const STEP = { in: 1200, out: 340, cache: 3100, cost: 0.12 };
    const addUsage = (s) => {
      const u = s.usage;
      u.input_tokens += STEP.in; u.output_tokens += STEP.out; u.cache_read_tokens += STEP.cache;
      u.cost_usd = Math.round((u.cost_usd + STEP.cost) * 10000) / 10000; u.requests += 1; u.provider = s.provider;
      emit({ type: 'usage', session_id: s.id, usage: u });
    };
    const kb = { path: 'C:\\Users\\demo\\AppData\\Roaming\\Herbert\\kb', docs: 2, chunks: 37, indexing: false, embed_model: 'bge-m3', embed_available: true, last_error: null };
    const kbIndex = (docs, chunks, err) => {
      kb.indexing = true; kb.last_error = null; emit({ type: 'kb', kb });
      setTimeout(() => { kb.indexing = false; kb.docs = docs; kb.chunks = chunks; kb.last_error = err || null; emit({ type: 'kb', kb }); }, 2000);
    };
    const apiMock = {
      async get_state() {
        if (!Object.keys(sessions).length) mk();
        const first = Object.keys(sessions)[0];
        return ok({ sessions: Object.values(sessions), active_id: first, providers: providers(), anonymisation_model: anon, default_provider: 'local', lang: (navigator.language || 'es').startsWith('es') ? 'es' : 'en' });
      },
      async new_session() { return ok({ session: mk() }); },
      async close_session(sid) { delete sessions[sid]; delete msgs[sid]; return ok(); },
      async get_messages(sid) { return gone(sid) ? err('unknown_session') : ok({ messages: msgs[sid] }); },
      async list_models(p) {
        await wait(300);
        if (p === 'anthropic') return keys.anthropic ? ok({ models: ['claude-sonnet-5-5', 'claude-haiku-5-5', 'claude-opus-5-5'] }) : err('no_api_key');
        if (p === 'local') return ok({ models: ['llama3.2:3b', 'qwen2.5:7b', 'mistral:7b'] });
        if (!keys[p]) return err('no_api_key');
        return ok({ models: p === 'groq' ? ['llama-3.3-70b-versatile', 'mixtral-8x7b'] : ['gemini-2.0-flash', 'gemini-1.5-pro'] });
      },
      async set_model(sid, p, m) { const s = sessions[sid]; if (!s) return err('unknown_session'); s.provider = p; s.model = m; return ok({ session: s }); },
      async set_api_key(p, k) { keys[p] = k !== ''; return ok(); },
      async set_anonymisation_model(m) { anon = m; return ok(); },
      async pick_cv(sid) { const s = sessions[sid]; if (!s) return err('unknown_session'); await wait(400); s.cv_name = 'Maria_Garcia_CV'; s.title = 'Maria_Garcia_CV'; return ok({ session: s, chars: 4210, warning: null }); },
      async set_advert(sid, text) { const s = sessions[sid]; if (!s) return err('unknown_session'); if (text.length > ADVERT_MAX) return err('advert_too_long'); s.has_advert = true; return ok({ session: s }); },
      async send(sid, text) {
        const s = sessions[sid]; if (!s) return err('unknown_session');
        if (s.generating) return err('busy');
        if (!s.cv_name) return err('no_cv');
        if (!s.model) return err('no_model');
        if (s.provider === 'anthropic' && s.usage.cost_usd >= s.usage.budget_usd) return err('budget_exceeded');
        if (/DNI|\b\d{8}[A-Z]\b/.test(text)) return err('pii_leak_blocked');
        if (/rechaza|refuse/i.test(text)) { setTimeout(() => emit({ type: 'error', session_id: sid, error: { code: 'refusal', detail: 'mock' } }), 300); }
        const um = { id: 'm' + Date.now(), role: 'user', content: text, unmatched: [], created: Date.now() / 1000 };
        msgs[sid].push(um); s.generating = true; cancelled[sid] = false;
        setTimeout(async () => {
          if (s.provider !== 'local') {
            for (let i = 0; i <= 3; i++) {
              emit({ type: 'anon_progress', session_id: sid, done: i, total: 3 });
              await wait(900);
              if (cancelled[sid] || gone(sid)) return;
            }
            if (/timeout/i.test(text)) {
              s.generating = false; push(sid);
              emit({ type: 'error', session_id: sid, error: { code: 'local_model_timeout', detail: 'mock' } });
              return;
            }
          }
          await wait(1800);
          if (cancelled[sid] || gone(sid)) return;
          const am = { id: 'm' + Date.now(), role: 'assistant', created: Date.now() / 1000, unmatched: ['[[PII:EMAIL:0001]]'],
            content: '## Carta de presentación\n\nEstimado equipo de **Acme**,\n\nMe dirijo a ustedes con *gran interés* en la vacante. Tengo **5 años** de experiencia con `Python` y:\n\n- Liderazgo de equipos de 8 personas\n- Reducción de costes del 30%\n- Certificación AWS\n\n1. Primer paso\n2. Segundo paso\n\nContacto: [[PII:EMAIL:0001]] · [portfolio](https://example.com)\n\n```\nprint("hola")\n```\n\nAtentamente,\nMaría' };
          msgs[sid].push(am); s.generating = false; s.validation = null;
          if (s.provider === 'anthropic') addUsage(s);
          emit({ type: 'message', session_id: sid, message: am }); push(sid);
        }, 0);
        return ok({ message: um });
      },
      async cancel(sid) { cancelled[sid] = true; sessions[sid].generating = false; return ok(); },
      async validate(sid) {
        const s = sessions[sid]; if (!s) return err('unknown_session');
        s.validating = true; push(sid);
        setTimeout(async () => {
          await wait(1200);
          const a = lastA(sid); s.validating = false;
          s.validation = { draft_id: a.id, status: 'unbacked', detail: null, items: [
            { id: 'i1', kind: 'claim', text: 'Reducción de costes del 30%', source: 'llm', acknowledged: false },
            { id: 'i2', kind: 'placeholder', text: '[[PII:EMAIL:0001]]', source: 'restore', acknowledged: false }] };
          push(sid); emit({ type: 'validation', session_id: sid, validation: s.validation });
        }, 0);
        return ok();
      },
      async acknowledge(sid, ids) {
        const s = sessions[sid]; s.validation.items.forEach((i) => { if (ids.includes(i.id)) i.acknowledged = true; }); push(sid);
        return ok({ validation: s.validation });
      },
      async export(sid, fmt) {
        const s = sessions[sid]; if (!canExp(s)) return err('export_blocked');
        s.exporting = true; push(sid);
        setTimeout(async () => { await wait(1000); s.exporting = false; push(sid); emit({ type: 'export', session_id: sid, ok: true, path: 'C:\\Users\\demo\\Documents\\carta.' + fmt, error: null, cancelled: false }); }, 0);
        return ok();
      },
      async get_usage(sid) { const s = sessions[sid]; return s ? ok({ usage: s.usage }) : err('unknown_session'); },
      async set_budget(sid, usd) {
        const s = sessions[sid]; if (!s) return err('unknown_session');
        if (typeof usd !== 'number' || !(usd > 0 && usd <= 100)) return err('invalid_budget');
        s.usage.budget_usd = usd; emit({ type: 'usage', session_id: sid, usage: s.usage }); return ok({ usage: s.usage });
      },
      async kb_status() { return ok({ kb }); },
      async kb_add_files() { await wait(300); kbIndex(kb.docs + 1, kb.chunks + 12); return ok({ kb }); },
      async kb_reindex() { kbIndex(kb.docs, kb.chunks); return ok({ kb }); },
      async kb_clear() { kb.docs = 0; kb.chunks = 0; kb.last_error = null; return ok({ kb }); },
      async window_minimize() { return ok(); },
      async window_toggle_maximize() { maxed = !maxed; emit({ type: 'window', maximized: maxed }); return ok(); },
      async window_close() { return ok(); }
    };
    window.pywebview = { api: apiMock };
  }

  installMock();
})();
