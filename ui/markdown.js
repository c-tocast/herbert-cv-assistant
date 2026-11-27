/* Herbert Markdown: renderer seguro. Construye nodos DOM con textContent (nunca innerHTML).
   Subconjunto: párrafos, **negrita**, *cursiva*, `código`, bloques ```, listas, encabezados #..###,
   enlaces [t](https://...) como texto + url (sin navegación). Sin <img>, sin atributos on*. */
(function () {
  'use strict';

  const INLINE_SRC = /(`[^`\n]+`)|(\*\*[^*\n]+?\*\*)|(\*[^*\s][^*\n]*?\*)|(\[[^\]\n]+\]\([^)\s]+\))|(\[\[PII:[A-Za-z_]+:\d+\]\])/g;

  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }

  function inline(text, parent) {
    let last = 0;
    let m;
    const re = new RegExp(INLINE_SRC.source, "g");
    while ((m = re.exec(text)) !== null) {
      if (m.index > last) parent.appendChild(document.createTextNode(text.slice(last, m.index)));
      const tok = m[0];
      if (m[1]) {
        parent.appendChild(el('code', 'md-code', tok.slice(1, -1)));
      } else if (m[2]) {
        const b = el('strong');
        inline(tok.slice(2, -2), b);
        parent.appendChild(b);
      } else if (m[3]) {
        const i = el('em');
        inline(tok.slice(1, -1), i);
        parent.appendChild(i);
      } else if (m[4]) {
        const lm = /^\[([^\]]+)\]\(([^)\s]+)\)$/.exec(tok);
        if (lm && /^https:\/\//i.test(lm[2])) {
          const s = el('span', 'md-link');
          s.appendChild(document.createTextNode(lm[1]));
          s.appendChild(el('span', 'md-url', ' (' + lm[2] + ')'));
          parent.appendChild(s);
        } else {
          parent.appendChild(document.createTextNode(tok));
        }
      } else if (m[5]) {
        parent.appendChild(el('span', 'pii-unmatched', tok));
      }
      last = m.index + tok.length;
    }
    if (last < text.length) parent.appendChild(document.createTextNode(text.slice(last)));
  }

  function render(src, container) {
    const lines = String(src == null ? '' : src).replace(/\r\n?/g, '\n').split('\n');
    let i = 0;
    let para = [];

    function flushPara() {
      if (!para.length) return;
      const p = el('p');
      para.forEach((ln, idx) => {
        if (idx) p.appendChild(document.createElement('br'));
        inline(ln, p);
      });
      container.appendChild(p);
      para = [];
    }

    while (i < lines.length) {
      const line = lines[i];

      // Bloque de código
      if (/^\s*```/.test(line)) {
        flushPara();
        const buf = [];
        i++;
        while (i < lines.length && !/^\s*```/.test(lines[i])) { buf.push(lines[i]); i++; }
        i++; // cierra
        const pre = el('pre', 'md-pre');
        pre.appendChild(el('code', null, buf.join('\n')));
        container.appendChild(pre);
        continue;
      }

      // Encabezado
      const hm = /^(#{1,3})\s+(.*)$/.exec(line);
      if (hm) {
        flushPara();
        const h = el('h' + (hm[1].length + 2), 'md-h');
        inline(hm[2], h);
        container.appendChild(h);
        i++;
        continue;
      }

      // Lista
      const lm = /^\s*([-*]|\d+\.)\s+(.*)$/.exec(line);
      if (lm) {
        flushPara();
        const ordered = /\d/.test(lm[1]);
        const list = el(ordered ? 'ol' : 'ul', 'md-list');
        while (i < lines.length) {
          const mm = /^\s*([-*]|\d+\.)\s+(.*)$/.exec(lines[i]);
          if (!mm || /\d/.test(mm[1]) !== ordered) break;
          const li = el('li');
          inline(mm[2], li);
          list.appendChild(li);
          i++;
        }
        container.appendChild(list);
        continue;
      }

      if (/^\s*$/.test(line)) { flushPara(); i++; continue; }

      para.push(line);
      i++;
    }
    flushPara();
    return container;
  }

  window.HerbertMD = { render };
})();
