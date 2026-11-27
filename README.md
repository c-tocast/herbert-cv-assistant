# Herbert — asistente de CV con IA / AI CV assistant

**ES** · [EN](#english)

Aplicación de escritorio para Windows que escribe, mejora y evalúa CVs, cartas de presentación y respuestas a preguntas de postulación, a partir de **tu CV** y del **texto del aviso**. Funciona como un chat: la IA puede hacer preguntas antes de redactar, cada afirmación del borrador se compara con tu CV y el documento final se exporta a DOCX o PDF.

La hice porque adaptar el CV a cada oferta toma mucho tiempo y las herramientas en línea piden subir datos personales a servidores que no controlas. Herbert no tiene cuentas ni base de datos y no guarda nada entre sesiones.

## Lo principal

- **Privacidad primero:** con un proveedor en la nube, los datos personales del CV se anonimizan **en local** (regex + modelo de Ollama) antes de salir del equipo. Si la anonimización falla, no se envía nada.
- **Sin inventos:** validación determinista + revisión con IA de cada afirmación; lo que no tenga respaldo en tu CV se marca y bloquea la exportación hasta que lo corrijas o lo aceptes.
- **Varios proveedores:** Ollama (local), Groq, Google Gemini y Anthropic Claude, con un límite de gasto por sesión.
- **Interfaz bilingüe** (español / inglés) con pestañas de sesión, comandos `/` y contexto `@`.
- **Exportación** a DOCX (python-docx) y PDF (ReportLab).
- **Seguridad de la ventana:** solo 24 funciones expuestas a JavaScript, Content-Security-Policy estricta y sin `innerHTML`.

## Cómo correrlo

Requisitos: Windows 10/11 con WebView2 (incluido en Windows 11), Python 3.12 y [Ollama](https://ollama.com) para el modo local y la anonimización.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --require-hashes --no-deps -r requirements-dev.lock
.venv\Scripts\python app_desktop.py             # abrir la app
.venv\Scripts\python -m pytest -q               # pruebas
.venv\Scripts\pyinstaller herbert.spec --noconfirm   # genera dist\Herbert.exe
```

Para ver la interfaz sin el backend: sirve la carpeta `ui/` y abre `index.html?mock=1`.

La documentación técnica completa (arquitectura, proveedores, anonimización, límites) está en [`docs/TECHNICAL.md`](docs/TECHNICAL.md).

## Pruebas y capturas

- **842 pruebas automatizadas pasan** (1 omitida), todas sin red: [`evidencia/pruebas.txt`](evidencia/pruebas.txt).
- Capturas de la interfaz en [`evidencia/capturas/`](evidencia/capturas/).

**Tecnologías:** Python 3.12, pywebview (WebView2), HTML/CSS/JavaScript, OpenAI SDK (endpoints compatibles), Anthropic SDK, Ollama, pydantic, pypdf, python-docx, ReportLab, numpy, pytest, PyInstaller.

---

## English

Windows desktop app that writes, improves and reviews CVs, cover letters and application answers from **your CV** and the **job advert text**. It works as a chat: the AI can ask questions before drafting, every claim in a draft is checked against your CV, and the final document is exported to DOCX or PDF.

I built it because tailoring a CV to every job takes a lot of time, and online tools ask you to upload personal data to servers you don't control. Herbert has no accounts and no database, and keeps nothing between sessions.

- **Privacy first:** with a cloud provider, personal data in the CV is anonymised **locally** (regex + an Ollama model) before it leaves the computer. If anonymisation fails, nothing is sent.
- **No made-up claims:** deterministic + AI validation of every claim; anything not backed by your CV is flagged and blocks export until you fix or accept it.
- **Several providers:** Ollama (local), Groq, Google Gemini and Anthropic Claude, with a per-session spending cap.
- **Bilingual interface** (Spanish / English) with session tabs, `/` commands and `@` context.
- **Export** to DOCX and PDF.

**Tests:** **842 automated tests pass** (1 skipped), all offline — [`evidencia/pruebas.txt`](evidencia/pruebas.txt). Screenshots in [`evidencia/capturas/`](evidencia/capturas/). Full technical documentation: [`docs/TECHNICAL.md`](docs/TECHNICAL.md).

---

## Licencia / License

MIT © 2026 Cristhian D. Tocoche — ver / see [`LICENSE`](LICENSE).
