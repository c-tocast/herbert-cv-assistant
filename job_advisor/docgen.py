"""Intermediate JSON format and document generation (DOCX via python-docx,
PDF via ReportLab platypus so long lines wrap)."""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal, Union
from xml.sax.saxutils import escape

from docx import Document
from pydantic import BaseModel, Field, TypeAdapter
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from .anonymisation import restore


class ExperienceItem(BaseModel):
    role: str = ""
    company: str = ""
    period: str = ""
    achievements: list[str] = Field(default_factory=list)


class Section(BaseModel):
    title: str = ""
    items: list[ExperienceItem] = Field(default_factory=list)
    paragraphs: list[str] = Field(default_factory=list)


class CvDocument(BaseModel):
    kind: Literal["cv"]
    name: str = ""
    contact: str = ""
    sections: list[Section] = Field(default_factory=list)


class CoverLetterDocument(BaseModel):
    kind: Literal["cover_letter"]
    paragraphs: list[str] = Field(default_factory=list)


Document_ = Annotated[Union[CvDocument, CoverLetterDocument], Field(discriminator="kind")]
_ADAPTER: TypeAdapter = TypeAdapter(Document_)
HerbertDocument = Union[CvDocument, CoverLetterDocument]


def parse_document(json_text: str) -> HerbertDocument:
    """Validate LLM JSON with pydantic (discriminated by "kind"). Raises
    pydantic.ValidationError on invalid input."""
    return _ADAPTER.validate_json(json_text)


_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def iter_strings(document: HerbertDocument) -> list[str]:
    """Every text field of the document (used for the fidelity check)."""
    out: list[str] = []

    def walk(v):
        if isinstance(v, str):
            out.append(v)
        elif isinstance(v, list):
            for x in v:
                walk(x)
        elif isinstance(v, dict):
            for k, x in v.items():
                if k != "kind":
                    walk(x)

    walk(document.model_dump())
    return out


def _map_strings(value: Any, fn) -> Any:
    if isinstance(value, str):
        return fn(value)
    if isinstance(value, list):
        return [_map_strings(v, fn) for v in value]
    if isinstance(value, dict):
        return {k: (v if k == "kind" else _map_strings(v, fn)) for k, v in value.items()}
    return value


def restore_document(
    document: HerbertDocument, key: dict[str, str]
) -> tuple[HerbertDocument, list[str]]:
    """Restore placeholders field by field (never on the raw JSON text, so real
    values with quotes cannot break the structure). Returns (document, unmatched)."""
    unmatched: list[str] = []

    def _fn(text: str) -> str:
        out, um = restore(text, key)
        out = _CONTROL_RE.sub("", out)
        for u in um:
            if u not in unmatched:
                unmatched.append(u)
        return out

    data = _map_strings(document.model_dump(), _fn)
    return _ADAPTER.validate_python(data), unmatched


# ----------------------------------------------------------------------- DOCX

def write_docx(document: HerbertDocument, path: str) -> None:
    doc = Document()
    if isinstance(document, CoverLetterDocument):
        for p in document.paragraphs:
            doc.add_paragraph(p)
        doc.save(path)
        return
    if document.name:
        doc.add_heading(document.name, level=0)
    if document.contact:
        doc.add_paragraph(document.contact)
    for section in document.sections:
        if section.title:
            doc.add_heading(section.title, level=2)
        for p in section.paragraphs:
            doc.add_paragraph(p)
        for item in section.items:
            head = " - ".join(x for x in (item.role, item.company) if x)
            if item.period:
                head = f"{head} ({item.period})" if head else item.period
            if head:
                para = doc.add_paragraph()
                para.add_run(head).bold = True
            for achievement in item.achievements:
                doc.add_paragraph(achievement, style="List Bullet")
    doc.save(path)


# ------------------------------------------------------------------------ PDF

def write_pdf(document: HerbertDocument, path: str) -> None:
    styles = getSampleStyleSheet()
    body = ParagraphStyle("HBody", parent=styles["BodyText"], fontSize=10, leading=14)
    h1 = ParagraphStyle("HH1", parent=styles["Title"], fontSize=18, spaceAfter=6)
    h2 = ParagraphStyle("HH2", parent=styles["Heading2"], fontSize=12, spaceBefore=10)
    bold = ParagraphStyle("HBold", parent=body, fontName="Helvetica-Bold")
    bullet = ParagraphStyle("HBullet", parent=body, leftIndent=14, bulletIndent=4)

    def P(text: str, style: ParagraphStyle, **kw) -> Paragraph:
        return Paragraph(escape(text).replace("\n", "<br/>"), style, **kw)

    flow: list = []
    if isinstance(document, CoverLetterDocument):
        for p in document.paragraphs:
            flow.append(P(p, body))
            flow.append(Spacer(1, 8))
    else:
        if document.name:
            flow.append(P(document.name, h1))
        if document.contact:
            flow.append(P(document.contact, body))
        for section in document.sections:
            if section.title:
                flow.append(P(section.title, h2))
            for p in section.paragraphs:
                flow.append(P(p, body))
            for item in section.items:
                head = " - ".join(x for x in (item.role, item.company) if x)
                if item.period:
                    head = f"{head} ({item.period})" if head else item.period
                if head:
                    flow.append(P(head, bold))
                for a in item.achievements:
                    flow.append(P(a, bullet, bulletText="•"))
                flow.append(Spacer(1, 4))
    if not flow:
        flow.append(Spacer(1, 1))
    SimpleDocTemplate(
        path, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
        topMargin=2 * cm, bottomMargin=2 * cm,
    ).build(flow)
