"""Tests for ingestion, chunking and retrieval, on a synthetic resume (no personal data)."""

from __future__ import annotations

import io

import pytest
from docx import Document

from rag.index import ResumeIndex, load_embedder, split_requirements
from rag.ingest import PROFILE_SECTION, chunk_sections, load_docx
from rag.llm import build_context


def make_resume(experience_paragraphs: int = 2) -> io.BytesIO:
    doc = Document()
    doc.add_paragraph("JANE DOE")
    doc.add_paragraph("Senior Developer | jane@example.com | Springfield")
    doc.add_paragraph("PROFESSIONAL SUMMARY")
    doc.add_paragraph("Developer with eight years of experience building CRM integrations.")
    doc.add_paragraph("CORE SKILLS")
    doc.add_paragraph("Python, Apex, Lightning Web Components, SOQL, REST APIs, Git, CI/CD")
    doc.add_paragraph("PROFESSIONAL EXPERIENCE")
    for i in range(experience_paragraphs):
        doc.add_paragraph(
            f"Project {i}: led the migration of a billing platform to the cloud, "
            "coordinating five engineers and cutting monthly costs by thirty percent. "
            "Designed event-driven integrations and mentored junior developers."
        )
    doc.add_paragraph("EDUCATION")
    doc.add_paragraph("Bachelor of Technology in Computer Science")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Year"
    table.rows[0].cells[1].text = "2015"
    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer


def test_load_docx_detects_sections_and_keeps_name_in_profile():
    sections = load_docx(make_resume())
    assert [s.title for s in sections] == [
        PROFILE_SECTION,
        "PROFESSIONAL SUMMARY",
        "CORE SKILLS",
        "PROFESSIONAL EXPERIENCE",
        "EDUCATION",
    ]
    assert sections[0].paragraphs[0] == "JANE DOE"
    assert "Year | 2015" in sections[-1].paragraphs  # table rows are kept


def test_chunks_respect_size_and_section_boundaries():
    sections = load_docx(make_resume(experience_paragraphs=12))
    chunks = chunk_sections(sections, max_words=80)
    experience = [c for c in chunks if c.section == "PROFESSIONAL EXPERIENCE"]
    assert len(experience) > 1
    assert all(c.word_count <= 80 for c in chunks)
    assert [c.id for c in chunks] == list(range(len(chunks)))
    # consecutive chunks of one section overlap by one paragraph
    assert experience[0].text.splitlines()[-1] == experience[1].text.splitlines()[0]


def test_long_paragraph_is_split():
    doc = Document()
    doc.add_paragraph("NAME")
    doc.add_paragraph("SUMMARY")
    doc.add_paragraph(" ".join(["word"] * 400))
    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    chunks = chunk_sections(load_docx(buffer), max_words=180)
    assert all(c.word_count <= 180 for c in chunks)
    assert sum(c.word_count for c in chunks if c.section == "SUMMARY") >= 400


def test_split_requirements_handles_bullets_and_prose():
    bullets = "Requirements:\n- 5+ years of Apex development\n• Experience with LWC components\n1) Strong SOQL skills"
    assert split_requirements(bullets) == [
        "5+ years of Apex development",
        "Experience with LWC components",
        "Strong SOQL skills",
    ]
    prose = "We need a Salesforce developer. You will build integrations; you know REST APIs."
    assert len(split_requirements(prose)) == 3


def test_build_context_numbers_sources():
    chunks = chunk_sections(load_docx(make_resume()))
    context = build_context([(chunks[0], 0.9), (chunks[1], 0.8)])
    assert '<source id="S1" section="PROFILE">' in context
    assert '<source id="S2"' in context


@pytest.fixture(scope="module")
def index() -> ResumeIndex:
    chunks = chunk_sections(load_docx(make_resume()))
    return ResumeIndex.build(chunks, load_embedder())


def test_skills_question_retrieves_core_skills(index):
    (top, score), *_ = index.search("What programming languages and tools does the candidate know?", k=3)
    assert top.section == "CORE SKILLS"
    assert 0 < score <= 1.0001


def test_education_question_retrieves_education(index):
    (top, _), *_ = index.search("Which degree did the candidate earn?", k=3)
    assert top.section == "EDUCATION"


def test_multi_search_deduplicates_and_limits(index):
    hits = index.multi_search(["skills", "skills", "education"], k_per_query=3, limit=4)
    ids = [chunk.id for chunk, _ in hits]
    assert len(ids) == len(set(ids)) <= 4
    assert [s for _, s in hits] == sorted((s for _, s in hits), reverse=True)
