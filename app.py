import re
from io import BytesIO

import streamlit as st
from docx import Document
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Resume Match Analyzer",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #f5f7fb; }
.block-container { max-width: 1180px; padding-top: 2.2rem; padding-bottom: 3rem; }
.hero { background: linear-gradient(120deg,#111827 0%,#243b63 100%); padding: 2rem 2.2rem; border-radius: 22px; color: white; margin-bottom: 1.4rem; }
.hero h1 { font-family: 'Manrope',sans-serif; font-size: clamp(2rem,4vw,2.8rem); line-height:1.1; margin:0 0 .6rem 0; }
.hero p { color:#d5deed; font-size:1.02rem; margin:0; }
.panel { background:white; border:1px solid #e7ebf2; border-radius:18px; padding:1.25rem; }
.metric { background:white; border:1px solid #e7ebf2; border-radius:18px; padding:1.1rem 1.2rem; }
.metric-label { color:#64748b; font-size:.82rem; font-weight:700; text-transform:uppercase; letter-spacing:.06em; }
.metric-value { font-family:'Manrope',sans-serif; font-size:2rem; font-weight:800; color:#172033; margin-top:.15rem; }
.small-note { color:#64748b; font-size:.86rem; }
.section-title { font-family:'Manrope',sans-serif; font-size:1.25rem; font-weight:800; color:#172033; margin:.3rem 0 .8rem; }
.pill { display:inline-block; background:#eaf2ff; color:#2457a6; padding:.32rem .65rem; border-radius:999px; margin:.2rem .25rem .2rem 0; font-size:.84rem; font-weight:600; }
.missing { background:#fff1f0; color:#b42318; }
div.stButton > button { border-radius:10px; font-weight:700; padding:.65rem 1.2rem; }
[data-testid="stFileUploader"] { background:#fafbfe; border:1px dashed #cbd5e1; border-radius:12px; padding:.5rem; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>Resume Match Analyzer</h1>
  <p>Compare a resume with a job description, uncover relevant skills, and spot gaps before applying.</p>
</div>
""", unsafe_allow_html=True)

def extract_text(uploaded_file):
    """Extract text from PDF, DOCX, or TXT uploads."""
    name = uploaded_file.name.lower()
    data = uploaded_file.getvalue()
    if name.endswith(".pdf"):
        reader = PdfReader(BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if name.endswith(".docx"):
        doc = Document(BytesIO(data))
        chunks = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                chunks.extend(cell.text for cell in row.cells)
        return "\n".join(chunks)
    if name.endswith(".txt"):
        return data.decode("utf-8", errors="ignore")
    raise ValueError("Unsupported file type. Upload a PDF, DOCX, or TXT file.")

def clean_text(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9+#.\s-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def extract_keywords(text):
    """Return useful terms while filtering common resume/job-description words."""
    stop = {
        "the","and","for","with","you","your","our","are","this","that","from","will",
        "have","has","had","was","were","who","what","when","where","how","all","any",
        "can","may","must","should","their","them","they","its","into","about","over",
        "under","across","within","using","use","used","work","working","role","job",
        "position","candidate","team","teams","ability","strong","good","excellent",
        "years","year","experience","required","preferred","responsibilities","including",
        "such","etc","more","other","also","not","than","per","based","new","one"
    }
    words = re.findall(r"[a-z][a-z0-9+#.-]{1,}", clean_text(text))
    counts = {}
    for word in words:
        if word not in stop and not word.isdigit():
            counts[word] = counts.get(word, 0) + 1
    return counts

def analyze(resume, job):
    resume_clean, job_clean = clean_text(resume), clean_text(job)
    if not resume_clean or not job_clean:
        raise ValueError("Both documents need readable text.")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=6000)
    matrix = vectorizer.fit_transform([resume_clean, job_clean])
    similarity = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0]) * 100

    resume_terms = set(extract_keywords(resume_clean))
    job_counts = extract_keywords(job_clean)
    ranked_job_terms = sorted(job_counts.items(), key=lambda item: (-item[1], item[0]))
    important_terms = [term for term, _ in ranked_job_terms[:35]]
    matched = [term for term in important_terms if term in resume_terms]
    missing = [term for term in important_terms if term not in resume_terms]
    coverage = (len(matched) / len(important_terms) * 100) if important_terms else 0
    return round(similarity), round(coverage), matched, missing

def render_pills(items, missing=False):
    if not items:
        st.caption("No terms identified.")
        return
    cls = "pill missing" if missing else "pill"
    html = "".join(f'<span class="{cls}">{term}</span>' for term in items)
    st.markdown(html, unsafe_allow_html=True)

with st.container():
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown('<div class="section-title">01 · Your resume</div>', unsafe_allow_html=True)
        resume_file = st.file_uploader("Upload resume", type=["pdf", "docx", "txt"], key="resume")
        resume_text = st.text_area("Or paste resume text", height=220, placeholder="Paste the resume content here...")
    with right:
        st.markdown('<div class="section-title">02 · Job description</div>', unsafe_allow_html=True)
        job_text = st.text_area("Paste the full job description", height=310, placeholder="Paste the job title, responsibilities, requirements, and preferred skills...")

st.markdown("")
run = st.button("Analyze match", type="primary", use_container_width=True)

if run:
    try:
        if resume_file is not None:
            extracted = extract_text(resume_file)
            resume_source = extracted if extracted.strip() else resume_text
        else:
            resume_source = resume_text

        if not resume_source.strip():
            st.error("Upload a resume or paste its text to continue.")
        elif not job_text.strip():
            st.error("Paste a job description to continue.")
        else:
            score, coverage, matched, missing = analyze(resume_source, job_text)
            st.markdown("---")
            st.markdown('<div class="section-title">Your match report</div>', unsafe_allow_html=True)
            a, b, c = st.columns(3, gap="medium")
            with a:
                st.markdown(f'<div class="metric"><div class="metric-label">Text similarity</div><div class="metric-value">{score}%</div><div class="small-note">TF-IDF cosine similarity</div></div>', unsafe_allow_html=True)
            with b:
                st.markdown(f'<div class="metric"><div class="metric-label">Keyword coverage</div><div class="metric-value">{coverage}%</div><div class="small-note">Of the key terms identified</div></div>', unsafe_allow_html=True)
            with c:
                st.markdown(f'<div class="metric"><div class="metric-label">Matched terms</div><div class="metric-value">{len(matched)}</div><div class="small-note">Terms found in both texts</div></div>', unsafe_allow_html=True)

            st.progress(min(score / 100, 1.0), text=f"Overall text similarity: {score}%")
            x, y = st.columns(2, gap="large")
            with x:
                st.markdown('<div class="section-title">Relevant terms found</div>', unsafe_allow_html=True)
                render_pills(matched)
            with y:
                st.markdown('<div class="section-title">Potential gaps to review</div>', unsafe_allow_html=True)
                render_pills(missing[:20], missing=True)

            st.info("How to read this: the percentage is a statistical text-similarity score, not a probability of getting hired or an ATS score. Keyword matching is a simple term-based check. Review context, seniority, achievements, and required qualifications manually.")
            report = (
                f"RESUME MATCH ANALYZER REPORT\n"
                f"Text similarity: {score}%\nKeyword coverage: {coverage}%\n"
                f"Matched terms: {', '.join(matched)}\n"
                f"Potential gaps: {', '.join(missing)}\n"
                "\nNote: This is a text-based estimate, not a hiring probability or ATS score.\n"
            )
            st.download_button("Download report (.txt)", report, file_name="resume-match-report.txt", mime="text/plain")
    except Exception as exc:
        st.error(f"Could not analyze the documents: {exc}")

st.markdown("---")
st.caption("Privacy: analysis runs locally in this Streamlit app session. Uploaded content is not intentionally saved by this project. Avoid uploading sensitive personal data to any service you do not trust.")
