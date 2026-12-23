"""Run with streamlit run app/streamlit_app.py. Standalone unless USE_API=true."""

import os
import sys
from html import escape
from pathlib import Path
from time import monotonic

import pandas as pd
import streamlit as st

# Resolve the app package ahead of the adjacent Flask entry point, app.py.
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if sys.path[0] != PROJECT_ROOT:
    sys.path.insert(0, PROJECT_ROOT)

USE_API = os.getenv("USE_API", "false").lower() == "true"

st.set_page_config(
    page_title="AI Resume Screener",
    page_icon="🎯",
    layout="centered",
    initial_sidebar_state="auto",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    [data-testid="stText"], [data-testid="stText"] pre {
        white-space: pre-wrap;
        overflow-wrap: anywhere;
    }
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background-color: #f8f7f4;
    }

    .main-header {
        text-align: center;
        padding: 2.5rem 0 1.5rem 0;
    }
    .main-header h1 {
        color: #1a1a2e;
        font-weight: 700;
        font-size: 2.4rem;
        letter-spacing: -0.5px;
        margin-bottom: 0.4rem;
    }
    .main-header p {
        color: #6b7280;
        font-size: 1.05rem;
    }

    .stButton>button {
        background-color: #1a1a2e !important;
        color: #f8f7f4 !important;
        border-radius: 10px !important;
        border: none !important;
        padding: 0.65rem 1.5rem !important;
        font-weight: 600 !important;
        font-family: 'DM Sans', sans-serif !important;
        letter-spacing: 0.2px !important;
        transition: all 0.2s ease !important;
    }
    .stButton>button:hover {
        background-color: #16213e !important;
        box-shadow: 0 4px 16px rgba(26, 26, 46, 0.25) !important;
        transform: translateY(-1px) !important;
    }

    .badge-green {
        display: inline-block;
        background-color: #dcfce7;
        color: #166534;
        border-radius: 20px;
        padding: 4px 14px;
        margin: 3px 3px;
        font-size: 0.82rem;
        font-weight: 600;
        border: 1px solid #bbf7d0;
        font-family: 'DM Mono', monospace;
    }
    .badge-red {
        display: inline-block;
        background-color: #fee2e2;
        color: #991b1b;
        border-radius: 20px;
        padding: 4px 14px;
        margin: 3px 3px;
        font-size: 0.82rem;
        font-weight: 600;
        border: 1px solid #fecaca;
        font-family: 'DM Mono', monospace;
    }
    .badge-neutral {
        display: inline-block;
        background-color: #f3f4f6;
        color: #4b5563;
        border-radius: 20px;
        padding: 4px 14px;
        margin: 3px 3px;
        font-size: 0.82rem;
        font-weight: 500;
    }

    .score-box {
        background: #ffffff;
        border-radius: 20px;
        padding: 28px 24px;
        box-shadow: 0 2px 24px rgba(0,0,0,0.07);
        text-align: center;
        margin-bottom: 1.5rem;
        border: 1px solid #e5e7eb;
    }
    .score-label {
        color: #6b7280;
        font-size: 0.9rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 6px;
    }
    .score-value {
        font-size: 3.2rem;
        font-weight: 700;
        color: #1a1a2e;
        letter-spacing: -1px;
        line-height: 1.1;
    }

    .role-box {
        background: #1a1a2e;
        color: #f8f7f4;
        border-radius: 16px;
        padding: 20px 24px;
        text-align: center;
        margin: 1rem 0;
    }
    .role-label {
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        color: #a5b4fc;
        margin-bottom: 6px;
    }
    .role-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #ffffff;
    }

    .stTabs [data-baseweb="tab-list"] { gap: 6px; }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px 10px 0 0;
        padding: 10px 22px;
        font-weight: 600;
    }

    .mode-badge {
        display: inline-block;
        background: #e0e7ff;
        color: #3730a3;
        border-radius: 8px;
        padding: 2px 10px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎯 AI Resume Screener")
    st.markdown(
        "Compare resume wording with a job description and review possible roles. "
        "Use the results as a starting point for human review."
    )
    st.divider()
    mode_label = "API Mode" if USE_API else "Standalone"
    st.markdown(
        f"**Mode:** <span class='mode-badge'>{mode_label}</span>",
        unsafe_allow_html=True,
    )
    st.divider()
    st.markdown(
        """
        **Built with:**
        - 🧠 scikit-learn + RBF SVC
        - 🤗 sentence-transformers
        - 🌐 Flask (optional)
        - 🎈 Streamlit
        """
    )

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="main-header">
        <h1>🎯 AI Resume Screener</h1>
        <p>Upload a <strong>PDF resume</strong> or paste text to classify your job domain
        or match against a job description</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.divider()


st.caption(
    "Use synthetic examples. Submissions go to the configured Flask API."
    if USE_API
    else "Use synthetic examples. Submissions are processed on this Streamlit server."
)


def standalone(
    route: str,
    upload: tuple[str, bytes] | None,
    text: str,
    job: str,
    include_evidence: bool = False,
) -> dict:
    from utils import evidence, inference, screener, validation

    def reviewed_match(resume, description):
        result = screener.match_score(resume, description)
        return {**result, "requirements": evidence.analyze(resume, description)}

    match = reviewed_match if include_evidence else screener.match_score

    if route != "predict":
        job = validation.validate_job(job)
    if upload is not None:
        name, data = upload
        timeout = 120 if route == "batch" else 30
        deadline = monotonic() + timeout

        def process_upload():
            if route == "batch":
                from utils.batch import screen_batch

                files = validation.zip_pdfs(data, name)
                return screen_batch(files, job, deadline=deadline)
            resume = validation.pdf_text(data, name)
            if monotonic() >= deadline:
                raise TimeoutError
            if route == "predict":
                return screener.predict_role(resume)
            return match(resume, job)

        return inference.run(process_upload, timeout=timeout)

    text = validation.validate_resume(text)
    if route == "predict":
        return inference.run(screener.predict_role, text, timeout=30)
    return inference.run(match, text, job, timeout=30)


def submit(
    route: str, file, text: str = "", job: str = "", include_evidence: bool = False
) -> dict | None:
    if route == "batch" and file is None:
        st.error("Please upload a ZIP file of resumes first.")
        return None
    if file is None and not text.strip():
        st.error("Please upload a PDF or paste your resume text.")
        return None
    if route != "predict" and not job.strip():
        st.error("Please paste a job description.")
        return None

    upload = (file.name, file.getvalue()) if file is not None else None
    with st.spinner("Processing submission..."):
        if USE_API:
            from app import api_client

            try:
                return api_client.submit(
                    route,
                    text=text,
                    job=job,
                    upload=upload,
                    include_evidence=include_evidence,
                )
            except api_client.APIError as exc:
                st.error(str(exc))
                return None
        try:
            return standalone(route, upload, text, job, include_evidence)
        except ValueError:
            st.error("Invalid input. Check text length, file size and file contents.")
        except TimeoutError:
            st.error("Screening timed out. Try again later.")
        except (RuntimeError, OSError):
            st.error(
                "Screening unavailable. Retry later or check the configured runtime."
            )
    return None


def show_prediction(result: dict) -> None:
    role = result["predicted_role"]
    confidence = result["confidence"]
    st.markdown(
        f"""
        <div class="role-box">
            <div class="role-label">Predicted Job Role</div>
            <div class="role-value">{escape(role)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.metric("Probability of predicted role", confidence)
    st.progress(float(confidence[:-1]) / 100)
    if result.get("warning"):
        st.warning(result["warning"])
    ranking = result["top_3"]
    if ranking:
        st.markdown("#### 📊 Top 3 roles by estimated probability")
        if ranking[0]["role"] != role:
            st.info(
                "The SVC chooses a role by pairwise votes. The vote winner can "
                "differ from the role with the highest estimated probability."
            )
        for prediction in ranking:
            bar, label = st.columns([3, 1])
            bar.progress(
                float(prediction["confidence"][:-1]) / 100, text=prediction["role"]
            )
            label.markdown(f"**{prediction['confidence']}**")


def render_keyword_badges(keywords: list[str], style: str) -> None:
    if not keywords:
        st.markdown(
            '<span class="badge-neutral">None found</span>', unsafe_allow_html=True
        )
        return
    badge_html = "".join(
        f'<span class="badge-{style}">{escape(kw)}</span>' for kw in keywords
    )
    st.markdown(badge_html, unsafe_allow_html=True)


def show_requirements(rows: list[dict]) -> None:
    st.subheader("Requirement review")
    if not rows:
        st.info("No requirement lines found. Try one English requirement per line.")
        return
    st.caption(
        "Review up to 12 requirements. These excerpts show what the résumé says. "
        "They do not verify experience or affect the match score."
    )
    explanations = {
        "evidenced": "Matching wording found. Check who performed the work and in what context.",
        "partially evidenced": "Check the duration. The stated years fall short or are missing.",
        "insufficient evidence": "No clear excerpt found. Check other wording and PDF line breaks.",
    }
    for index, row in enumerate(rows, 1):
        with st.container(border=True):
            st.markdown(f"**Requirement {index} of {len(rows)}**")
            st.text(row["requirement"])
            st.markdown("**Evidence status**")
            st.text(row["status"])
            st.caption(explanations[row["status"]])
            if row["evidence"] is not None:
                st.markdown("**Résumé excerpt**")
                st.text(row["evidence"])


def show_match(result: dict, include_evidence: bool = False) -> None:
    score = float(result["score"][:-1])
    color = "#16a34a" if score >= 80 else "#d97706" if score >= 60 else "#dc2626"
    st.markdown(
        f"""
        <div class="score-box">
            <div class="score-label">Match Score</div>
            <div class="score-value" style="color:{color};">{escape(result["score"])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(score / 100)
    if score >= 80:
        st.success(result["recommendation"])
    else:
        st.warning(result["recommendation"])
    matching, missing = st.columns(2)
    with matching:
        st.markdown(f"#### ✅ Matching Keywords ({len(result['matching_keywords'])})")
        render_keyword_badges(result["matching_keywords"], "green")
    with missing:
        st.markdown(f"#### ❌ Missing Keywords ({len(result['missing_keywords'])})")
        render_keyword_badges(result["missing_keywords"], "red")
    if include_evidence:
        show_requirements(result["requirements"])


def show_batch(result: dict) -> None:
    from utils.batch import ranked_csv

    rows = result["sorted_by_score"]
    summary = f"{result['successful']} successful, {result['failed']} failed"
    if result["successful"]:
        st.success(summary)
    else:
        st.warning(summary)
    if not rows:
        return
    display_data = [
        {
            "Rank": i,
            "Filename": row["filename"],
            "Predicted Role": row["predicted_role"] or "N/A",
            "Match Score": (
                f"{row['match_score']:.1f}%"
                if row["match_score"] is not None
                else "N/A"
            ),
            "Status": row["status"],
        }
        for i, row in enumerate(rows, 1)
    ]
    st.markdown("### 📊 Ranked Results")
    st.dataframe(pd.DataFrame(display_data), use_container_width=True, hide_index=True)
    st.download_button(
        label="📥 Download CSV",
        data=ranked_csv(rows),
        file_name="batch_screening_results.csv",
        mime="text/csv",
        key="download_csv",
    )
    top = rows[0]
    if top["match_score"] is not None:
        st.info(
            f"🏆 **Top Match:** {top['filename']} with {top['match_score']:.1f}% match"
        )


def resume_input(route: str):
    st.subheader("Step 1 — Upload your resume")
    pdf = st.file_uploader(
        "Upload PDF Resume",
        type=["pdf"],
        key=f"pdf_{route}",
        help="If you also paste text, the PDF takes precedence.",
    )
    text = st.text_area(
        "Paste resume text instead" if route == "predict" else "Or paste resume text",
        height=150 if route == "predict" else 130,
        placeholder="Paste your resume text here...",
        key=f"text_{route}",
    )
    return pdf, text


def job_input(key: str) -> str:
    st.subheader("Step 2 — Paste the job description")
    return st.text_area(
        "Job Description",
        height=220,
        placeholder="Paste the full job description here...",
        key=key,
    )


tab1, tab2, tab3 = st.tabs(
    ["🔍 Analyze Resume", "🎯 Match with Job", "📦 Batch Screening"]
)
with tab1, st.form("predict"):
    role_pdf, role_text = resume_input("predict")
    predict = st.form_submit_button("🚀 Predict My Role", use_container_width=True)

with tab2, st.form("match"):
    pdf, text = resume_input("match")
    job = job_input("jd_text")
    review = st.checkbox(
        "Show requirement evidence from my résumé",
        key="include_evidence",
        help="Enter one English task per line. Excerpts may reveal personal details.",
    )
    match = st.form_submit_button("📊 Check My Match", use_container_width=True)

with tab3, st.form("batch"):
    st.subheader("Step 1 — Upload a ZIP file of resumes")
    archive = st.file_uploader(
        "Upload ZIP of Resumes",
        type=["zip"],
        key="zip_batch",
        help="ZIP file containing PDF resumes only.",
    )
    batch_job = job_input("batch_jd_text")
    screen = st.form_submit_button("📊 Screen All Resumes", use_container_width=True)

# Build the complete widget tree before slow inference or variable-length output.
if predict:
    with tab1:
        result = submit("predict", role_pdf, role_text)
        if result is not None:
            st.caption("Last submission. Submit again after changing inputs.")
            show_prediction(result)
elif match:
    with tab2:
        result = submit("match", pdf, text, job, include_evidence=review)
        if result is not None:
            st.caption("Last submission. Submit again after changing inputs.")
            show_match(result, review)
elif screen:
    with tab3:
        result = submit("batch", archive, job=batch_job)
        if result is not None:
            show_batch(result)

st.divider()
st.caption(
    "AI Resume Screener — Built with scikit-learn, sentence-transformers, Flask & Streamlit"
)
