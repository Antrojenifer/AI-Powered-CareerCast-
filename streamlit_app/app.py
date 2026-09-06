"""
CareerCast Review UI — Milestone 3 + 4
- Resume/skills input, ranking, skill gap, roadmap
- Career comparison view
- Cohort analytics (from dataset)
- PDF / JSON / CSV export
"""
from __future__ import annotations

import io
import json
import os
import sys
from collections import Counter

import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ml.predict import predict_career, get_metrics
from ml.skill_gap import analyze_skill_gap, build_learning_roadmap

st.set_page_config(page_title="CareerCast Review", page_icon="🎯", layout="wide")
st.title("AI-Powered Career Intelligence Platform")
st.caption("Milestone 3–4 · Prediction · Skill gap · Comparison · Cohort analytics · Export")


def load_dataset():
    path = os.path.join(ROOT, "dataset", "career_dataset.csv")
    if os.path.exists(path):
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def build_pdf_bytes(payload: dict) -> bytes:
    """Simple PDF report via reportlab if available."""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
        from reportlab.lib.units import inch
    except ImportError:
        return b""

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    width, height = A4
    y = height - 0.75 * inch
    c.setFont("Helvetica-Bold", 14)
    c.drawString(0.75 * inch, y, "CareerCast Analysis Report")
    y -= 24
    c.setFont("Helvetica", 10)
    lines = [
        f"Name: {payload.get('name', '')}",
        f"Skills: {payload.get('skills_input', '')[:120]}",
        f"Top career: {payload.get('prediction', {}).get('predicted_career', '')}",
        f"Confidence: {payload.get('prediction', {}).get('confidence', '')}%",
        f"Selected domain: {payload.get('selected_domain', '')}",
        f"Skills already have: {', '.join(payload.get('skills_already_have') or [])}",
        f"Skills to learn: {', '.join(payload.get('skills_to_learn') or [])}",
    ]
    for line in lines:
        if y < inch:
            c.showPage()
            y = height - inch
            c.setFont("Helvetica", 10)
        c.drawString(0.75 * inch, y, line[:110])
        y -= 16
    y -= 8
    c.setFont("Helvetica-Bold", 11)
    c.drawString(0.75 * inch, y, "Improvement plan")
    y -= 16
    c.setFont("Helvetica", 10)
    for ph in (payload.get("roadmap") or {}).get("phases") or []:
        title = f"Phase {ph.get('phase')}: {ph.get('title')} ({ph.get('duration')})"
        c.drawString(0.75 * inch, y, title[:100])
        y -= 14
        for it in ph.get("items") or []:
            line = f"  - {it.get('skill')}: {it.get('action')}"
            if y < inch:
                c.showPage()
                y = height - inch
                c.setFont("Helvetica", 10)
            c.drawString(0.75 * inch, y, line[:105])
            y -= 13
    c.save()
    return buf.getvalue()


with st.sidebar:
    st.header("Profile")
    name = st.text_input("Name", "Demo User")
    mode = st.radio("Input", ["Paste skills", "Upload resume"], horizontal=True)
    skills_text = st.session_state.get("skills_text", "Python, SQL, Machine Learning, Pandas, Power BI")
    if mode == "Paste skills":
        skills_text = st.text_area("Skills (comma separated)", skills_text, height=100)
        st.session_state["skills_text"] = skills_text
    else:
        up = st.file_uploader("Resume PDF/DOCX", type=["pdf", "docx"])
        if up is not None:
            raw = ""
            try:
                if up.name.lower().endswith(".pdf"):
                    import pdfplumber
                    from io import BytesIO
                    with pdfplumber.open(BytesIO(up.read())) as pdf:
                        raw = "\n".join((p.extract_text() or "") for p in pdf.pages)
                else:
                    import docx
                    from io import BytesIO
                    doc = docx.Document(BytesIO(up.read()))
                    raw = "\n".join(p.text for p in doc.paragraphs)
            except Exception as e:
                st.warning(f"Parse limited: {e}")
            catalog = ["Python", "Java", "JavaScript", "SQL", "HTML", "CSS", "React", "Docker",
                       "AWS", "Machine Learning", "Pandas", "NumPy", "Power BI", "Git", "Linux"]
            found = [s for s in catalog if s.lower() in raw.lower()]
            skills_text = st.text_area("Extracted skills", ", ".join(found) or skills_text, height=100)
            st.session_state["skills_text"] = skills_text
        else:
            skills_text = st.text_area("Skills", skills_text, height=80)
            st.session_state["skills_text"] = skills_text

    degree = st.selectbox("Degree", ["B.Tech", "B.E", "M.Tech", "MCA", "B.Sc", "Not Specified"])
    experience = st.number_input("Experience (years)", 0.0, 40.0, 1.0, 0.5)
    top_k = st.slider("Top-K", 3, 7, 5)
    run = st.button("Run Analysis", type="primary", use_container_width=True)

tabs = st.tabs(["Analysis", "Career Comparison", "Cohort Analytics", "Model Info"])

if run:
    skills_final = (st.session_state.get("skills_text") or "").strip()
    if not skills_final:
        st.error("Enter skills first.")
    else:
        with st.spinner("Analyzing..."):
            result = predict_career(
                skills=skills_final, degree=degree, experience=float(experience), top_k=int(top_k)
            )
        st.session_state["result"] = result
        st.session_state["user_skills"] = result.get("user_skills", [])
        st.session_state["name"] = name
        st.success("Analysis complete.")

if "result" not in st.session_state:
    with tabs[0]:
        st.info("Enter skills (or upload resume) and click **Run Analysis**.")
else:
    result = st.session_state["result"]
    user_skills = st.session_state.get("user_skills", [])
    top_careers = result.get("top_careers", [])
    career_names = [c.get("career") for c in top_careers if c.get("career")] or [result.get("predicted_career")]

    with tabs[0]:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Top Career", result.get("predicted_career", "-"))
        c2.metric("Confidence", f"{result.get('confidence', 0)}%")
        pg = analyze_skill_gap(user_skills, result.get("predicted_career", ""))
        c3.metric("Skill Match", f"{pg.get('match_percent', 0)}%")
        c4.metric("Model", str(result.get("model_used", "logistic_regression")).replace("_", " ").title())

        df = pd.DataFrame([
            {
                "Rank": i,
                "Career": it.get("career"),
                "Confidence %": it.get("confidence"),
                "Skill Match %": it.get("skill_match", it.get("alignment_score", 0)),
            }
            for i, it in enumerate(top_careers, 1)
        ])
        st.subheader("Career ranking")
        st.dataframe(df, use_container_width=True, hide_index=True)
        if not df.empty:
            st.bar_chart(df.set_index("Career")[["Confidence %", "Skill Match %"]])

        selected = st.selectbox("Select domain for skill gap", career_names, key="domain_select")
        gap = analyze_skill_gap(user_skills, selected)
        matched = gap.get("matched_skills") or gap.get("matched") or []
        missing = gap.get("missing_skills") or gap.get("missing") or []
        left, right = st.columns(2)
        with left:
            st.markdown(f"**Skills you have for {selected}**")
            st.write(", ".join(matched) if matched else "None listed")
        with right:
            st.markdown(f"**Skills to learn for {selected}**")
            st.write(", ".join(missing) if missing else "No major gaps")

        st.subheader("Actionable improvement plan")
        try:
            roadmap = build_learning_roadmap(user_skills, selected)
        except Exception:
            roadmap = {"phases": [], "summary": ""}
        st.caption(roadmap.get("summary", ""))
        for ph in roadmap.get("phases", []):
            st.markdown(f"**Phase {ph.get('phase')}: {ph.get('title')} ({ph.get('duration')})**")
            for it in ph.get("items") or []:
                st.markdown(f"- **{it.get('skill')}** — {it.get('action')}")

        payload = {
            "name": st.session_state.get("name", name),
            "skills_input": st.session_state.get("skills_text", ""),
            "selected_domain": selected,
            "skills_already_have": matched,
            "skills_to_learn": missing,
            "prediction": result,
            "roadmap": roadmap,
        }
        st.subheader("Export")
        b1, b2, b3 = st.columns(3)
        b1.download_button("JSON", data=json.dumps(payload, indent=2, default=str),
                           file_name="careercast_report.json", mime="application/json")
        csv_buf = io.StringIO()
        df.to_csv(csv_buf, index=False)
        b2.download_button("CSV ranking", data=csv_buf.getvalue(), file_name="ranking.csv", mime="text/csv")
        pdf_bytes = build_pdf_bytes(payload)
        if pdf_bytes:
            b3.download_button("PDF report", data=pdf_bytes, file_name="careercast_report.pdf", mime="application/pdf")
        else:
            b3.caption("Install reportlab for PDF export")

    with tabs[1]:
        st.subheader("Career comparison")
        if len(career_names) >= 2:
            a = st.selectbox("Career A", career_names, index=0, key="cmp_a")
            b = st.selectbox("Career B", career_names, index=min(1, len(career_names)-1), key="cmp_b")
            ga, gb = analyze_skill_gap(user_skills, a), analyze_skill_gap(user_skills, b)
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"### {a}")
                st.metric("Skill match", f"{ga.get('match_percent', 0)}%")
                st.write("Have:", ", ".join(ga.get("matched_skills") or ga.get("matched") or []) or "—")
                st.write("Need:", ", ".join(ga.get("missing_skills") or ga.get("missing") or []) or "—")
            with col2:
                st.markdown(f"### {b}")
                st.metric("Skill match", f"{gb.get('match_percent', 0)}%")
                st.write("Have:", ", ".join(gb.get("matched_skills") or gb.get("matched") or []) or "—")
                st.write("Need:", ", ".join(gb.get("missing_skills") or gb.get("missing") or []) or "—")
            cmp_df = pd.DataFrame([
                {"Career": a, "Match %": ga.get("match_percent", 0),
                 "Matched": len(ga.get("matched_skills") or ga.get("matched") or []),
                 "Missing": len(ga.get("missing_skills") or ga.get("missing") or [])},
                {"Career": b, "Match %": gb.get("match_percent", 0),
                 "Matched": len(gb.get("matched_skills") or gb.get("matched") or []),
                 "Missing": len(gb.get("missing_skills") or gb.get("missing") or [])},
            ])
            st.bar_chart(cmp_df.set_index("Career")[["Match %"]])
        else:
            st.info("Need at least two ranked careers to compare.")

    with tabs[2]:
        st.subheader("Cohort analytics (training dataset)")
        ds = load_dataset()
        if ds.empty:
            st.warning("Dataset not found at dataset/career_dataset.csv")
        else:
            st.write(f"Records: **{len(ds)}**")
            # try common column names
            career_col = next((c for c in ds.columns if c.lower() in ("career", "label", "target", "role")), None)
            if career_col:
                counts = ds[career_col].value_counts().head(15)
                st.bar_chart(counts)
                st.dataframe(counts.rename("count").reset_index().rename(columns={"index": career_col}),
                             use_container_width=True, hide_index=True)
            else:
                st.write("Columns:", list(ds.columns))
                st.dataframe(ds.head(20), use_container_width=True)

    with tabs[3]:
        st.subheader("Model metrics")
        metrics = get_metrics() or {}
        models = metrics.get("models") or {}
        if models:
            mdf = pd.DataFrame([
                {
                    "Model": k.replace("_", " ").title(),
                    "Accuracy": v.get("accuracy"),
                    "Precision": v.get("precision"),
                    "Recall": v.get("recall"),
                    "F1": v.get("f1_score"),
                }
                for k, v in models.items()
            ])
            st.dataframe(mdf, use_container_width=True, hide_index=True)
            st.caption(f"Best model: {metrics.get('best_model', 'logistic_regression')}")
        else:
            st.write("metrics.json not loaded.")
        st.markdown("**Package:** `careercast` v4.0.0 · CLI: `careercast predict --skills \"Python, SQL\"`")
