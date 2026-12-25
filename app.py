import streamlit as st
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from io import BytesIO
def create_pdf_report(similarity, skill, matched, missing):

    buffer = BytesIO()

    pdf = canvas.Canvas(buffer, pagesize=letter)

    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(50, 750, "AI Resume Analysis Report")

    pdf.setFont("Helvetica", 12)

    pdf.drawString(50, 700, f"Text Similarity: {similarity}%")
    pdf.drawString(50, 675, f"Skill Match: {skill}%")

    pdf.drawString(50, 630, "Matched Skills:")

    y = 605
    for item in matched:
        pdf.drawString(70, y, "- " + item)
        y -= 20

    y -= 20
    pdf.drawString(50, y, "Missing Skills:")

    y -= 25
    for item in missing:
        pdf.drawString(70, y, "- " + item)
        y -= 20

    pdf.save()

    buffer.seek(0)

    return buffer.getvalue()

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)

st.title("📄 AI Resume Analyzer")
st.write("Analyze your resume and match it with a job description.")

st.divider()

# Skills database
skills_list = [
    "python", "java", "c++", "sql",
    "machine learning", "deep learning",
    "artificial intelligence", "data analysis",
    "pandas", "numpy", "scikit-learn",
    "tensorflow", "pytorch", "streamlit",
    "html", "css", "javascript",
    "git", "github", "excel",
    "natural language processing",
    "data visualization", "power bi",
    "communication", "problem solving"
]

# Upload resume
resume_file = st.file_uploader(
    "Upload your Resume (PDF)",
    type=["pdf"]
)

# Job description
job_description = st.text_area(
    "Enter Job Description",
    placeholder="Paste the job description here..."
)

if st.button("Analyze Resume"):

    if resume_file is None:
        st.warning("Please upload your resume.")

    elif not job_description.strip():
        st.warning("Please enter a job description.")

    else:
        try:
            # Extract text from PDF
            pdf_reader = PdfReader(resume_file)

            resume_text = ""

            for page in pdf_reader.pages:
                text = page.extract_text()

                if text:
                    resume_text += text + " "

            if not resume_text.strip():
                st.error(
                    "Text could not be extracted. "
                    "Please upload a text-based PDF."
                )

            else:
                resume_lower = resume_text.lower()
                job_lower = job_description.lower()

                # Find skills in resume
                resume_skills = [
                    skill for skill in skills_list
                    if re.search(
                        r"\b" + re.escape(skill) + r"\b",
                        resume_lower
                    )
                ]

                # Find skills in job description
                job_skills = [
                    skill for skill in skills_list
                    if re.search(
                        r"\b" + re.escape(skill) + r"\b",
                        job_lower
                    )
                ]

                # Compare resume and job description
                vectorizer = TfidfVectorizer()

                vectors = vectorizer.fit_transform([
                    resume_text,
                    job_description
                ])

                similarity = cosine_similarity(
                    vectors[0:1],
                    vectors[1:2]
                )[0][0]

                similarity_score = round(
                    similarity * 100, 2
                )

                # Calculate skill match
                matched_skills = [
                    skill for skill in job_skills
                    if skill in resume_skills
                ]

                missing_skills = [
                    skill for skill in job_skills
                    if skill not in resume_skills
                ]

                if job_skills:
                    skill_score = round(
                        len(matched_skills)
                        / len(job_skills) * 100,
                        2
                    )
                else:
                    skill_score = 0

                # Display results
                st.success("Resume analyzed successfully!")

                st.subheader("📊 Analysis Results")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Text Similarity",
                        f"{similarity_score}%"
                    )

                with col2:
                    st.metric(
                        "Skill Match",
                        f"{skill_score}%"
                    )

                st.progress(skill_score / 100)

                st.subheader("✅ Matched Skills")

                if matched_skills:
                    st.write(", ".join(matched_skills))
                else:
                    st.write("No matching skills found.")

                st.subheader("📌 Missing Skills")

                if missing_skills:
                    st.write(", ".join(missing_skills))
                else:
                    st.write("No missing skills found!")

                st.subheader("💡 Suggestions")

                if missing_skills:
                    st.write(
                        "Consider learning these skills: "
                        + ", ".join(missing_skills)
                    )
                else:
                    st.write(
                        "Your resume contains the listed job skills."
                    )

                # Generate PDF report
                pdf_report = create_pdf_report(
                    similarity_score,
                    skill_score,
                    matched_skills,
                    missing_skills
                )

                st.download_button(
                    label="📥 Download Analysis Report",
                    data=pdf_report,
                    file_name="Resume_Analysis_Report.pdf",
                    mime="application/pdf"
                )
        except Exception as e:
            st.error(f"Error analyzing resume: {e}")