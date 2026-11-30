"""
================================================================================
Practical 10 — Case Study 2: AI Resume Screening & Gap Analysis System (Agentic AI)
Course: CSUC301 – Machine Learning (2025-26 ODD)
Reference: 2025-26-ODD-CE362-ML-PracticalList.pdf (Practical 10, Case Study 2)

Objective:
  Design an Agentic AI system that evaluates a candidate's resume against a
  job profile and generates an assessment report (matching skills, gaps,
  recommendations).

Agent Architecture (5 agents):
  Agent 1: Resume Analysis Agent       -> structured candidate summary
  Agent 2: Job Requirement Analysis Agent -> structured job profile
  Agent 3: Matching Agent              -> skill matching report + suitability score
  Agent 4: Gap Analysis Agent          -> gap analysis report
  Agent 5: Recommendation Agent        -> improvement roadmap

Inputs:
  Input 1: Candidate Resume (PDF)  — Education, Skills, Projects, Certifications, Experience
  Input 2: Job Profile (PDF/Text)  — Required Skills, Preferred Skills, Responsibilities, Experience

Expected Outputs:
  1. Candidate Profile Summary
  2. Job Profile Summary
  3. Skill Matching Report (matching/missing skills, suitability score)
  4. Gap Analysis Report (technical/experience/project gaps)
  5. Resume Improvement Recommendations (high priority)

Note: This implementation is a rule-based / keyword-matching prototype that
demonstrates the agentic architecture. For a production Agentic AI system,
replace the keyword matchers with LLM-based agents (e.g., via transformers /
OpenAI / local LLMs) for resume parsing and semantic matching.

Tools: Python, Pandas, (optional) pdfplumber for PDF text extraction,
       transformers for LLM-based agents
================================================================================
"""

import json
import os
import re

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OUTPUT_DIR = "."


def save_json(data, name):
    path = os.path.join(OUTPUT_DIR, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"[Saved] {path}")


# ===========================================================================
# Helper: simple text extraction (placeholder for PDF parsing)
# ===========================================================================
def extract_text_from_pdf_stub(path):
    """
    Stub for PDF text extraction. In a real system use pdfplumber / PyPDF2:
        import pdfplumber
        with pdfplumber.open(path) as pdf:
            text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    Here we accept either a file path (reads .txt) or raw text directly.
    """
    if os.path.exists(path) and path.lower().endswith(".txt"):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    # If it's not a file, treat the input as raw text.
    return path


def tokenize(text):
    """Lowercase and split into word tokens."""
    text = text.lower()
    tokens = re.findall(r"[a-z0-9#+.\-]+", text)
    return set(tokens)


# ===========================================================================
# SKILL LIBRARY (can be extended / loaded from a file)
# ===========================================================================
TECHNICAL_SKILLS = {
    "python", "java", "c++", "c", "javascript", "typescript", "sql", "nosql",
    "mongodb", "postgresql", "mysql", "redis", "aws", "azure", "gcp", "docker",
    "kubernetes", "git", "linux", "unix", "html", "css", "react", "angular",
    "vue", "node", "django", "flask", "fastapi", "spring", "hadoop", "spark",
    "hadoop", "tableau", "powerbi", "excel", "pandas", "numpy", "scikit-learn",
    "tensorflow", "pytorch", "keras", "nlp", "computer vision", "opencv",
    "rest api", "graphql", "microservices", "ci/cd", "jenkins", "terraform",
    "ansible", "agile", "scrum", "jira",
}
SOFT_SKILLS = {
    "communication", "leadership", "teamwork", "problem solving",
    "critical thinking", "time management", "adaptability", "creativity",
    "collaboration", "presentation",
}
CERTIFICATIONS = {
    "aws certified", "azure certified", "google cloud certified",
    "pmp", "scrum master", "cisco", "comptia", "tensorflow certificate",
}
ALL_KNOWN_SKILLS = TECHNICAL_SKILLS | SOFT_SKILLS | CERTIFICATIONS


# ===========================================================================
# Agent 1: Resume Analysis Agent
# ===========================================================================
class ResumeAnalysisAgent:
    """
    Agent 1: Resume Analysis Agent
    Responsibilities: extract candidate information, categorize skills,
                      identify projects & experience, generate candidate profile.
    Output: Structured candidate summary.
    """

    def __init__(self, skill_library=ALL_KNOWN_SKILLS):
        self.skill_library = {s.lower() for s in skill_library}

    def run(self, resume_text):
        text = resume_text.lower()
        tokens = tokenize(resume_text)

        # Extract skills present in the resume.
        found_skills = sorted([s for s in self.skill_library if s in tokens or s in text])

        # Categorize skills.
        technical_found = sorted([s for s in found_skills if s in TECHNICAL_SKILLS])
        soft_found = sorted([s for s in found_skills if s in SOFT_SKILLS])
        certs_found = sorted([s for s in found_skills if s in CERTIFICATIONS])

        # Crude section detection (keyword-based).
        def section_present(keywords):
            return any(k in text for k in keywords)

        has_education = section_present(["education", "bachelor", "master", "b.tech", "m.tech", "phd", "degree"])
        has_projects = section_present(["project", "projects", "capstone"])
        has_experience = section_present(["experience", "intern", "worked", "employment", "years"])

        # Experience years heuristic.
        years_matches = re.findall(r"(\d+)\s*(?:\+?)\s*years?", text)
        experience_years = max([int(m) for m in years_matches], default=0)

        profile = {
            "candidate_summary": {
                "skills_found": found_skills,
                "technical_skills": technical_found,
                "soft_skills": soft_found,
                "certifications": certs_found,
                "experience_years_estimate": experience_years,
                "has_education_section": has_education,
                "has_projects_section": has_projects,
                "has_experience_section": has_experience,
            }
        }
        return profile


# ===========================================================================
# Agent 2: Job Requirement Analysis Agent
# ===========================================================================
class JobRequirementAnalysisAgent:
    """
    Agent 2: Job Requirement Analysis Agent
    Responsibilities: extract required skills, preferred skills,
                      experience requirements, responsibilities.
    Output: Structured job profile.
    """

    def __init__(self, skill_library=ALL_KNOWN_SKILLS):
        self.skill_library = {s.lower() for s in skill_library}

    def run(self, job_text):
        text = job_text.lower()
        tokens = tokenize(job_text)

        # Required vs preferred skills (heuristic: look near 'required'/'preferred').
        required_skills = sorted([s for s in self.skill_library if s in tokens or s in text])
        # Split into required/preferred by simple keyword proximity.
        required_section = re.findall(r"required[^\n]{0,200}", text)
        preferred_section = re.findall(r"preferred[^\n]{0,200}", text)
        required_skills = sorted(set(
            [s for s in self.skill_library if any(s in sec for sec in required_section)] or required_skills
        ))
        preferred_skills = sorted([s for s in self.skill_library if any(s in sec for sec in preferred_section)])

        # Experience requirement heuristic.
        exp_match = re.search(r"(\d+)\s*(?:\+?)\s*years?\s*of\s*experience", text)
        required_experience = int(exp_match.group(1)) if exp_match else 0

        responsibilities = []
        resp_matches = re.findall(r"(?:responsibilit|duties|role)[^\n]{0,150}", text)
        responsibilities = resp_matches[:5] if resp_matches else []

        profile = {
            "job_profile": {
                "required_skills": required_skills,
                "preferred_skills": preferred_skills,
                "required_experience_years": required_experience,
                "responsibilities": responsibilities,
            }
        }
        return profile


# ===========================================================================
# Agent 3: Matching Agent
# ===========================================================================
class MatchingAgent:
    """
    Agent 3: Matching Agent
    Responsibilities: compare resume against job profile, identify matching
                      skills, calculate suitability score.
    Output: Skill matching report.
    """

    def run(self, candidate_profile, job_profile):
        cand_skills = set(candidate_profile["candidate_summary"]["skills_found"])
        cand_tech = set(candidate_profile["candidate_summary"]["technical_skills"])
        cand_certs = set(candidate_profile["candidate_summary"]["certifications"])
        cand_exp = candidate_profile["candidate_summary"]["experience_years_estimate"]

        req_skills = set(job_profile["job_profile"]["required_skills"])
        pref_skills = set(job_profile["job_profile"]["preferred_skills"])
        req_exp = job_profile["job_profile"]["required_experience_years"]

        matching_required = sorted(cand_skills & req_skills)
        missing_required = sorted(req_skills - cand_skills)
        matching_preferred = sorted(cand_skills & pref_skills)
        missing_preferred = sorted(pref_skills - cand_skills)

        # Suitability score: weighted.
        req_count = len(req_skills) if req_skills else 1
        pref_count = len(pref_skills) if pref_skills else 1
        req_match_ratio = len(matching_required) / req_count
        pref_match_ratio = len(matching_preferred) / pref_count

        # Experience component.
        exp_score = 1.0 if cand_exp >= req_exp else (cand_exp / req_exp if req_exp > 0 else 1.0)
        exp_score = min(exp_score, 1.0)

        # Certifications bonus.
        cert_bonus = min(len(cand_certs) * 0.05, 0.2)

        suitability = round(0.5 * req_match_ratio + 0.3 * pref_match_ratio +
                            0.15 * exp_score + cert_bonus, 4)
        suitability_pct = round(suitability * 100, 2)

        report = {
            "matching_required_skills": matching_required,
            "missing_required_skills": missing_required,
            "matching_preferred_skills": matching_preferred,
            "missing_preferred_skills": missing_preferred,
            "matching_technical_skills": sorted(cand_tech & (req_skills | pref_skills)),
            "required_skill_match_ratio": round(req_match_ratio, 4),
            "preferred_skill_match_ratio": round(pref_match_ratio, 4),
            "candidate_experience_years": cand_exp,
            "required_experience_years": req_exp,
            "experience_met": cand_exp >= req_exp,
            "certifications_found": sorted(cand_certs),
            "suitability_score": suitability,
            "suitability_percentage": suitability_pct,
        }
        return report


# ===========================================================================
# Agent 4: Gap Analysis Agent
# ===========================================================================
class GapAnalysisAgent:
    """
    Agent 4: Gap Analysis Agent
    Responsibilities: identify missing skills, missing project experience,
                      missing certifications.
    Output: Gap analysis report.
    """

    def run(self, candidate_profile, job_profile, matching_report):
        cand = candidate_profile["candidate_summary"]
        job = job_profile["job_profile"]

        technical_gaps = matching_report["missing_required_skills"]
        preferred_gaps = matching_report["missing_preferred_skills"]

        # Experience gap.
        exp_gap_years = max(0, job["required_experience_years"] - cand["experience_years_estimate"])

        # Certification gap (common certs for the role not present).
        role_cert_hints = {"aws certified", "azure certified", "pmp", "scrum master"}
        missing_certs = sorted(role_cert_hints - set(cand["certifications"]))

        # Project gap heuristic: if no projects section.
        project_gap = not cand["has_projects_section"]

        gap_report = {
            "technical_gaps": technical_gaps,
            "preferred_skill_gaps": preferred_gaps,
            "experience_gap_years": exp_gap_years,
            "experience_gap": exp_gap_years > 0,
            "missing_certifications": missing_certs,
            "project_gap": project_gap,
            "has_projects_section": cand["has_projects_section"],
            "num_critical_gaps": len(technical_gaps) + (1 if exp_gap_years > 0 else 0),
        }
        return gap_report


# ===========================================================================
# Agent 5: Recommendation Agent
# ===========================================================================
class RecommendationAgent:
    """
    Agent 5: Recommendation Agent
    Responsibilities: generate recommendations for resume improvement,
                      skill enhancement, project additions, experience.
    Output: Improvement roadmap.
    """

    def run(self, candidate_profile, job_profile, matching_report, gap_report):
        high_priority = []
        medium_priority = []
        low_priority = []

        # High priority: missing required skills.
        for skill in matching_report["missing_required_skills"]:
            high_priority.append(f"Add/learn required skill: {skill}")

        # Experience gap.
        if gap_report["experience_gap"]:
            high_priority.append(
                f"Gain ~{gap_report['experience_gap_years']} more years of relevant experience "
                f"(or highlight internships/projects)."
            )

        # Missing projects.
        if gap_report["project_gap"]:
            high_priority.append("Add a Projects section with 2-3 relevant, demonstrable projects.")

        # Missing certifications.
        for cert in gap_report["missing_certifications"]:
            medium_priority.append(f"Obtain certification: {cert}")

        # Soft skills.
        missing_soft = set(SOFT_SKILLS) - set(candidate_profile["candidate_summary"]["soft_skills"])
        if missing_soft:
            low_priority.append(f"Highlight soft skills: {', '.join(sorted(missing_soft)[:5])}")

        # Preferred skills (optional but valuable).
        for skill in matching_report["missing_preferred_skills"][:5]:
            low_priority.append(f"Nice-to-have: learn {skill}")

        roadmap = {
            "high_priority": high_priority,
            "medium_priority": medium_priority,
            "low_priority": low_priority,
            "summary": (
                f"Suitability score: {matching_report['suitability_percentage']}%. "
                f"Focus on {len(high_priority)} high-priority items first."
            ),
        }
        return roadmap


# ===========================================================================
# Orchestrator: run the 5-agent pipeline
# ===========================================================================
def run_resume_screening_pipeline(resume_input, job_input):
    """
    Runs all 5 agents and returns every deliverable.
    resume_input / job_input: file path (.txt) or raw text string.
    """
    print("=" * 70)
    print("Case Study 2 — AI Resume Screening & Gap Analysis (Agentic AI)")
    print("=" * 70)

    resume_text = extract_text_from_pdf_stub(resume_input)
    job_text = extract_text_from_pdf_stub(job_input)

    # Agent 1: Resume Analysis.
    print("\n[Agent 1] Resume Analysis Agent ...")
    agent1 = ResumeAnalysisAgent()
    candidate_profile = agent1.run(resume_text)
    print(json.dumps(candidate_profile, indent=2))

    # Agent 2: Job Requirement Analysis.
    print("\n[Agent 2] Job Requirement Analysis Agent ...")
    agent2 = JobRequirementAnalysisAgent()
    job_profile = agent2.run(job_text)
    print(json.dumps(job_profile, indent=2))

    # Agent 3: Matching.
    print("\n[Agent 3] Matching Agent ...")
    agent3 = MatchingAgent()
    matching_report = agent3.run(candidate_profile, job_profile)
    print(json.dumps(matching_report, indent=2))

    # Agent 4: Gap Analysis.
    print("\n[Agent 4] Gap Analysis Agent ...")
    agent4 = GapAnalysisAgent()
    gap_report = agent4.run(candidate_profile, job_profile, matching_report)
    print(json.dumps(gap_report, indent=2))

    # Agent 5: Recommendations.
    print("\n[Agent 5] Recommendation Agent ...")
    agent5 = RecommendationAgent()
    roadmap = agent5.run(candidate_profile, job_profile, matching_report, gap_report)
    print(json.dumps(roadmap, indent=2))

    # Save all deliverables.
    save_json(candidate_profile, "practical10_resume_candidate_profile.json")
    save_json(job_profile, "practical10_resume_job_profile.json")
    save_json(matching_report, "practical10_resume_matching_report.json")
    save_json(gap_report, "practical10_resume_gap_analysis.json")
    save_json(roadmap, "practical10_resume_recommendations.json")

    print("\n" + "=" * 70)
    print("Deliverables saved (JSON): candidate_profile, job_profile, matching_report,")
    print("                           gap_analysis, recommendations.")
    print("=" * 70)
    return {
        "candidate_profile": candidate_profile,
        "job_profile": job_profile,
        "matching_report": matching_report,
        "gap_report": gap_report,
        "roadmap": roadmap,
    }


# ===========================================================================
# Demo with sample data (runs when executed directly)
# ===========================================================================
if __name__ == "__main__":
    sample_resume = """
    John Doe
    Email: john.doe@email.com | Phone: +1-555-0123

    EDUCATION
    Bachelor of Technology in Computer Science, XYZ University (2020-2024)
    Master of Science in Data Science, ABC University (2024-2025)

    SKILLS
    Python, Java, SQL, Machine Learning, TensorFlow, Scikit-learn, Pandas,
    Git, Docker, AWS, Communication, Teamwork, Leadership

    PROJECTS
    - Customer Churn Prediction: built a logistic regression model on telco data.
    - Image Classification: CNN on MNIST using Keras.

    CERTIFICATIONS
    AWS Certified Cloud Practitioner

    EXPERIENCE
    Machine Learning Intern, TechCorp (1 year)
    - Built prediction models and data pipelines.
    """

    sample_job = """
    Job Title: Machine Learning Engineer Intern

    Required Skills:
    - Python, Machine Learning, Scikit-learn, SQL, Git

    Preferred Skills:
    - TensorFlow, AWS, Docker, Deep Learning

    Responsibilities:
    - Build and evaluate ML models.
    - Clean and preprocess datasets.
    - Collaborate with the team using Git and Agile.

    Experience Requirements:
    - 1+ years of experience or relevant internship/projects.
    """

    run_resume_screening_pipeline(sample_resume, sample_job)
