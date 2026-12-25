# Career Copilot

A Streamlit-powered career, interview, and study companion that helps candidates compare resumes with job descriptions, generate ATS-tailored resumes, prepare for role-specific interviews, build project presentations (`.pptx`), and ask grounded questions across uploaded documents.

## Features

- **Compare Resume & JD:** Upload a resume and job description to get an instant skill-gap scorecard (Have, Partial/Related, Missing), an overall fit score ring, missing-skill explanations, and an ATS-tailored resume exported as a PDF.
- **Interview & Project Prep:**
  - **Interview Prep:** Works with a role description, a resume, or both (as pasted text or PDF/DOCX/TXT/MD uploads) to generate role-specific, coding, and technical questions plus interview tips.
  - **Project Prep:** Works with a project description, an uploaded file (`.pdf`, `.docx`, `.txt`, `.md`, `.py`), or both to generate a clear project explanation, a 7-slide presentation outline, and a downloadable `.pptx` deck.
- **Study Materials & Revision:** Create clear lessons, cheat sheets, and revision guides on any topic, with or without uploaded notes.
- **Ask Anything in My Docs:** Free-form Q&A grounded in your uploaded documents with source citations.
- **Doubt-Clearing Buddy:** Quick popover assistant available from any workspace.
- **User Auth:** Local registration with email verification flow, login, and saved LinkedIn/GitHub links extracted from uploaded resumes.

## Tech Stack

- **Frontend / App:** Streamlit
- **Document Parsing & Export:** `pypdf`, `python-docx`, `reportlab`, `python-pptx`
- **Backend & LLM:** Python, Pydantic, `google-genai`, `openai`, custom RAG pipeline (`src/copilot`)
- **UI Styling:** Custom CSS (`ui/styles.css`, `ui/theme.py`)

## Project Structure

```text
career-copilot/
├── app/
│   └── streamlit_app.py        # Main Streamlit dashboard
├── src/
│   └── copilot/                # Pipeline, auth, skill matching, tailoring, PDF export
├── ui/                         # Theme, CSS, and reusable UI components
├── .streamlit/
│   └── config.toml             # Streamlit theme/config settings
├── requirements.txt            # Cloud deployment dependencies
├── requirements-serve.txt      # Serving dependencies list
└── README.md