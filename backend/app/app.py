from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Smart Interview Prep Bot API")

# Allow Streamlit to talk to FastAPI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Models
class Question(BaseModel):
    question: str

# Routes
@app.post("/resume/parse")
async def parse_resume(file: UploadFile = File(...)):
    content = await file.read()
    # Placeholder: extract skills using NLP later
    return {"filename": file.filename, "skills": ["Python", "ML", "FastAPI"]}

@app.post("/interview/ask")
async def ask_interview(q: Question):
    # Placeholder: call LLaMA / Cerebras later
    return {"answer": f"Simulated AI answer for: '{q.question}'"}

@app.get("/career/recommend")
def career_recommend():
    # Placeholder: recommend career path based on skills
    return {"recommended_path": ["Backend Engineer", "ML Engineer", "AI Researcher"]}
