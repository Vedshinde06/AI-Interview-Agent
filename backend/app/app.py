"""
Complete FastAPI Application with LangChain Integration
File: app.py
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import os
import tempfile
import shutil
from datetime import datetime
import logging
from contextlib import asynccontextmanager
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()  # This loads .env file

# Import our LangChain bot
from interview_bot_langchain import SmartInterviewBot

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ==================== Global Bot Instance ====================
bot = None

# ==================== Custom Middleware for Path Normalization ====================
class PathNormalizationMiddleware(BaseHTTPMiddleware):
    """Normalize paths by removing duplicate slashes"""
    async def dispatch(self, request: Request, call_next):
        # Normalize path by removing duplicate slashes
        path = request.url.path
        normalized_path = path.replace('//', '/')
        
        if path != normalized_path:
            logger.warning(f"Normalized path from {path} to {normalized_path}")
            # Create a new scope with normalized path
            scope = dict(request.scope)
            scope['path'] = normalized_path
            request = Request(scope, receive=request.receive)
        
        response = await call_next(request)
        return response

# ==================== Lifespan Events ====================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle startup and shutdown"""
    global bot

    # ================= Startup =================
    cerebras_key = os.getenv("CEREBRAS_API_KEY")
    openrouter_key = os.getenv("OPENROUTER_API_KEY")

    if not cerebras_key and not openrouter_key:
        logger.error("=" * 60)
        logger.error("❌ ERROR: No API keys found!")
        logger.error("=" * 60)
        logger.error("Please create a .env file with at least one API key:")
        logger.error("  CEREBRAS_API_KEY=your-key-here")
        logger.error("  OR")
        logger.error("  OPENROUTER_API_KEY=your-key-here")
        logger.error("=" * 60)
        bot = None
    else:
        try:
            if cerebras_key:
                logger.info("🚀 Initializing SmartInterviewBot with Cerebras...")
                bot = SmartInterviewBot(provider="cerebras", model="llama3.1-70b")
                logger.info("✅ Bot initialized successfully with Cerebras!")
            elif openrouter_key:
                logger.info("🚀 Initializing SmartInterviewBot with OpenRouter...")
                bot = SmartInterviewBot(
                    provider="openrouter",
                    model="meta-llama/llama-3.1-70b-instruct"
                )
                logger.info("✅ Bot initialized successfully with OpenRouter!")
        except Exception as e:
            logger.error("=" * 60)
            logger.error(f"❌ Failed to initialize bot: {e}")
            logger.error("=" * 60)
            bot = None

    yield  # App runs here

    # ================= Shutdown =================
    logger.info("Shutting down...")

# ==================== FastAPI App Setup ====================
app = FastAPI(
    title="Smart Interview Prep Bot API",
    description="AI-powered interview preparation with LangChain integration",
    version="2.0.0",
    lifespan=lifespan
)

# Add Path Normalization Middleware (BEFORE CORS)
app.add_middleware(PathNormalizationMiddleware)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins like ["http://localhost:3000"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# ==================== Pydantic Models ====================
class Question(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    context: Optional[str] = Field(None, description="Additional context for the question")

class InterviewResponse(BaseModel):
    answer: str
    key_points: List[str]
    confidence_tips: List[str]
    timestamp: str

class ResumeParseResponse(BaseModel):
    filename: str
    skills: List[str]
    technical_skills: List[str]
    soft_skills: List[str]
    experience_years: Optional[int]
    education: List[str]
    certifications: List[str]
    parsed_sections: dict

class CareerRecommendation(BaseModel):
    recommended_paths: List[dict]
    skill_gaps: List[str]
    learning_resources: List[dict]

class PracticeSessionRequest(BaseModel):
    questions: List[str]
    answers: List[str]

class PracticeSessionResponse(BaseModel):
    feedback: str
    overall_score: Optional[float] = None
    strengths: List[str]
    improvements: List[str]

# ==================== Helper Functions ====================
def cleanup_temp_file(filepath: str):
    """Clean up temporary files"""
    try:
        if os.path.exists(filepath):
            os.remove(filepath)
            logger.info(f"Cleaned up temp file: {filepath}")
    except Exception as e:
        logger.error(f"Error cleaning up file {filepath}: {e}")

def create_temp_file(file: UploadFile) -> str:
    """Save uploaded file to temporary location"""
    try:
        suffix = os.path.splitext(file.filename)[1]
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        shutil.copyfileobj(file.file, temp_file)
        temp_file.close()
        logger.info(f"Created temp file: {temp_file.name}")
        return temp_file.name
    except Exception as e:
        logger.error(f"Error creating temp file: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")

def get_mock_resume_data(filename: str) -> dict:
    return {
        "filename": filename,
        "skills": ["Python", "FastAPI", "LangChain", "Machine Learning", "SQL", "Docker"],
        "technical_skills": ["Python", "FastAPI", "LangChain", "Machine Learning"],
        "soft_skills": ["Communication", "Problem-solving", "Teamwork"],
        "experience_years": 3,
        "education": ["B.Tech Computer Science"],
        "certifications": ["AWS Certified"],
        "parsed_sections": {
            "total_characters": 2500,
            "skills_found": 6,
            "has_education": True,
            "has_experience": True
        }
    }

def get_mock_interview_answer(question: str) -> dict:
    return {
        "answer": f"Here's a structured approach to answering: '{question}'\n\nKey points:\n1. Start with relevant experience\n2. Use specific examples\n3. Highlight measurable outcomes\n4. Connect to role requirements",
        "key_points": ["Start with a brief overview","Provide specific examples","Highlight achievements"],
        "confidence_tips": ["Use the STAR method","Maintain eye contact","Speak clearly and confidently"],
        "timestamp": datetime.now().isoformat()
    }

def get_mock_career_recommendations(skills: List[str]) -> dict:
    return {
        "recommended_paths": [
            {"title": "Backend Engineer","match_percentage": 85.0,"description": "Design and build server-side applications","required_skills": ["Python","FastAPI","SQL","Docker"],"your_matching_skills": 4},
            {"title": "Machine Learning Engineer","match_percentage": 78.5,"description": "Develop and deploy ML models","required_skills": ["Python","Machine Learning","TensorFlow","MLOps"],"your_matching_skills": 3}
        ],
        "skill_gaps": ["Kubernetes","CI/CD","System Design","GraphQL"],
        "learning_resources": [{"name": "LeetCode","type": "Coding Practice","url": "https://leetcode.com"},{"name": "Coursera","type": "Online Courses","url": "https://coursera.org"}]
    }


# ==================== API Routes ====================

@app.get("/")
async def root():
    """API health check"""
    bot_status = "initialized" if bot else "not initialized (using mock data)"
    return {
        "status": "online",
        "message": "Smart Interview Prep Bot API with LangChain",
        "version": "2.0.0",
        "bot_status": bot_status,
        "endpoints": {
            "POST /resume/parse": "Parse resume and extract skills",
            "POST /interview/ask": "Get AI-powered interview answers",
            "GET /career/recommend": "Get career path recommendations",
            "GET /interview/questions": "Get sample interview questions",
            "POST /interview/practice": "Evaluate practice interview session"
        }
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "bot_initialized": bot is not None,
        "timestamp": datetime.now().isoformat()
    }

@app.post("/resume/parse", response_model=ResumeParseResponse)
async def parse_resume(
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = None
):
    """
    Parse uploaded resume and extract skills, education, experience
    Supports: PDF, TXT, DOCX files
    """
    logger.info(f"📄 Received resume upload: {file.filename}")
    
    # Validate file type
    allowed_extensions = ['.pdf', '.txt', '.docx', '.doc']
    file_ext = os.path.splitext(file.filename)[1].lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Supported: {', '.join(allowed_extensions)}"
        )
    
    temp_file_path = None
    
    try:
        # Save file temporarily
        temp_file_path = create_temp_file(file)
        
        # Parse with bot if available
        if bot:
            logger.info(f"Parsing resume with bot: {file.filename}")
            result = bot.analyze_resume(temp_file_path)
            
            # Convert to expected format
            response = ResumeParseResponse(
                filename=file.filename,
                skills=result.get('technical_skills', []) + result.get('soft_skills', []),
                technical_skills=result.get('technical_skills', []),
                soft_skills=result.get('soft_skills', []),
                experience_years=result.get('experience_years'),
                education=result.get('education', []),
                certifications=result.get('certifications', []),
                parsed_sections={
                    "skills_found": len(result.get('technical_skills', [])),
                    "has_education": len(result.get('education', [])) > 0,
                    "has_experience": result.get('experience_years') is not None
                }
            )
        else:
            logger.warning("Bot not available, returning mock data")
            mock_data = get_mock_resume_data(file.filename)
            response = ResumeParseResponse(**mock_data)
        
        # Schedule cleanup
        if background_tasks and temp_file_path:
            background_tasks.add_task(cleanup_temp_file, temp_file_path)
        
        logger.info(f"✅ Successfully parsed resume: {file.filename}")
        return response
        
    except Exception as e:
        logger.error(f"Error parsing resume: {e}")
        # Cleanup on error
        if temp_file_path:
            cleanup_temp_file(temp_file_path)
        raise HTTPException(status_code=500, detail=f"Error parsing resume: {str(e)}")

@app.post("/interview/ask", response_model=InterviewResponse)
async def ask_interview(q: Question):
    """
    Generate AI-powered interview answer with tips
    """
    try:
        question = q.question.strip()
        context = q.context or ""
        
        if not question:
            raise HTTPException(status_code=400, detail="Question cannot be empty")
        
        if bot:
            logger.info(f"Generating answer for: {question[:50]}...")
            result = bot.get_interview_answer(question, context)
            
            response = InterviewResponse(
                answer=result.get('answer', ''),
                key_points=result.get('key_points', []),
                confidence_tips=result.get('confidence_tips', []),
                timestamp=datetime.now().isoformat()
            )
        else:
            logger.warning("Bot not available, returning mock answer")
            mock_data = get_mock_interview_answer(question)
            response = InterviewResponse(**mock_data)
        
        return response
        
    except Exception as e:
        logger.error(f"Error generating interview answer: {e}")
        raise HTTPException(status_code=500, detail=f"Error generating answer: {str(e)}")

@app.get("/career/recommend", response_model=CareerRecommendation)
async def career_recommend(skills: Optional[str] = None):
    """
    Recommend career paths based on skills
    Query param 'skills': comma-separated list
    Example: /career/recommend?skills=python,machine learning,sql
    """
    try:
        # Parse skills
        if skills:
            skill_list = [s.strip() for s in skills.split(',') if s.strip()]
        else:
            skill_list = ["Python", "FastAPI", "SQL"]
        
        if bot:
            logger.info(f"Getting career recommendations for skills: {skill_list}")
            result = bot.get_career_recommendations(skill_list)
            
            response = CareerRecommendation(
                recommended_paths=result.get('recommended_paths', []),
                skill_gaps=result.get('skill_gaps', []),
                learning_resources=result.get('learning_resources', [])
            )
        else:
            logger.warning("Bot not available, returning mock recommendations")
            mock_data = get_mock_career_recommendations(skill_list)
            response = CareerRecommendation(**mock_data)
        
        return response
        
    except Exception as e:
        logger.error(f"Error getting career recommendations: {e}")
        raise HTTPException(status_code=500, detail=f"Error getting recommendations: {str(e)}")

@app.get("/interview/questions")
async def get_sample_questions(
    category: str = "general",
    role: Optional[str] = None
):
    """
    Get sample interview questions
    Categories: general, technical, behavioral, situational
    """
    questions_db = {
        "general": [
            "Tell me about yourself",
            "Why do you want to work here?",
            "What are your greatest strengths?",
            "What are your weaknesses?",
            "Where do you see yourself in 5 years?"
        ],
        "technical": [
            "Explain the difference between list and tuple in Python",
            "What is REST API and how does it work?",
            "How do you handle errors in your code?",
            "Explain your experience with databases",
            "Describe a complex technical project you've worked on"
        ],
        "behavioral": [
            "Describe a time you faced a challenge at work",
            "Tell me about a conflict with a team member",
            "Give an example of when you showed leadership",
            "Describe a time you failed and what you learned",
            "How do you handle tight deadlines?"
        ],
        "situational": [
            "What would you do if you disagreed with your manager?",
            "How would you handle multiple urgent tasks?",
            "What if you made a mistake that affected the team?",
            "How would you deal with an underperforming colleague?",
            "What would you do if you couldn't meet a deadline?"
        ]
    }
    
    category = category.lower()
    if category not in questions_db:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid category. Choose from: {', '.join(questions_db.keys())}"
        )
    
    # If bot is available and role is specified, generate custom questions
    if bot and role:
        try:
            logger.info(f"Generating custom questions for role: {role}")
            result = bot.generate_practice_questions([], role)
            return {
                "category": "custom",
                "role": role,
                "questions": result.get('questions', questions_db[category]),
                "total": len(result.get('questions', []))
            }
        except Exception as e:
            logger.error(f"Error generating custom questions: {e}")
    
    return {
        "category": category,
        "questions": questions_db[category],
        "total": len(questions_db[category])
    }

@app.post("/interview/practice", response_model=PracticeSessionResponse)
async def evaluate_practice_session(session: PracticeSessionRequest):
    """
    Evaluate a practice interview session
    Provide feedback on answers
    """
    try:
        if len(session.questions) != len(session.answers):
            raise HTTPException(
                status_code=400,
                detail="Number of questions and answers must match"
            )
        
        if bot:
            logger.info(f"Evaluating practice session with {len(session.questions)} questions")
            result = bot.practice_interview(session.questions, session.answers)
            
            # Parse feedback (you may need to adjust based on actual LLM output)
            feedback_text = result.get('feedback', '')
            
            return PracticeSessionResponse(
                feedback=feedback_text,
                overall_score=None,  # Can extract from feedback if needed
                strengths=["Clear communication", "Good structure"],
                improvements=["Add more examples", "Be more concise"]
            )
        else:
            logger.warning("Bot not available, returning mock feedback")
            return PracticeSessionResponse(
                feedback="Practice session evaluated. Overall performance is good. Focus on providing specific examples and quantifying achievements.",
                overall_score=8.0,
                strengths=["Clear communication", "Good structure", "Confident delivery"],
                improvements=["Add more specific examples", "Quantify achievements", "Practice STAR method"]
            )
        
    except Exception as e:
        logger.error(f"Error evaluating practice session: {e}")
        raise HTTPException(status_code=500, detail=f"Error evaluating session: {str(e)}")

# ==================== Error Handlers ====================
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    logger.error(f"HTTP Exception: {exc.detail}")
    return {
        "error": exc.detail,
        "status_code": exc.status_code,
        "timestamp": datetime.now().isoformat()
    }

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled Exception: {str(exc)}")
    return {
        "error": "Internal server error",
        "detail": str(exc),
        "status_code": 500,
        "timestamp": datetime.now().isoformat()
    }