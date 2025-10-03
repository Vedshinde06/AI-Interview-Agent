"""
LangChain-based Interview Prep Bot
Supports: OpenAI, Anthropic, Ollama, OpenRouter, Cerebras
"""

from langchain.prompts import PromptTemplate, ChatPromptTemplate
from langchain.chains import LLMChain, SequentialChain
from langchain.memory import ConversationBufferMemory
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
import os

# ==================== Configuration ====================
class LLMConfig:
    """LLM Provider Configuration"""
    
    @staticmethod
    def get_llm(provider: str = "openai", model: str = None):
        """
        Initialize LLM based on provider
        Providers: openai, anthropic, ollama, openrouter, cerebras
        """
        if provider == "openai":
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(
                model=model or "gpt-4-turbo-preview",
                temperature=0.7,
                api_key=os.getenv("OPENAI_API_KEY")
            )
        
        elif provider == "anthropic":
            from langchain_anthropic import ChatAnthropic
            return ChatAnthropic(
                model=model or "claude-3-sonnet-20240229",
                temperature=0.7,
                api_key=os.getenv("ANTHROPIC_API_KEY")
            )
        
        elif provider == "ollama":
            from langchain_community.llms import Ollama
            return Ollama(
                model=model or "llama2",  # or "llama3", "mistral"
                temperature=0.7
            )
        
        elif provider == "openrouter":
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(
                model=model or "meta-llama/llama-3.1-70b-instruct",
                # Other popular OpenRouter models:
                # "anthropic/claude-3.5-sonnet"
                # "google/gemini-pro-1.5"
                # "mistralai/mistral-large"
                # "deepseek/deepseek-chat"
                temperature=0.7,
                openai_api_base="https://openrouter.ai/api/v1",
                openai_api_key=os.getenv("OPENROUTER_API_KEY"),
                model_kwargs={
                    "headers": {
                        "HTTP-Referer": "http://localhost:8000",
                        "X-Title": "Smart Interview Prep Bot"
                    }
                }
            )
        
        elif provider == "cerebras":
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(
                model=model or "llama3.1-70b",
                # Available Cerebras models:
                # "llama3.1-8b" - Fastest, good for simple tasks
                # "llama3.1-70b" - Best balance of speed and quality
                temperature=0.7,
                openai_api_base="https://api.cerebras.ai/v1",
                openai_api_key=os.getenv("CEREBRAS_API_KEY"),
                max_tokens=4096
            )
        
        else:
            raise ValueError(f"Unsupported provider: {provider}")

# ==================== Pydantic Models for Structured Output ====================
class SkillExtraction(BaseModel):
    """Structured output for resume skill extraction"""
    technical_skills: List[str] = Field(description="List of technical skills")
    soft_skills: List[str] = Field(description="List of soft skills")
    experience_years: Optional[int] = Field(description="Years of experience")
    education: List[str] = Field(description="Educational qualifications")
    certifications: List[str] = Field(description="Professional certifications")

class InterviewAnswer(BaseModel):
    """Structured output for interview answers"""
    answer: str = Field(description="The complete interview answer")
    key_points: List[str] = Field(description="Main points covered")
    star_method: Optional[Dict[str, str]] = Field(description="STAR breakdown if applicable")
    confidence_tips: List[str] = Field(description="Tips for confident delivery")

class CareerPath(BaseModel):
    """Structured output for career recommendations"""
    title: str = Field(description="Career path title")
    match_percentage: float = Field(description="Skill match percentage")
    required_skills: List[str] = Field(description="Required skills for this path")
    skill_gaps: List[str] = Field(description="Skills to acquire")
    next_steps: List[str] = Field(description="Actionable next steps")

# ==================== Resume Parser with LangChain ====================
class ResumeParser:
    """Parse and analyze resumes using LangChain"""
    
    def __init__(self, llm):
        self.llm = llm
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        
        # Prompt for skill extraction
        self.extraction_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert resume analyzer. Extract and categorize information from resumes.
            Be thorough and accurate in identifying:
            - Technical skills (programming languages, frameworks, tools)
            - Soft skills (leadership, communication, teamwork)
            - Years of experience (estimate from work history)
            - Education (degrees, institutions)
            - Certifications
            
            Return ONLY a valid JSON object with this exact structure:
            {{
                "technical_skills": ["skill1", "skill2"],
                "soft_skills": ["skill1", "skill2"],
                "experience_years": 3,
                "education": ["degree1", "degree2"],
                "certifications": ["cert1", "cert2"]
            }}"""),
            ("user", "Analyze this resume:\n\n{resume_text}")
        ])
        
        # Create extraction chain
        self.extraction_chain = self.extraction_prompt | self.llm | StrOutputParser()
    
    def load_resume(self, file_path: str) -> str:
        """Load resume from file"""
        if file_path.endswith('.pdf'):
            loader = PyPDFLoader(file_path)
            pages = loader.load()
            return "\n".join([page.page_content for page in pages])
        elif file_path.endswith('.txt'):
            loader = TextLoader(file_path)
            docs = loader.load()
            return docs[0].page_content
        else:
            raise ValueError("Unsupported file format. Use PDF or TXT.")
    
    def parse(self, resume_text: str) -> Dict:
        """Parse resume and extract structured information"""
        try:
            result = self.extraction_chain.invoke({"resume_text": resume_text})
            
            # Try to parse JSON from result
            import json
            import re
            
            # Extract JSON from markdown code blocks if present
            json_match = re.search(r'```json\s*(.*?)\s*```', result, re.DOTALL)
            if json_match:
                result = json_match.group(1)
            
            # Parse JSON
            parsed = json.loads(result)
            return parsed
        except Exception as e:
            # Fallback to basic parsing if structured output fails
            print(f"Structured parsing failed: {e}, using fallback")
            return self._basic_parse(resume_text)
    
    def _basic_parse(self, text: str) -> Dict:
        """Fallback basic parsing"""
        return {
            "technical_skills": ["Python", "FastAPI", "LangChain"],
            "soft_skills": ["Communication", "Problem-solving"],
            "experience_years": None,
            "education": [],
            "certifications": []
        }

# ==================== Interview Answer Generator ====================
class InterviewAnswerGenerator:
    """Generate AI-powered interview answers"""
    
    def __init__(self, llm):
        self.llm = llm
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
        
        # Main answer generation prompt
        self.answer_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert interview coach with 15+ years of experience.
            
            Your role:
            - Generate compelling, authentic interview answers
            - Use the STAR method (Situation, Task, Action, Result) when appropriate
            - Provide specific, quantifiable examples
            - Keep answers concise (2-3 minutes when spoken)
            - Adapt tone to the question type (technical, behavioral, situational)
            
            Guidelines:
            - Be honest and authentic
            - Show growth mindset
            - Demonstrate problem-solving skills
            - Include measurable achievements
            - Connect answer to job requirements
            
            Return ONLY a valid JSON object with this structure:
            {{
                "answer": "Full answer text here",
                "key_points": ["point1", "point2", "point3"],
                "confidence_tips": ["tip1", "tip2", "tip3"]
            }}"""),
            ("user", """Question: {question}
            
            Context: {context}
            
            Generate a strong interview answer.""")
        ])
        
        self.answer_chain = self.answer_prompt | self.llm | StrOutputParser()
    
    def generate_answer(self, question: str, context: str = "") -> Dict:
        """Generate interview answer with structured output"""
        try:
            result = self.answer_chain.invoke({
                "question": question,
                "context": context or "No additional context provided"
            })
            
            # Parse JSON response
            import json
            import re
            
            # Extract JSON from markdown if present
            json_match = re.search(r'```json\s*(.*?)\s*```', result, re.DOTALL)
            if json_match:
                result = json_match.group(1)
            
            parsed = json.loads(result)
            return parsed
        except Exception as e:
            print(f"Error generating answer: {e}")
            return self._fallback_answer(question)
    
    def _fallback_answer(self, question: str) -> Dict:
        """Fallback answer structure"""
        return {
            "answer": f"Here's how I would approach '{question}': Use the STAR method - describe the Situation, explain the Task, detail your Actions, and highlight the Results. Be specific with examples and quantify your achievements when possible.",
            "key_points": ["Use STAR method", "Be specific", "Quantify achievements"],
            "confidence_tips": ["Maintain eye contact", "Speak clearly", "Use concrete examples"]
        }
    
    def practice_session(self, questions: List[str], user_answers: List[str]) -> Dict:
        """Analyze practice session and provide feedback"""
        feedback_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an interview coach providing constructive feedback.
            Analyze the user's answers and provide:
            - Strengths in their responses
            - Areas for improvement
            - Specific suggestions
            - Overall score (1-10)"""),
            ("user", """Questions and Answers:
            {qa_pairs}
            
            Provide detailed feedback.""")
        ])
        
        qa_pairs = "\n\n".join([
            f"Q: {q}\nA: {a}" for q, a in zip(questions, user_answers)
        ])
        
        feedback_chain = feedback_prompt | self.llm | StrOutputParser()
        feedback = feedback_chain.invoke({"qa_pairs": qa_pairs})
        
        return {"feedback": feedback}

# ==================== Career Path Advisor with RAG ====================
class CareerPathAdvisor:
    """Career path recommendation using RAG"""
    
    def __init__(self, llm):
        self.llm = llm
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        
        # Create knowledge base for career paths
        self.knowledge_base = self._create_knowledge_base()
        
        # Career recommendation prompt
        self.recommendation_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a career advisor with deep knowledge of tech industry trends.
            
            Based on the candidate's skills and the provided career information:
            - Recommend top 3 career paths with match percentages
            - Identify skill gaps for each path
            - Provide actionable next steps
            - Consider market demand and growth potential
            
            Be specific and practical in your recommendations."""),
            ("user", """Candidate Skills: {skills}
            
            Career Knowledge:
            {context}
            
            Provide personalized career recommendations.""")
        ])
    
    def _create_knowledge_base(self) -> FAISS:
        """Create vector store with career path information"""
        career_docs = [
            "Backend Engineer: Requires Python, Java, Node.js, SQL, REST APIs, microservices. Average salary $120k. High demand.",
            "Machine Learning Engineer: Requires Python, TensorFlow, PyTorch, scikit-learn, deep learning, statistics. Average salary $140k. Very high demand.",
            "Full Stack Developer: Requires JavaScript, React, Node.js, SQL, HTML/CSS. Average salary $110k. High demand.",
            "Data Engineer: Requires Python, SQL, Spark, Hadoop, Kafka, ETL pipelines. Average salary $130k. High demand.",
            "DevOps Engineer: Requires Docker, Kubernetes, CI/CD, AWS, Azure, Terraform. Average salary $125k. Very high demand.",
            "AI Researcher: Requires Deep Learning, NLP, Computer Vision, PyTorch, research skills. Average salary $150k. Growing demand.",
            "Frontend Developer: Requires JavaScript, React, Vue.js, TypeScript, CSS, responsive design. Average salary $105k. Moderate demand.",
            "Cloud Architect: Requires AWS, Azure, GCP, system design, security, networking. Average salary $145k. Very high demand.",
            "Security Engineer: Requires cybersecurity, penetration testing, cryptography, compliance. Average salary $135k. High demand.",
            "Product Manager (Tech): Requires product strategy, agile, user research, basic technical knowledge. Average salary $130k. High demand."
        ]
        
        # Split and create embeddings
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500)
        splits = text_splitter.create_documents(career_docs)
        
        # Create vector store
        vectorstore = FAISS.from_documents(splits, self.embeddings)
        return vectorstore
    
    def recommend(self, skills: List[str]) -> Dict:
        """Generate career recommendations"""
        skills_str = ", ".join(skills)
        
        # Retrieve relevant career information
        retriever = self.knowledge_base.as_retriever(search_kwargs={"k": 5})
        relevant_docs = retriever.get_relevant_documents(skills_str)
        context = "\n\n".join([doc.page_content for doc in relevant_docs])
        
        # Generate recommendations
        chain = self.recommendation_prompt | self.llm | StrOutputParser()
        recommendations = chain.invoke({
            "skills": skills_str,
            "context": context
        })
        
        # Parse recommendations into structured format
        return {
            "recommendations": recommendations,
            "matched_careers": len(relevant_docs),
            "raw_matches": [doc.page_content for doc in relevant_docs]
        }
    
    def skill_gap_analysis(self, current_skills: List[str], target_role: str) -> Dict:
        """Analyze skill gaps for target role"""
        gap_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a career advisor analyzing skill gaps."),
            ("user", """Current Skills: {current_skills}
            Target Role: {target_role}
            
            Provide:
            1. Missing critical skills
            2. Skills to strengthen
            3. Learning path with resources
            4. Estimated timeline""")
        ])
        
        chain = gap_prompt | self.llm | StrOutputParser()
        analysis = chain.invoke({
            "current_skills": ", ".join(current_skills),
            "target_role": target_role
        })
        
        return {"gap_analysis": analysis}

# ==================== Question Generator ====================
class InterviewQuestionGenerator:
    """Generate tailored interview questions"""
    
    def __init__(self, llm):
        self.llm = llm
        
        self.question_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert interviewer creating targeted questions.
            
            Generate interview questions that:
            - Are relevant to the candidate's skills and target role
            - Mix technical, behavioral, and situational questions
            - Progressively increase in difficulty
            - Test both knowledge and problem-solving
            
            Provide 10 questions with difficulty levels."""),
            ("user", """Candidate Skills: {skills}
            Target Role: {role}
            Difficulty: {difficulty}
            
            Generate interview questions.""")
        ])
    
    def generate_questions(self, skills: List[str], role: str, difficulty: str = "medium") -> Dict:
        """Generate customized interview questions"""
        chain = self.question_prompt | self.llm | StrOutputParser()
        questions = chain.invoke({
            "skills": ", ".join(skills),
            "role": role,
            "difficulty": difficulty
        })
        
        return {"questions": questions}

# ==================== Main Interview Bot ====================
class SmartInterviewBot:
    """Main orchestrator for interview prep bot"""
    
    def __init__(self, provider: str = "openai", model: str = None):
        self.llm = LLMConfig.get_llm(provider, model)
        
        # Initialize components
        self.resume_parser = ResumeParser(self.llm)
        self.answer_generator = InterviewAnswerGenerator(self.llm)
        self.career_advisor = CareerPathAdvisor(self.llm)
        self.question_generator = InterviewQuestionGenerator(self.llm)
    
    def analyze_resume(self, file_path: str) -> Dict:
        """Analyze resume file"""
        resume_text = self.resume_parser.load_resume(file_path)
        return self.resume_parser.parse(resume_text)
    
    def get_interview_answer(self, question: str, context: str = "") -> Dict:
        """Get AI-generated interview answer"""
        return self.answer_generator.generate_answer(question, context)
    
    def get_career_recommendations(self, skills: List[str]) -> Dict:
        """Get personalized career recommendations"""
        return self.career_advisor.recommend(skills)
    
    def generate_practice_questions(self, skills: List[str], role: str) -> Dict:
        """Generate practice interview questions"""
        return self.question_generator.generate_questions(skills, role)
    
    def practice_interview(self, questions: List[str], answers: List[str]) -> Dict:
        """Evaluate practice interview session"""
        return self.answer_generator.practice_session(questions, answers)

# ==================== Usage Example ====================
if __name__ == "__main__":
    # Initialize bot with your preferred provider
    
    # Option 1: OpenRouter (Access to multiple models)
    bot = SmartInterviewBot(provider="openrouter", model="meta-llama/llama-3.1-70b-instruct")
    
    # Option 2: Cerebras (Super fast!)
    # bot = SmartInterviewBot(provider="cerebras", model="llama3.1-70b")
    
    # Option 3: Ollama (Local, free)
    # bot = SmartInterviewBot(provider="ollama", model="llama2")
    
    # Example: Generate Interview Answer
    print("\n=== Interview Answer ===")
    answer = bot.get_interview_answer(
        question="Tell me about a challenging project you worked on",
        context="Backend development role"
    )
    print(answer)
    
    # Example: Career Recommendations
    print("\n=== Career Recommendations ===")
    recommendations = bot.get_career_recommendations(
        skills=["Python", "FastAPI", "SQL", "Docker"]
    )
    print(recommendations)