from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any
from datetime import datetime
from enum import Enum

class ResourceType(str, Enum):
    YOUTUBE = "youtube"
    PDF = "pdf"
    ARTICLE = "article"
    RESEARCH_PAPER = "research_paper"
    BOOK = "book"
    COURSE = "course"

class DifficultyLevel(str, Enum):
    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"

class QuestionType(str, Enum):
    MULTIPLE_CHOICE = "multiple_choice"
    TRUE_FALSE = "true_false"
    OPEN_ENDED = "open_ended"

class Resource(BaseModel):
    title: str
    url: str
    type: ResourceType
    description: Optional[str] = None
    author: Optional[str] = None
    duration: Optional[str] = None  # For videos/courses
    pages: Optional[int] = None     # For PDFs/books
    rating: Optional[float] = None
    source: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.now)

class QuizQuestion(BaseModel):
    question: str
    type: QuestionType
    options: Optional[List[str]] = None  # For multiple choice
    correct_answer: Optional[Any] = None
    explanation: Optional[str] = None
    points: int = 1

class SubtopicNotes(BaseModel):
    key_concepts: List[str] = Field(default_factory=list)
    definitions: Dict[str, str] = Field(default_factory=dict)
    examples: List[str] = Field(default_factory=list)
    tips: List[str] = Field(default_factory=list)
    summary: Optional[str] = None

class Subtopic(BaseModel):
    title: str
    description: str
    learning_objectives: List[str] = Field(default_factory=list)
    prerequisites: List[str] = Field(default_factory=list)
    estimated_duration: str = "2-4 hours"
    difficulty_level: DifficultyLevel = DifficultyLevel.BEGINNER
    resources: List[Resource] = Field(default_factory=list)
    notes: Optional[SubtopicNotes] = None
    quiz: List[QuizQuestion] = Field(default_factory=list)
    order: int = 0

class LearningPath(BaseModel):
    topic: str
    description: str
    total_estimated_duration: str
    overall_difficulty: DifficultyLevel
    subtopics: List[Subtopic] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=datetime.now)
    approved: bool = False
    approved_by: Optional[str] = None
    blog_content: Optional[str] = None
    total_resources: int = 0
    
    def calculate_total_resources(self):
        self.total_resources = sum(len(subtopic.resources) for subtopic in self.subtopics)

class AgentTask(BaseModel):
    task_id: str
    agent_name: str
    status: str = "pending"  # pending, in_progress, completed, failed
    input_data: Dict[str, Any]
    output_data: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

class LearningPathRequest(BaseModel):
    topic: str
    user_level: Optional[DifficultyLevel] = DifficultyLevel.BEGINNER
    specific_focus: Optional[List[str]] = None
    max_subtopics: Optional[int] = 8
    include_advanced: bool = False
