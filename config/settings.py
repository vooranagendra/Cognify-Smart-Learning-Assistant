import os
from typing import Optional
from pydantic import BaseSettings

class Settings(BaseSettings):
    # API Keys
    openai_api_key: Optional[str] = os.getenv("OPENAI_API_KEY")
    anthropic_api_key: Optional[str] = os.getenv("ANTHROPIC_API_KEY")
    youtube_api_key: Optional[str] = os.getenv("YOUTUBE_API_KEY")
    serper_api_key: Optional[str] = os.getenv("SERPER_API_KEY")  # For Google search
    
    # MCP Server Settings
    mcp_server_host: str = "localhost"
    mcp_server_port: int = 8080
    
    # Agent Settings
    max_retries: int = 3
    timeout_seconds: int = 30
    
    # Database Settings
    vector_db_path: str = "./vector_store"
    
    # Web Scraping Settings
    user_agent: str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    max_concurrent_requests: int = 5
    
    # Learning Path Settings
    max_subtopics: int = 10
    min_resources_per_subtopic: int = 5
    quiz_questions_per_subtopic: int = 5
    
    class Config:
        env_file = ".env"
        case_sensitive = False

settings = Settings()
