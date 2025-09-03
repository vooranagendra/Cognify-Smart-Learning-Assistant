from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import Optional, Dict, Any
import asyncio
import json

from orchestrator import LearningPathOrchestrator
from models import LearningPathRequest, DifficultyLevel
from config.settings import settings

# Initialize FastAPI app
app = FastAPI(
    title="Multi-Agent Learning Path Generator",
    description="A comprehensive learning path generator using specialized AI agents",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize orchestrator
orchestrator = LearningPathOrchestrator()

# Store for ongoing sessions
active_sessions: Dict[str, Dict[str, Any]] = {}

class CreateLearningPathRequest(BaseModel):
    topic: str
    user_level: Optional[DifficultyLevel] = DifficultyLevel.BEGINNER
    specific_focus: Optional[list] = []
    max_subtopics: Optional[int] = 8
    include_advanced: bool = False

class SessionStatusResponse(BaseModel):
    session_id: str
    status: str
    progress: Dict[str, Any]

@app.get("/", response_class=HTMLResponse)
async def home():
    """Home page with API documentation"""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Learning Path Generator</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; background-color: #f5f5f5; }
            .container { max-width: 1000px; margin: 0 auto; background-color: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
            h1 { color: #2c3e50; text-align: center; }
            h2 { color: #34495e; border-bottom: 2px solid #3498db; padding-bottom: 10px; }
            .endpoint { background-color: #ecf0f1; padding: 15px; margin: 10px 0; border-radius: 5px; }
            .method { font-weight: bold; color: #e74c3c; }
            .path { font-family: monospace; background-color: #2c3e50; color: white; padding: 5px 10px; border-radius: 3px; }
            .description { margin-top: 10px; color: #555; }
            .example { background-color: #f8f9fa; border-left: 4px solid #3498db; padding: 15px; margin: 10px 0; }
            .feature { background-color: #e8f5e8; padding: 10px; margin: 5px 0; border-radius: 5px; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🎓 Multi-Agent Learning Path Generator</h1>
            <p style="text-align: center; font-size: 18px; color: #666;">
                Create comprehensive learning paths with curated resources using specialized AI agents
            </p>
            
            <h2>✨ Features</h2>
            <div class="feature">📋 <strong>Learning Plan Creation</strong> - AI-generated structured learning paths</div>
            <div class="feature">✅ <strong>Plan Review & Approval</strong> - Quality assurance for learning content</div>
            <div class="feature">📺 <strong>YouTube Integration</strong> - Curated video tutorials</div>
            <div class="feature">📰 <strong>Web Articles</strong> - Educational blog posts and articles</div>
            <div class="feature">📄 <strong>PDF Resources</strong> - Academic papers and documentation</div>
            <div class="feature">🔬 <strong>Research Papers</strong> - Latest academic research</div>
            <div class="feature">📝 <strong>Blog Generation</strong> - Comprehensive learning guides</div>
            
            <h2>🚀 API Endpoints</h2>
            
            <div class="endpoint">
                <div><span class="method">POST</span> <span class="path">/create-learning-path</span></div>
                <div class="description">
                    Create a comprehensive learning path with resources and blog content
                    <div class="example">
                        <strong>Example Request:</strong><br>
                        <code>
                        {
                          "topic": "Machine Learning",
                          "user_level": "beginner",
                          "specific_focus": ["neural networks", "practical applications"],
                          "max_subtopics": 6,
                          "include_advanced": false
                        }
                        </code>
                    </div>
                </div>
            </div>
            
            <div class="endpoint">
                <div><span class="method">GET</span> <span class="path">/session/{session_id}/status</span></div>
                <div class="description">Get the status and progress of a learning path creation session</div>
            </div>
            
            <div class="endpoint">
                <div><span class="method">GET</span> <span class="path">/health</span></div>
                <div class="description">Check the health status of all agents</div>
            </div>
            
            <div class="endpoint">
                <div><span class="method">GET</span> <span class="path">/docs</span></div>
                <div class="description">Interactive API documentation (Swagger UI)</div>
            </div>
            
            <div class="endpoint">
                <div><span class="method">GET</span> <span class="path">/redoc</span></div>
                <div class="description">Alternative API documentation (ReDoc)</div>
            </div>
            
            <h2>🤖 Multi-Agent Architecture</h2>
            <p>This system uses specialized agents working together:</p>
            <ul>
                <li><strong>Learning Planner Agent</strong> - Creates structured learning paths</li>
                <li><strong>Plan Approval Agent</strong> - Reviews and improves learning plans</li>
                <li><strong>YouTube Agent</strong> - Finds relevant video tutorials</li>
                <li><strong>Web Articles Agent</strong> - Discovers educational articles</li>
                <li><strong>PDF Agent</strong> - Locates academic documents</li>
                <li><strong>Research Papers Agent</strong> - Finds scholarly research</li>
                <li><strong>Blog Aggregator Agent</strong> - Creates comprehensive guides</li>
            </ul>
            
            <h2>🔧 Usage</h2>
            <ol>
                <li>Send a POST request to <code>/create-learning-path</code> with your topic</li>
                <li>The system will return a session ID and comprehensive learning path</li>
                <li>Monitor progress using the session status endpoint</li>
                <li>Receive curated resources and a complete learning guide</li>
            </ol>
            
            <p style="text-align: center; margin-top: 30px;">
                <a href="/docs" style="background-color: #3498db; color: white; padding: 10px 20px; text-decoration: none; border-radius: 5px;">
                    📖 Try the API
                </a>
            </p>
        </div>
    </body>
    </html>
    """

@app.post("/create-learning-path")
async def create_learning_path(request: CreateLearningPathRequest):
    """Create a comprehensive learning path with resources and blog content"""
    
    try:
        # Validate input
        if not request.topic or len(request.topic.strip()) < 3:
            raise HTTPException(status_code=400, detail="Topic must be at least 3 characters long")
        
        if request.max_subtopics and (request.max_subtopics < 3 or request.max_subtopics > 15):
            raise HTTPException(status_code=400, detail="max_subtopics must be between 3 and 15")
        
        # Convert to internal model
        learning_request = LearningPathRequest(
            topic=request.topic.strip(),
            user_level=request.user_level,
            specific_focus=request.specific_focus,
            max_subtopics=request.max_subtopics,
            include_advanced=request.include_advanced
        )
        
        # Create learning path
        result = await orchestrator.create_learning_path(learning_request)
        
        # Store session for tracking
        if "session_id" in result:
            active_sessions[result["session_id"]] = {
                "status": "completed" if result.get("success") else "failed",
                "result": result,
                "created_at": result.get("execution_time", 0)
            }
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.get("/session/{session_id}/status")
async def get_session_status(session_id: str):
    """Get the status of a learning path creation session"""
    
    try:
        # Check if session exists in active sessions
        if session_id in active_sessions:
            return active_sessions[session_id]
        
        # Check with orchestrator for detailed status
        status = await orchestrator.get_session_status(session_id)
        
        if "error" in status:
            raise HTTPException(status_code=404, detail=f"Session {session_id} not found")
        
        return status
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving session status: {str(e)}")

@app.get("/health")
async def health_check():
    """Check the health status of all agents and systems"""
    
    try:
        health_status = await orchestrator.health_check()
        
        # Overall system health
        all_agents_healthy = all(
            status == "healthy" 
            for status in health_status.get("agents", {}).values()
        )
        
        health_status["overall_status"] = "healthy" if all_agents_healthy else "degraded"
        health_status["active_sessions"] = len(active_sessions)
        
        return health_status
        
    except Exception as e:
        return {
            "overall_status": "unhealthy",
            "error": str(e),
            "timestamp": "error"
        }

@app.get("/sessions")
async def get_active_sessions():
    """Get list of all active sessions"""
    
    session_summaries = {}
    
    for session_id, session_data in active_sessions.items():
        session_summaries[session_id] = {
            "status": session_data["status"],
            "created_at": session_data["created_at"],
            "topic": session_data.get("result", {}).get("learning_path", {}).get("topic", "Unknown")
        }
    
    return {
        "active_sessions": len(active_sessions),
        "sessions": session_summaries
    }

@app.delete("/session/{session_id}")
async def delete_session(session_id: str):
    """Delete a session from active sessions"""
    
    if session_id not in active_sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    
    del active_sessions[session_id]
    
    return {"message": f"Session {session_id} deleted successfully"}

@app.get("/agents")
async def get_agents_info():
    """Get information about available agents"""
    
    agents_info = {
        "LearningPlannerAgent": {
            "description": "Creates structured learning paths with subtopics and objectives",
            "capabilities": ["Topic analysis", "Curriculum design", "Learning objectives", "Prerequisites identification"]
        },
        "PlanApprovalAgent": {
            "description": "Reviews and approves learning plans for quality assurance",
            "capabilities": ["Quality assessment", "Content review", "Improvement suggestions", "Approval workflow"]
        },
        "YouTubeAgent": {
            "description": "Finds relevant educational YouTube videos",
            "capabilities": ["Video search", "Content filtering", "Quality assessment", "Educational focus"]
        },
        "WebArticlesAgent": {
            "description": "Discovers educational articles and blog posts",
            "capabilities": ["Web search", "Content curation", "Source validation", "Relevance scoring"]
        },
        "PDFAgent": {
            "description": "Locates academic PDF documents and guides",
            "capabilities": ["Academic search", "Document validation", "University resources", "Research papers"]
        },
        "ResearchPapersAgent": {
            "description": "Finds scholarly research papers from academic databases",
            "capabilities": ["arXiv search", "Academic databases", "Citation analysis", "Research relevance"]
        },
        "BlogAggregatorAgent": {
            "description": "Creates comprehensive blog content from all resources",
            "capabilities": ["Content aggregation", "Blog generation", "Resource organization", "Reference compilation"]
        }
    }
    
    return {
        "total_agents": len(agents_info),
        "agents": agents_info,
        "architecture": "Multi-agent cooperative system"
    }

# Optional: Background task for cleanup
async def cleanup_old_sessions():
    """Clean up old sessions (can be called periodically)"""
    # This could be enhanced to remove sessions older than X hours
    pass

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app", 
        host="0.0.0.0", 
        port=8000, 
        reload=True,
        log_level="info"
    )
