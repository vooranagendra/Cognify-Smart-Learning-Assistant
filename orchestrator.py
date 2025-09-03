import asyncio
import uuid
from typing import Dict, Any, List
from datetime import datetime
import logging

from agents.learning_planner_agent import LearningPlannerAgent
from agents.plan_approval_agent import PlanApprovalAgent
from agents.youtube_agent import YouTubeAgent
from agents.web_articles_agent import WebArticlesAgent
from agents.pdf_agent import PDFAgent
from agents.research_papers_agent import ResearchPapersAgent
from agents.blog_aggregator_agent import BlogAggregatorAgent
from models import AgentTask, LearningPathRequest, LearningPath
from config.settings import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LearningPathOrchestrator:
    """Main orchestrator that coordinates all agents to create comprehensive learning paths"""
    
    def __init__(self):
        # Initialize all agents
        self.learning_planner = LearningPlannerAgent()
        self.plan_approver = PlanApprovalAgent()
        self.youtube_agent = YouTubeAgent()
        self.web_articles_agent = WebArticlesAgent()
        self.pdf_agent = PDFAgent()
        self.research_papers_agent = ResearchPapersAgent()
        self.blog_aggregator = BlogAggregatorAgent()
        
        self.task_history = []
        
    async def create_learning_path(self, request: LearningPathRequest) -> Dict[str, Any]:
        """Create a complete learning path with resources and blog content"""
        
        session_id = str(uuid.uuid4())
        logger.info(f"Starting learning path creation for '{request.topic}' (Session: {session_id})")
        
        try:
            # Step 1: Generate initial learning plan
            logger.info("Step 1: Generating learning plan...")
            learning_plan_result = await self._create_learning_plan(request, session_id)
            
            if not learning_plan_result.get("success"):
                return {"success": False, "error": "Failed to create learning plan", "session_id": session_id}
            
            # Step 2: Get plan approval and improvements
            logger.info("Step 2: Reviewing and approving plan...")
            approval_result = await self._review_and_approve_plan(learning_plan_result["learning_path"], session_id)
            
            # Use approved/improved plan
            final_learning_path = approval_result.get("reviewed_learning_path", learning_plan_result["learning_path"])
            
            # Step 3: Find resources in parallel
            logger.info("Step 3: Finding resources across different sources...")
            resource_results = await self._find_all_resources(final_learning_path, session_id)
            
            # Step 4: Aggregate and create blog
            logger.info("Step 4: Creating comprehensive blog content...")
            blog_result = await self._create_comprehensive_blog(final_learning_path, resource_results, session_id)
            
            # Compile final results
            final_result = {
                "success": True,
                "session_id": session_id,
                "learning_path": final_learning_path,
                "approval_details": {
                    "approved": approval_result.get("approved", False),
                    "approval_score": approval_result.get("approval_score", 0),
                    "feedback": approval_result.get("feedback", {}),
                    "improvements": approval_result.get("suggested_improvements", [])
                },
                "resources": {
                    "youtube": resource_results.get("youtube", {}).get("resources", []),
                    "articles": resource_results.get("articles", {}).get("resources", []),
                    "pdfs": resource_results.get("pdfs", {}).get("resources", []),
                    "research_papers": resource_results.get("research_papers", {}).get("resources", []),
                    "total_resources": sum([
                        len(resource_results.get("youtube", {}).get("resources", [])),
                        len(resource_results.get("articles", {}).get("resources", [])),
                        len(resource_results.get("pdfs", {}).get("resources", [])),
                        len(resource_results.get("research_papers", {}).get("resources", []))
                    ])
                },
                "blog": {
                    "content": blog_result.get("blog_content", ""),
                    "word_count": blog_result.get("word_count", 0),
                    "resource_count": blog_result.get("resource_count", 0),
                    "subtopics_covered": blog_result.get("subtopics_covered", 0)
                },
                "execution_time": (datetime.now() - datetime.fromisoformat(learning_plan_result.get("start_time", datetime.now().isoformat()))).total_seconds(),
                "task_summary": self._generate_task_summary(session_id)
            }
            
            logger.info(f"Successfully completed learning path creation for '{request.topic}'")
            return final_result
            
        except Exception as e:
            logger.error(f"Error creating learning path: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "session_id": session_id,
                "task_summary": self._generate_task_summary(session_id)
            }
    
    async def _create_learning_plan(self, request: LearningPathRequest, session_id: str) -> Dict[str, Any]:
        """Create initial learning plan using the Learning Planner Agent"""
        
        task_id = f"plan_{session_id}"
        start_time = datetime.now()
        
        task = AgentTask(
            task_id=task_id,
            agent_name="LearningPlannerAgent",
            input_data={
                "topic": request.topic,
                "user_level": request.user_level.value if request.user_level else "beginner",
                "max_subtopics": request.max_subtopics or settings.max_subtopics,
                "specific_focus": request.specific_focus or []
            }
        )
        
        result = await self.learning_planner.execute_task(task)
        self.task_history.append(result)
        
        if result.status == "completed":
            return {
                "success": True,
                "learning_path": result.output_data["learning_path"],
                "subtopics_count": result.output_data["subtopics_count"],
                "estimated_duration": result.output_data["estimated_total_duration"],
                "start_time": start_time.isoformat()
            }
        else:
            return {
                "success": False,
                "error": result.error_message,
                "start_time": start_time.isoformat()
            }
    
    async def _review_and_approve_plan(self, learning_path_data: Dict, session_id: str) -> Dict[str, Any]:
        """Review and approve the learning plan"""
        
        task_id = f"approval_{session_id}"
        
        task = AgentTask(
            task_id=task_id,
            agent_name="PlanApprovalAgent",
            input_data={"learning_path": learning_path_data}
        )
        
        result = await self.plan_approver.execute_task(task)
        self.task_history.append(result)
        
        if result.status == "completed":
            return result.output_data
        else:
            # Return original plan if approval fails
            return {
                "approved": False,
                "approval_score": 0,
                "feedback": {"error": result.error_message},
                "suggested_improvements": [],
                "reviewed_learning_path": learning_path_data
            }
    
    async def _find_all_resources(self, learning_path_data: Dict, session_id: str) -> Dict[str, Any]:
        """Find resources from all sources in parallel"""
        
        # Extract subtopic titles for resource finding
        subtopic_titles = [subtopic["title"] for subtopic in learning_path_data.get("subtopics", [])]
        main_topic = learning_path_data.get("topic", "")
        
        # Create tasks for all resource agents
        resource_tasks = []
        
        # YouTube Agent Task
        youtube_task = AgentTask(
            task_id=f"youtube_{session_id}",
            agent_name="YouTubeAgent",
            input_data={
                "subtopics": subtopic_titles,
                "main_topic": main_topic
            }
        )
        resource_tasks.append(("youtube", self.youtube_agent.execute_task(youtube_task)))
        
        # Web Articles Agent Task
        articles_task = AgentTask(
            task_id=f"articles_{session_id}",
            agent_name="WebArticlesAgent",
            input_data={
                "subtopics": subtopic_titles,
                "main_topic": main_topic
            }
        )
        resource_tasks.append(("articles", self.web_articles_agent.execute_task(articles_task)))
        
        # PDF Agent Task
        pdf_task = AgentTask(
            task_id=f"pdf_{session_id}",
            agent_name="PDFAgent",
            input_data={
                "subtopics": subtopic_titles,
                "main_topic": main_topic
            }
        )
        resource_tasks.append(("pdfs", self.pdf_agent.execute_task(pdf_task)))
        
        # Research Papers Agent Task
        papers_task = AgentTask(
            task_id=f"papers_{session_id}",
            agent_name="ResearchPapersAgent",
            input_data={
                "subtopics": subtopic_titles,
                "main_topic": main_topic
            }
        )
        resource_tasks.append(("research_papers", self.research_papers_agent.execute_task(papers_task)))
        
        # Execute all resource finding tasks in parallel
        logger.info("Executing resource finding tasks in parallel...")
        results = {}
        
        try:
            # Wait for all tasks to complete
            task_results = await asyncio.gather(*[task[1] for task in resource_tasks], return_exceptions=True)
            
            # Process results
            for i, (resource_type, _) in enumerate(resource_tasks):
                task_result = task_results[i]
                
                if isinstance(task_result, Exception):
                    logger.error(f"Error in {resource_type} agent: {str(task_result)}")
                    results[resource_type] = {"resources": [], "error": str(task_result)}
                elif task_result.status == "completed":
                    results[resource_type] = task_result.output_data
                    self.task_history.append(task_result)
                else:
                    logger.warning(f"{resource_type} agent failed: {task_result.error_message}")
                    results[resource_type] = {"resources": [], "error": task_result.error_message}
                    self.task_history.append(task_result)
                    
        except Exception as e:
            logger.error(f"Error in parallel resource finding: {str(e)}")
            for resource_type, _ in resource_tasks:
                if resource_type not in results:
                    results[resource_type] = {"resources": [], "error": str(e)}
        
        return results
    
    async def _create_comprehensive_blog(self, learning_path_data: Dict, resource_results: Dict, session_id: str) -> Dict[str, Any]:
        """Create comprehensive blog content from learning path and resources"""
        
        # Flatten all resources
        all_resources = []
        for resource_type, result in resource_results.items():
            if "resources" in result:
                all_resources.extend(result["resources"])
        
        task_id = f"blog_{session_id}"
        
        task = AgentTask(
            task_id=task_id,
            agent_name="BlogAggregatorAgent",
            input_data={
                "learning_path": learning_path_data,
                "all_resources": all_resources
            }
        )
        
        result = await self.blog_aggregator.execute_task(task)
        self.task_history.append(result)
        
        if result.status == "completed":
            return result.output_data
        else:
            return {
                "blog_content": "Error generating blog content",
                "word_count": 0,
                "resource_count": 0,
                "subtopics_covered": 0,
                "error": result.error_message
            }
    
    def _generate_task_summary(self, session_id: str) -> Dict[str, Any]:
        """Generate summary of all tasks executed in this session"""
        
        session_tasks = [task for task in self.task_history if session_id in task.task_id]
        
        summary = {
            "total_tasks": len(session_tasks),
            "completed_tasks": len([t for t in session_tasks if t.status == "completed"]),
            "failed_tasks": len([t for t in session_tasks if t.status == "failed"]),
            "agents_used": list(set([t.agent_name for t in session_tasks])),
            "execution_details": []
        }
        
        for task in session_tasks:
            task_detail = {
                "agent": task.agent_name,
                "status": task.status,
                "execution_time": (task.completed_at - task.started_at).total_seconds() if task.completed_at and task.started_at else 0,
                "error": task.error_message if task.error_message else None
            }
            summary["execution_details"].append(task_detail)
        
        return summary
    
    async def get_session_status(self, session_id: str) -> Dict[str, Any]:
        """Get status of a particular session"""
        
        session_tasks = [task for task in self.task_history if session_id in task.task_id]
        
        if not session_tasks:
            return {"error": "Session not found"}
        
        return self._generate_task_summary(session_id)
    
    async def health_check(self) -> Dict[str, Any]:
        """Check health status of all agents"""
        
        health_status = {
            "orchestrator": "healthy",
            "agents": {},
            "timestamp": datetime.now().isoformat()
        }
        
        # Simple health check for each agent
        agents = [
            ("LearningPlannerAgent", self.learning_planner),
            ("PlanApprovalAgent", self.plan_approver),
            ("YouTubeAgent", self.youtube_agent),
            ("WebArticlesAgent", self.web_articles_agent),
            ("PDFAgent", self.pdf_agent),
            ("ResearchPapersAgent", self.research_papers_agent),
            ("BlogAggregatorAgent", self.blog_aggregator)
        ]
        
        for agent_name, agent in agents:
            try:
                # Check if agent can be initialized and has required methods
                if hasattr(agent, '_execute_core_logic') and hasattr(agent, 'execute_task'):
                    health_status["agents"][agent_name] = "healthy"
                else:
                    health_status["agents"][agent_name] = "unhealthy - missing methods"
            except Exception as e:
                health_status["agents"][agent_name] = f"unhealthy - {str(e)}"
        
        return health_status
