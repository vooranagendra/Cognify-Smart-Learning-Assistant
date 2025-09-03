from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from datetime import datetime
import asyncio
import logging
from langchain.llms.base import LLM
from langchain_openai import ChatOpenAI
from langchain_community.llms import Anthropic
from ..models import AgentTask
from ..config.settings import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BaseAgent(ABC):
    def __init__(self, name: str, model_name: str = "gpt-3.5-turbo"):
        self.name = name
        self.model_name = model_name
        self.llm = self._initialize_llm()
        self.max_retries = settings.max_retries
        self.timeout = settings.timeout_seconds
        
    def _initialize_llm(self) -> LLM:
        """Initialize the LLM based on model preference"""
        if "gpt" in self.model_name.lower():
            return ChatOpenAI(
                model_name=self.model_name,
                openai_api_key=settings.openai_api_key,
                temperature=0.1
            )
        elif "claude" in self.model_name.lower():
            return Anthropic(
                anthropic_api_key=settings.anthropic_api_key,
                model=self.model_name
            )
        else:
            # Default to OpenAI
            return ChatOpenAI(
                model_name="gpt-3.5-turbo",
                openai_api_key=settings.openai_api_key,
                temperature=0.1
            )
    
    async def execute_task(self, task: AgentTask) -> AgentTask:
        """Execute a task with error handling and retries"""
        task.started_at = datetime.now()
        task.status = "in_progress"
        
        for attempt in range(self.max_retries):
            try:
                logger.info(f"{self.name} starting task {task.task_id} (attempt {attempt + 1})")
                
                # Execute the main task logic
                result = await asyncio.wait_for(
                    self._execute_core_logic(task.input_data),
                    timeout=self.timeout
                )
                
                task.output_data = result
                task.status = "completed"
                task.completed_at = datetime.now()
                
                logger.info(f"{self.name} completed task {task.task_id}")
                return task
                
            except asyncio.TimeoutError:
                error_msg = f"Task {task.task_id} timed out after {self.timeout} seconds"
                logger.error(error_msg)
                task.error_message = error_msg
                
            except Exception as e:
                error_msg = f"Error in {self.name}: {str(e)}"
                logger.error(error_msg)
                task.error_message = error_msg
                
                if attempt == self.max_retries - 1:
                    task.status = "failed"
                    task.completed_at = datetime.now()
                else:
                    await asyncio.sleep(2 ** attempt)  # Exponential backoff
        
        return task
    
    @abstractmethod
    async def _execute_core_logic(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Core logic that each agent must implement"""
        pass
    
    def create_prompt(self, template: str, **kwargs) -> str:
        """Create a prompt from template with variables"""
        return template.format(**kwargs)
    
    async def call_llm(self, prompt: str) -> str:
        """Make an LLM call with error handling"""
        try:
            if hasattr(self.llm, 'ainvoke'):
                response = await self.llm.ainvoke(prompt)
                return response.content if hasattr(response, 'content') else str(response)
            else:
                # Fallback to sync call
                response = self.llm(prompt)
                return response
        except Exception as e:
            logger.error(f"LLM call failed: {str(e)}")
            raise
    
    def validate_input(self, input_data: Dict[str, Any], required_fields: List[str]) -> bool:
        """Validate that required fields are present in input data"""
        missing_fields = [field for field in required_fields if field not in input_data]
        if missing_fields:
            raise ValueError(f"Missing required fields: {missing_fields}")
        return True
