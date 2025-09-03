import json
from typing import Dict, Any, List
from .base_agent import BaseAgent
from ..models import LearningPath, Subtopic, DifficultyLevel, SubtopicNotes

class LearningPlannerAgent(BaseAgent):
    """Agent responsible for creating comprehensive learning plans"""
    
    def __init__(self):
        super().__init__(name="LearningPlannerAgent", model_name="gpt-4")
        
    async def _execute_core_logic(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate a comprehensive learning plan for a given topic"""
        
        self.validate_input(input_data, ["topic"])
        
        topic = input_data["topic"]
        user_level = input_data.get("user_level", "beginner")
        max_subtopics = input_data.get("max_subtopics", 8)
        specific_focus = input_data.get("specific_focus", [])
        
        # Generate learning path structure
        learning_path = await self._create_learning_path(
            topic, user_level, max_subtopics, specific_focus
        )
        
        return {
            "learning_path": learning_path.dict(),
            "subtopics_count": len(learning_path.subtopics),
            "estimated_total_duration": learning_path.total_estimated_duration
        }
    
    async def _create_learning_path(
        self, 
        topic: str, 
        user_level: str, 
        max_subtopics: int,
        specific_focus: List[str]
    ) -> LearningPath:
        """Create a structured learning path"""
        
        # Generate subtopics using LLM
        subtopics_prompt = self._create_subtopics_prompt(topic, user_level, max_subtopics, specific_focus)
        subtopics_response = await self.call_llm(subtopics_prompt)
        
        # Parse subtopics from response
        subtopics_data = self._parse_subtopics_response(subtopics_response)
        
        # Create detailed subtopics
        subtopics = []
        for i, subtopic_data in enumerate(subtopics_data):
            subtopic = await self._create_detailed_subtopic(subtopic_data, i, user_level)
            subtopics.append(subtopic)
        
        # Determine overall difficulty
        overall_difficulty = self._determine_overall_difficulty(topic, user_level)
        
        # Calculate total duration
        total_duration = self._calculate_total_duration(subtopics)
        
        # Generate course description
        description = await self._generate_course_description(topic, subtopics)
        
        return LearningPath(
            topic=topic,
            description=description,
            total_estimated_duration=total_duration,
            overall_difficulty=overall_difficulty,
            subtopics=subtopics
        )
    
    def _create_subtopics_prompt(
        self, 
        topic: str, 
        user_level: str, 
        max_subtopics: int,
        specific_focus: List[str]
    ) -> str:
        """Create prompt for generating subtopics"""
        
        focus_text = ""
        if specific_focus:
            focus_text = f"\\nPay special attention to these areas: {', '.join(specific_focus)}"
        
        return f"""
        You are an expert curriculum designer. Create a comprehensive learning path for the topic: "{topic}"
        
        Target Level: {user_level}
        Maximum Subtopics: {max_subtopics}
        {focus_text}
        
        Generate {max_subtopics} subtopics that:
        1. Progress logically from basic to advanced concepts
        2. Are appropriate for {user_level} level learners
        3. Cover all essential aspects of {topic}
        4. Include both theoretical and practical components
        
        For each subtopic, provide:
        - Title
        - Brief description (2-3 sentences)
        - Learning objectives (3-5 bullet points)
        - Prerequisites (if any)
        - Estimated learning time
        - Difficulty level (beginner/intermediate/advanced)
        
        Format your response as JSON with this structure:
        {{
            "subtopics": [
                {{
                    "title": "Subtopic Title",
                    "description": "Brief description",
                    "learning_objectives": ["Objective 1", "Objective 2", ...],
                    "prerequisites": ["Prerequisite 1", ...],
                    "estimated_duration": "X-Y hours",
                    "difficulty_level": "beginner/intermediate/advanced"
                }},
                ...
            ]
        }}
        """
    
    def _parse_subtopics_response(self, response: str) -> List[Dict[str, Any]]:
        """Parse the LLM response to extract subtopics data"""
        try:
            # Try to extract JSON from the response
            start_idx = response.find('{')
            end_idx = response.rfind('}') + 1
            
            if start_idx != -1 and end_idx != -1:
                json_str = response[start_idx:end_idx]
                data = json.loads(json_str)
                return data.get("subtopics", [])
            else:
                # Fallback parsing if JSON is not properly formatted
                return self._fallback_subtopics_parsing(response)
        except json.JSONDecodeError:
            return self._fallback_subtopics_parsing(response)
    
    def _fallback_subtopics_parsing(self, response: str) -> List[Dict[str, Any]]:
        """Fallback method to parse subtopics if JSON parsing fails"""
        # Simple fallback - create basic structure
        lines = response.split('\\n')
        subtopics = []
        
        for i, line in enumerate(lines):
            if line.strip() and not line.startswith('#'):
                subtopic = {
                    "title": line.strip(),
                    "description": f"Learn about {line.strip()}",
                    "learning_objectives": [f"Understand {line.strip()}", f"Apply {line.strip()} concepts"],
                    "prerequisites": [],
                    "estimated_duration": "2-4 hours",
                    "difficulty_level": "beginner"
                }
                subtopics.append(subtopic)
                
                if len(subtopics) >= 8:  # Limit fallback subtopics
                    break
        
        return subtopics
    
    async def _create_detailed_subtopic(
        self, 
        subtopic_data: Dict[str, Any], 
        order: int,
        user_level: str
    ) -> Subtopic:
        """Create a detailed subtopic with notes"""
        
        # Generate detailed notes for the subtopic
        notes = await self._generate_subtopic_notes(subtopic_data["title"], user_level)
        
        return Subtopic(
            title=subtopic_data["title"],
            description=subtopic_data["description"],
            learning_objectives=subtopic_data.get("learning_objectives", []),
            prerequisites=subtopic_data.get("prerequisites", []),
            estimated_duration=subtopic_data.get("estimated_duration", "2-4 hours"),
            difficulty_level=DifficultyLevel(subtopic_data.get("difficulty_level", "beginner")),
            notes=notes,
            order=order
        )
    
    async def _generate_subtopic_notes(self, subtopic_title: str, user_level: str) -> SubtopicNotes:
        """Generate comprehensive notes for a subtopic"""
        
        notes_prompt = f"""
        Create comprehensive study notes for the subtopic: "{subtopic_title}"
        Target level: {user_level}
        
        Provide:
        1. Key Concepts (5-7 main concepts)
        2. Definitions (important terms and their definitions)
        3. Practical Examples (3-4 real-world examples)
        4. Study Tips (3-4 helpful tips for learning this topic)
        5. Summary (2-3 sentence summary)
        
        Format as JSON:
        {{
            "key_concepts": ["Concept 1", "Concept 2", ...],
            "definitions": {{"Term 1": "Definition 1", "Term 2": "Definition 2", ...}},
            "examples": ["Example 1", "Example 2", ...],
            "tips": ["Tip 1", "Tip 2", ...],
            "summary": "Brief summary..."
        }}
        """
        
        response = await self.call_llm(notes_prompt)
        
        try:
            # Parse JSON response
            start_idx = response.find('{')
            end_idx = response.rfind('}') + 1
            json_str = response[start_idx:end_idx]
            notes_data = json.loads(json_str)
            
            return SubtopicNotes(**notes_data)
        except:
            # Fallback notes
            return SubtopicNotes(
                key_concepts=[f"Key concept of {subtopic_title}"],
                definitions={subtopic_title: f"Definition of {subtopic_title}"},
                examples=[f"Example application of {subtopic_title}"],
                tips=[f"Study tip for {subtopic_title}"],
                summary=f"Summary of {subtopic_title}"
            )
    
    def _determine_overall_difficulty(self, topic: str, user_level: str) -> DifficultyLevel:
        """Determine the overall difficulty level"""
        
        advanced_topics = [
            "machine learning", "artificial intelligence", "quantum computing", 
            "blockchain", "cryptography", "compiler design", "distributed systems"
        ]
        
        intermediate_topics = [
            "web development", "data analysis", "software engineering", 
            "database design", "algorithms", "networking"
        ]
        
        topic_lower = topic.lower()
        
        if any(adv_topic in topic_lower for adv_topic in advanced_topics):
            return DifficultyLevel.ADVANCED
        elif any(int_topic in topic_lower for int_topic in intermediate_topics):
            return DifficultyLevel.INTERMEDIATE
        else:
            return DifficultyLevel(user_level) if user_level in ["beginner", "intermediate", "advanced"] else DifficultyLevel.BEGINNER
    
    def _calculate_total_duration(self, subtopics: List[Subtopic]) -> str:
        """Calculate total estimated duration"""
        total_hours = 0
        
        for subtopic in subtopics:
            # Parse duration like "2-4 hours" 
            duration = subtopic.estimated_duration
            if "hour" in duration:
                try:
                    numbers = [int(s) for s in duration.split() if s.isdigit()]
                    if numbers:
                        total_hours += max(numbers)
                    else:
                        total_hours += 3  # Default
                except:
                    total_hours += 3  # Default
        
        if total_hours == 0:
            total_hours = len(subtopics) * 3  # Fallback
        
        return f"{total_hours}-{total_hours + 10} hours"
    
    async def _generate_course_description(self, topic: str, subtopics: List[Subtopic]) -> str:
        """Generate a comprehensive course description"""
        
        subtopic_titles = [st.title for st in subtopics]
        
        description_prompt = f"""
        Write a comprehensive course description for: "{topic}"
        
        The course covers these subtopics:
        {chr(10).join([f"- {title}" for title in subtopic_titles])}
        
        Create a 3-4 sentence description that:
        1. Explains what students will learn
        2. Mentions the comprehensive coverage
        3. Highlights practical applications
        4. Mentions the structured approach
        
        Keep it professional and engaging.
        """
        
        return await self.call_llm(description_prompt)
