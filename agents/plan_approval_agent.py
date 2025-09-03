import json
from typing import Dict, Any, List, Tuple
from .base_agent import BaseAgent
from ..models import LearningPath, Subtopic

class PlanApprovalAgent(BaseAgent):
    """Agent responsible for reviewing and approving learning plans"""
    
    def __init__(self):
        super().__init__(name="PlanApprovalAgent", model_name="gpt-4")
        
    async def _execute_core_logic(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Review and approve/reject a learning plan"""
        
        self.validate_input(input_data, ["learning_path"])
        
        learning_path_data = input_data["learning_path"]
        learning_path = LearningPath(**learning_path_data)
        
        # Perform comprehensive review
        approval_result = await self._review_learning_path(learning_path)
        
        return {
            "approved": approval_result["approved"],
            "approval_score": approval_result["score"],
            "feedback": approval_result["feedback"],
            "suggested_improvements": approval_result["improvements"],
            "reviewed_learning_path": approval_result["updated_path"].dict() if approval_result["updated_path"] else learning_path.dict()
        }
    
    async def _review_learning_path(self, learning_path: LearningPath) -> Dict[str, Any]:
        """Comprehensive review of the learning path"""
        
        # Check various quality criteria
        structure_score, structure_feedback = await self._evaluate_structure(learning_path)
        content_score, content_feedback = await self._evaluate_content_quality(learning_path)
        progression_score, progression_feedback = await self._evaluate_learning_progression(learning_path)
        completeness_score, completeness_feedback = await self._evaluate_completeness(learning_path)
        
        # Calculate overall score
        overall_score = (structure_score + content_score + progression_score + completeness_score) / 4
        
        # Determine approval
        approved = overall_score >= 7.0  # Threshold for approval
        
        # Compile feedback
        feedback = {
            "structure": structure_feedback,
            "content_quality": content_feedback,
            "learning_progression": progression_feedback,
            "completeness": completeness_feedback,
            "overall_score": overall_score
        }
        
        # Generate improvements if needed
        improvements = []
        if not approved:
            improvements = await self._generate_improvements(learning_path, feedback)
        
        # Create updated path if improvements are suggested
        updated_path = None
        if improvements:
            updated_path = await self._apply_improvements(learning_path, improvements)
        
        return {
            "approved": approved,
            "score": overall_score,
            "feedback": feedback,
            "improvements": improvements,
            "updated_path": updated_path
        }
    
    async def _evaluate_structure(self, learning_path: LearningPath) -> Tuple[float, Dict[str, Any]]:
        """Evaluate the structural quality of the learning path"""
        
        prompt = f"""
        Evaluate the structural quality of this learning path for "{learning_path.topic}":
        
        Number of subtopics: {len(learning_path.subtopics)}
        Subtopic titles: {[st.title for st in learning_path.subtopics]}
        Overall difficulty: {learning_path.overall_difficulty}
        
        Rate the structure on these criteria (1-10 scale):
        1. Logical flow and progression
        2. Appropriate number of subtopics
        3. Clear topic boundaries
        4. Balanced coverage
        
        Respond in JSON format:
        {{
            "scores": {{
                "logical_flow": score,
                "subtopic_count": score,
                "topic_boundaries": score,
                "balanced_coverage": score
            }},
            "average_score": average,
            "strengths": ["strength1", "strength2"],
            "weaknesses": ["weakness1", "weakness2"],
            "suggestions": ["suggestion1", "suggestion2"]
        }}
        """
        
        response = await self.call_llm(prompt)
        evaluation = self._parse_json_response(response)
        
        if evaluation:
            return evaluation.get("average_score", 5.0), evaluation
        else:
            return 5.0, {"error": "Failed to evaluate structure"}
    
    async def _evaluate_content_quality(self, learning_path: LearningPath) -> Tuple[float, Dict[str, Any]]:
        """Evaluate the content quality of subtopics"""
        
        # Sample a few subtopics for detailed review
        sample_subtopics = learning_path.subtopics[:3]  # Review first 3 subtopics
        
        content_evaluations = []
        
        for subtopic in sample_subtopics:
            subtopic_prompt = f"""
            Evaluate the content quality of this subtopic:
            
            Title: {subtopic.title}
            Description: {subtopic.description}
            Learning Objectives: {subtopic.learning_objectives}
            Notes: {subtopic.notes.dict() if subtopic.notes else "None"}
            
            Rate on these criteria (1-10):
            1. Clarity of description
            2. Quality of learning objectives
            3. Depth of content
            4. Practical relevance
            
            Respond in JSON:
            {{
                "scores": {{
                    "clarity": score,
                    "objectives_quality": score,
                    "content_depth": score,
                    "practical_relevance": score
                }},
                "average_score": average,
                "feedback": "specific feedback"
            }}
            """
            
            response = await self.call_llm(subtopic_prompt)
            evaluation = self._parse_json_response(response)
            if evaluation:
                content_evaluations.append(evaluation)
        
        if content_evaluations:
            avg_score = sum(eval["average_score"] for eval in content_evaluations) / len(content_evaluations)
            return avg_score, {"subtopic_evaluations": content_evaluations, "average_score": avg_score}
        else:
            return 5.0, {"error": "Failed to evaluate content quality"}
    
    async def _evaluate_learning_progression(self, learning_path: LearningPath) -> Tuple[float, Dict[str, Any]]:
        """Evaluate the learning progression and difficulty curve"""
        
        subtopic_info = []
        for subtopic in learning_path.subtopics:
            subtopic_info.append({
                "title": subtopic.title,
                "difficulty": subtopic.difficulty_level.value,
                "prerequisites": subtopic.prerequisites,
                "order": subtopic.order
            })
        
        prompt = f"""
        Evaluate the learning progression for "{learning_path.topic}":
        
        Subtopic progression:
        {json.dumps(subtopic_info, indent=2)}
        
        Rate the progression on these criteria (1-10):
        1. Logical prerequisite flow
        2. Appropriate difficulty progression
        3. Smooth learning curve
        4. Prerequisites are met
        
        Respond in JSON:
        {{
            "scores": {{
                "prerequisite_flow": score,
                "difficulty_progression": score,
                "learning_curve": score,
                "prerequisites_met": score
            }},
            "average_score": average,
            "progression_issues": ["issue1", "issue2"],
            "recommendations": ["rec1", "rec2"]
        }}
        """
        
        response = await self.call_llm(prompt)
        evaluation = self._parse_json_response(response)
        
        if evaluation:
            return evaluation.get("average_score", 5.0), evaluation
        else:
            return 5.0, {"error": "Failed to evaluate progression"}
    
    async def _evaluate_completeness(self, learning_path: LearningPath) -> Tuple[float, Dict[str, Any]]:
        """Evaluate completeness of the learning path"""
        
        prompt = f"""
        Evaluate the completeness of this learning path for "{learning_path.topic}":
        
        Topic: {learning_path.topic}
        Number of subtopics: {len(learning_path.subtopics)}
        Subtopics: {[st.title for st in learning_path.subtopics]}
        
        Rate completeness on these criteria (1-10):
        1. Coverage of essential topics
        2. Inclusion of practical applications
        3. Balance of theory and practice
        4. Missing important concepts
        
        Respond in JSON:
        {{
            "scores": {{
                "essential_coverage": score,
                "practical_applications": score,
                "theory_practice_balance": score,
                "missing_concepts": score
            }},
            "average_score": average,
            "missing_topics": ["topic1", "topic2"],
            "coverage_gaps": ["gap1", "gap2"]
        }}
        """
        
        response = await self.call_llm(prompt)
        evaluation = self._parse_json_response(response)
        
        if evaluation:
            return evaluation.get("average_score", 5.0), evaluation
        else:
            return 5.0, {"error": "Failed to evaluate completeness"}
    
    async def _generate_improvements(self, learning_path: LearningPath, feedback: Dict[str, Any]) -> List[str]:
        """Generate specific improvement suggestions"""
        
        prompt = f"""
        Based on this feedback for the learning path "{learning_path.topic}", generate specific improvement suggestions:
        
        Feedback Summary:
        - Structure Score: {feedback.get('structure', {}).get('average_score', 0)}
        - Content Quality Score: {feedback.get('content_quality', {}).get('average_score', 0)}
        - Progression Score: {feedback.get('learning_progression', {}).get('average_score', 0)}
        - Completeness Score: {feedback.get('completeness', {}).get('average_score', 0)}
        - Overall Score: {feedback.get('overall_score', 0)}
        
        Generate 5-8 specific, actionable improvements in JSON format:
        {{
            "improvements": [
                "Specific improvement 1",
                "Specific improvement 2",
                ...
            ]
        }}
        """
        
        response = await self.call_llm(prompt)
        improvements_data = self._parse_json_response(response)
        
        if improvements_data and "improvements" in improvements_data:
            return improvements_data["improvements"]
        else:
            return [
                "Improve subtopic descriptions for better clarity",
                "Add more practical examples and applications",
                "Ensure proper prerequisite flow between subtopics",
                "Balance theoretical and practical content",
                "Add missing essential concepts for complete coverage"
            ]
    
    async def _apply_improvements(self, learning_path: LearningPath, improvements: List[str]) -> LearningPath:
        """Apply improvements to create an updated learning path"""
        
        # This is a simplified version - in practice, you might want to 
        # implement specific improvement application logic
        
        improvement_prompt = f"""
        Apply these improvements to the learning path for "{learning_path.topic}":
        
        Current subtopics: {[st.title for st in learning_path.subtopics]}
        
        Improvements to apply:
        {chr(10).join([f"- {imp}" for imp in improvements])}
        
        Suggest specific changes:
        1. Any subtopics to add/remove/modify
        2. Reordering needed
        3. Content enhancements needed
        
        Respond in JSON:
        {{
            "subtopics_to_add": ["new subtopic 1", ...],
            "subtopics_to_remove": ["subtopic to remove", ...],
            "reorder_suggestions": ["subtopic1", "subtopic2", ...],
            "content_enhancements": {{
                "subtopic_title": "enhancement description"
            }}
        }}
        """
        
        response = await self.call_llm(improvement_prompt)
        changes = self._parse_json_response(response)
        
        # Create a copy of the learning path with improvements applied
        # This is a simplified implementation - you'd want more sophisticated logic
        updated_path = learning_path.copy(deep=True)
        updated_path.approved = False  # Reset approval status
        
        return updated_path
    
    def _parse_json_response(self, response: str) -> Dict[str, Any]:
        """Parse JSON response from LLM"""
        try:
            start_idx = response.find('{')
            end_idx = response.rfind('}') + 1
            
            if start_idx != -1 and end_idx != -1:
                json_str = response[start_idx:end_idx]
                return json.loads(json_str)
        except (json.JSONDecodeError, ValueError):
            pass
        
        return None
