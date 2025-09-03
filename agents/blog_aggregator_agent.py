import asyncio
import json
from typing import Dict, Any, List
from datetime import datetime
from .base_agent import BaseAgent
from ..models import LearningPath, Subtopic, Resource

class BlogAggregatorAgent(BaseAgent):
    """Agent responsible for aggregating all resources and creating comprehensive blog content"""
    
    def __init__(self):
        super().__init__(name="BlogAggregatorAgent", model_name="gpt-4")
        
    async def _execute_core_logic(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create comprehensive blog content from learning path and resources"""
        
        self.validate_input(input_data, ["learning_path", "all_resources"])
        
        learning_path_data = input_data["learning_path"]
        all_resources = input_data["all_resources"]
        
        # Parse learning path
        learning_path = LearningPath(**learning_path_data)
        
        # Organize resources by subtopic
        organized_resources = self._organize_resources_by_subtopic(learning_path, all_resources)
        
        # Generate comprehensive blog content
        blog_content = await self._generate_comprehensive_blog(learning_path, organized_resources)
        
        # Generate resource reference section
        reference_section = self._generate_reference_section(organized_resources)
        
        # Create final blog with references
        final_blog = blog_content + "\n\n" + reference_section
        
        return {
            "blog_content": final_blog,
            "word_count": len(final_blog.split()),
            "resource_count": sum(len(resources) for resources in organized_resources.values()),
            "subtopics_covered": len(organized_resources)
        }
    
    def _organize_resources_by_subtopic(self, learning_path: LearningPath, all_resources: List[Dict]) -> Dict[str, List[Dict]]:
        """Organize resources by their corresponding subtopics"""
        
        organized = {}
        
        # Initialize with subtopics from learning path
        for subtopic in learning_path.subtopics:
            organized[subtopic.title] = []
        
        # Group resources by subtopic based on relevance
        for resource_data in all_resources:
            best_match_subtopic = self._find_best_matching_subtopic(resource_data, learning_path.subtopics)
            if best_match_subtopic:
                organized[best_match_subtopic].append(resource_data)
        
        return organized
    
    def _find_best_matching_subtopic(self, resource: Dict, subtopics: List[Subtopic]) -> str:
        """Find the best matching subtopic for a resource"""
        
        resource_title = resource.get('title', '').lower()
        resource_description = resource.get('description', '').lower()
        resource_content = resource_title + " " + resource_description
        
        best_match = None
        best_score = 0
        
        for subtopic in subtopics:
            subtopic_words = subtopic.title.lower().split()
            
            # Calculate simple word overlap score
            overlap_score = sum(1 for word in subtopic_words if word in resource_content)
            normalized_score = overlap_score / len(subtopic_words) if subtopic_words else 0
            
            if normalized_score > best_score:
                best_score = normalized_score
                best_match = subtopic.title
        
        return best_match if best_score > 0.3 else (subtopics[0].title if subtopics else None)
    
    async def _generate_comprehensive_blog(self, learning_path: LearningPath, organized_resources: Dict[str, List[Dict]]) -> str:
        """Generate comprehensive blog content for the learning path"""
        
        # Generate blog structure
        blog_outline = await self._create_blog_outline(learning_path)
        
        # Generate sections
        sections = []
        
        # Introduction section
        intro_section = await self._generate_introduction_section(learning_path)
        sections.append(intro_section)
        
        # Learning path overview
        overview_section = await self._generate_overview_section(learning_path)
        sections.append(overview_section)
        
        # Subtopic sections
        for subtopic in learning_path.subtopics:
            subtopic_resources = organized_resources.get(subtopic.title, [])
            subtopic_section = await self._generate_subtopic_section(subtopic, subtopic_resources)
            sections.append(subtopic_section)
        
        # Conclusion and next steps
        conclusion_section = await self._generate_conclusion_section(learning_path)
        sections.append(conclusion_section)
        
        # Combine all sections
        full_blog = "\n\n".join(sections)
        
        return full_blog
    
    async def _create_blog_outline(self, learning_path: LearningPath) -> Dict[str, Any]:
        """Create a structured outline for the blog"""
        
        prompt = f"""
        Create a comprehensive blog outline for a learning path about: "{learning_path.topic}"
        
        The learning path includes these subtopics:
        {chr(10).join([f"- {subtopic.title}" for subtopic in learning_path.subtopics])}
        
        Create an outline that includes:
        1. Engaging title
        2. Introduction hook
        3. Learning path overview
        4. Section structure for each subtopic
        5. Conclusion and call-to-action
        
        Make it suitable for both beginners and intermediate learners.
        
        Return as JSON:
        {{
            "title": "Blog Title",
            "meta_description": "SEO meta description",
            "introduction_hook": "Engaging opening paragraph",
            "overview_points": ["point1", "point2", ...],
            "section_structure": {{
                "subtopic_name": {{
                    "section_title": "title",
                    "key_points": ["point1", "point2"],
                    "resource_integration": "how to integrate resources"
                }}
            }},
            "conclusion_cta": "Call to action"
        }}
        """
        
        response = await self.call_llm(prompt)
        
        try:
            start_idx = response.find('{')
            end_idx = response.rfind('}') + 1
            outline_str = response[start_idx:end_idx]
            outline = json.loads(outline_str)
            return outline
        except:
            # Fallback outline
            return {
                "title": f"Complete Guide to Learning {learning_path.topic}",
                "meta_description": f"Comprehensive learning path for {learning_path.topic} with curated resources",
                "introduction_hook": f"Master {learning_path.topic} with this complete guide",
                "overview_points": ["Structured learning path", "Curated resources", "Step-by-step progression"],
                "conclusion_cta": "Start your learning journey today"
            }
    
    async def _generate_introduction_section(self, learning_path: LearningPath) -> str:
        """Generate engaging introduction section"""
        
        prompt = f"""
        Write an engaging introduction for a comprehensive learning guide about: "{learning_path.topic}"
        
        Learning Path Details:
        - Description: {learning_path.description}
        - Difficulty Level: {learning_path.overall_difficulty.value}
        - Estimated Duration: {learning_path.total_estimated_duration}
        - Number of Subtopics: {len(learning_path.subtopics)}
        
        The introduction should:
        1. Hook the reader with why this topic matters
        2. Explain what they'll learn
        3. Mention the comprehensive nature of the guide
        4. Set expectations for the learning journey
        
        Write in a friendly, encouraging tone. Aim for 200-300 words.
        Include a heading.
        """
        
        response = await self.call_llm(prompt)
        return response
    
    async def _generate_overview_section(self, learning_path: LearningPath) -> str:
        """Generate learning path overview section"""
        
        prompt = f"""
        Create a learning path overview section for: "{learning_path.topic}"
        
        Include these subtopics in a logical learning sequence:
        {chr(10).join([f"{i+1}. {subtopic.title} - {subtopic.description}" for i, subtopic in enumerate(learning_path.subtopics)])}
        
        Create an overview that:
        1. Explains the learning progression
        2. Highlights key milestones
        3. Mentions the variety of resources available
        4. Provides time estimates
        
        Format as a structured section with:
        - Clear heading
        - Brief introduction paragraph
        - Numbered list of learning phases
        - Summary paragraph
        
        Keep it motivational and practical.
        """
        
        response = await self.call_llm(prompt)
        return response
    
    async def _generate_subtopic_section(self, subtopic: Subtopic, resources: List[Dict]) -> str:
        """Generate detailed section for each subtopic"""
        
        # Categorize resources by type
        resource_categories = self._categorize_resources(resources)
        
        prompt = f"""
        Create a comprehensive learning section for the subtopic: "{subtopic.title}"
        
        Subtopic Details:
        - Description: {subtopic.description}
        - Learning Objectives: {subtopic.learning_objectives}
        - Prerequisites: {subtopic.prerequisites}
        - Estimated Duration: {subtopic.estimated_duration}
        - Difficulty Level: {subtopic.difficulty_level.value}
        
        Available Resources:
        - YouTube Videos: {len(resource_categories.get('youtube', []))} resources
        - Articles/Blogs: {len(resource_categories.get('article', []))} resources  
        - PDF Documents: {len(resource_categories.get('pdf', []))} resources
        - Research Papers: {len(resource_categories.get('research_paper', []))} resources
        
        Create a section that includes:
        1. Engaging subheading
        2. What you'll learn paragraph
        3. Key concepts overview
        4. Learning approach recommendations
        5. Resource recommendations by type
        6. Practical tips for mastering this subtopic
        7. How to know you've mastered it
        
        Make it actionable and encouraging. Reference the availability of different resource types.
        """
        
        response = await self.call_llm(prompt)
        
        # Add detailed resource listings
        resource_listings = self._generate_resource_listings(resource_categories)
        
        return response + "\n\n" + resource_listings
    
    def _categorize_resources(self, resources: List[Dict]) -> Dict[str, List[Dict]]:
        """Categorize resources by type"""
        
        categories = {
            'youtube': [],
            'article': [],
            'pdf': [],
            'research_paper': [],
            'course': [],
            'book': []
        }
        
        for resource in resources:
            resource_type = resource.get('type', '').lower()
            if resource_type in categories:
                categories[resource_type].append(resource)
        
        return categories
    
    def _generate_resource_listings(self, resource_categories: Dict[str, List[Dict]]) -> str:
        """Generate formatted resource listings"""
        
        listings = []
        
        type_headers = {
            'youtube': "📺 Video Tutorials",
            'article': "📰 Articles & Blog Posts", 
            'pdf': "📄 PDF Documents & Guides",
            'research_paper': "🔬 Research Papers",
            'course': "🎓 Online Courses",
            'book': "📚 Books & eBooks"
        }
        
        for resource_type, resources in resource_categories.items():
            if resources and resource_type in type_headers:
                header = type_headers[resource_type]
                listings.append(f"\n### {header}\n")
                
                for i, resource in enumerate(resources[:5], 1):  # Limit to top 5 per type
                    title = resource.get('title', 'Untitled')
                    author = resource.get('author', '')
                    rating = resource.get('rating', 0)
                    description = resource.get('description', '')[:100] + "..." if len(resource.get('description', '')) > 100 else resource.get('description', '')
                    
                    author_str = f" by {author}" if author else ""
                    rating_str = f" (⭐ {rating:.1f}/5.0)" if rating else ""
                    
                    listing = f"{i}. **{title}**{author_str}{rating_str}\n   {description}"
                    listings.append(listing)
        
        return "\n".join(listings)
    
    async def _generate_conclusion_section(self, learning_path: LearningPath) -> str:
        """Generate conclusion and next steps section"""
        
        prompt = f"""
        Write a conclusion section for the comprehensive learning guide on: "{learning_path.topic}"
        
        The guide covered {len(learning_path.subtopics)} subtopics with multiple resource types.
        Estimated total time: {learning_path.total_estimated_duration}
        
        The conclusion should:
        1. Summarize the learning journey
        2. Reinforce the value of the structured approach
        3. Provide encouragement for getting started
        4. Suggest how to track progress
        5. Mention the importance of consistent practice
        6. Include a motivational call-to-action
        
        Also include:
        - A "Next Steps" subsection with actionable advice
        - A "Additional Tips" subsection for success
        
        Keep it inspiring and practical. End with strong motivation to start learning.
        """
        
        response = await self.call_llm(prompt)
        return response
    
    def _generate_reference_section(self, organized_resources: Dict[str, List[Dict]]) -> str:
        """Generate comprehensive reference section with all resources"""
        
        reference_sections = []
        reference_sections.append("# 📚 Complete Resource Reference\n")
        reference_sections.append("Below is the complete list of all curated resources organized by subtopic:\n")
        
        for subtopic_title, resources in organized_resources.items():
            if resources:
                reference_sections.append(f"\n## {subtopic_title}\n")
                
                # Group by resource type
                resource_categories = self._categorize_resources(resources)
                
                for resource_type, type_resources in resource_categories.items():
                    if type_resources:
                        type_name = resource_type.replace('_', ' ').title()
                        reference_sections.append(f"\n### {type_name}\n")
                        
                        for i, resource in enumerate(type_resources, 1):
                            title = resource.get('title', 'Untitled')
                            url = resource.get('url', '#')
                            author = resource.get('author', '')
                            source = resource.get('source', '')
                            rating = resource.get('rating', 0)
                            
                            # Format reference entry
                            author_info = f" - {author}" if author else ""
                            source_info = f" ({source})" if source else ""
                            rating_info = f" [⭐ {rating:.1f}]" if rating else ""
                            
                            ref_entry = f"{i}. [{title}]({url}){author_info}{source_info}{rating_info}"
                            reference_sections.append(ref_entry)
        
        # Add resource statistics
        total_resources = sum(len(resources) for resources in organized_resources.values())
        reference_sections.append(f"\n---\n**Total Resources: {total_resources}**")
        reference_sections.append(f"**Last Updated: {datetime.now().strftime('%B %d, %Y')}**")
        
        return "\n".join(reference_sections)
    
    async def _enhance_with_meta_information(self, blog_content: str, learning_path: LearningPath) -> str:
        """Add meta information and SEO enhancements"""
        
        # Add table of contents
        toc = self._generate_table_of_contents(blog_content)
        
        # Add meta information at the top
        meta_info = f"""
---
title: "Complete Learning Guide: {learning_path.topic}"
description: "{learning_path.description}"
difficulty: "{learning_path.overall_difficulty.value}"
duration: "{learning_path.total_estimated_duration}"
topics: {len(learning_path.subtopics)}
generated: "{datetime.now().strftime('%Y-%m-%d')}"
---

{toc}

"""
        
        return meta_info + blog_content
    
    def _generate_table_of_contents(self, content: str) -> str:
        """Generate table of contents from blog content"""
        
        lines = content.split('\n')
        toc_entries = []
        
        for line in lines:
            if line.startswith('#'):
                level = len(line) - len(line.lstrip('#'))
                title = line.lstrip('# ').strip()
                if title and level <= 3:  # Only include up to h3
                    indent = "  " * (level - 1)
                    anchor = title.lower().replace(' ', '-').replace('[^a-z0-9-]', '')
                    toc_entries.append(f"{indent}- [{title}](#{anchor})")
        
        if toc_entries:
            return "## Table of Contents\n\n" + "\n".join(toc_entries) + "\n"
        else:
            return ""
