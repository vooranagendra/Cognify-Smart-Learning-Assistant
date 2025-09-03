import asyncio
import aiohttp
import json
from typing import Dict, Any, List
from urllib.parse import quote_plus
from youtubesearchpython import VideosSearch
from .base_agent import BaseAgent
from ..models import Resource, ResourceType
from ..config.settings import settings

class YouTubeAgent(BaseAgent):
    """Agent specialized in finding YouTube educational content"""
    
    def __init__(self):
        super().__init__(name="YouTubeAgent", model_name="gpt-3.5-turbo")
        self.api_key = settings.youtube_api_key
        
    async def _execute_core_logic(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Find relevant YouTube videos for given subtopics"""
        
        self.validate_input(input_data, ["subtopics"])
        
        subtopics = input_data["subtopics"]
        topic = input_data.get("main_topic", "")
        
        # Find videos for each subtopic
        all_resources = []
        
        for subtopic in subtopics:
            try:
                resources = await self._find_videos_for_subtopic(subtopic, topic)
                all_resources.extend(resources)
            except Exception as e:
                # Continue with other subtopics if one fails
                continue
        
        return {
            "resources": [resource.dict() for resource in all_resources],
            "total_found": len(all_resources),
            "subtopics_processed": len(subtopics)
        }
    
    async def _find_videos_for_subtopic(self, subtopic: str, main_topic: str = "") -> List[Resource]:
        """Find YouTube videos for a specific subtopic"""
        
        # Generate search queries
        search_queries = await self._generate_search_queries(subtopic, main_topic)
        
        resources = []
        
        for query in search_queries[:3]:  # Limit to top 3 queries per subtopic
            try:
                if self.api_key:
                    videos = await self._search_with_api(query)
                else:
                    videos = await self._search_without_api(query)
                
                # Process and filter videos
                processed_videos = await self._process_videos(videos, subtopic)
                resources.extend(processed_videos)
                
                # Add delay between searches to be respectful
                await asyncio.sleep(0.5)
                
            except Exception as e:
                continue
        
        # Deduplicate and rank
        unique_resources = self._deduplicate_resources(resources)
        ranked_resources = await self._rank_resources(unique_resources, subtopic)
        
        # Return top 5 resources per subtopic
        return ranked_resources[:5]
    
    async def _generate_search_queries(self, subtopic: str, main_topic: str = "") -> List[str]:
        """Generate effective search queries for the subtopic"""
        
        prompt = f"""
        Generate 4-5 effective YouTube search queries for finding educational content about: "{subtopic}"
        {f"in the context of {main_topic}" if main_topic else ""}
        
        Focus on:
        1. Tutorial/learning content
        2. Beginner to intermediate level
        3. Comprehensive explanations
        4. Different perspectives/approaches
        
        Avoid:
        - Too specific technical jargon
        - Very advanced content
        - Entertainment-focused content
        
        Return as a JSON list:
        ["query1", "query2", "query3", "query4", "query5"]
        """
        
        response = await self.call_llm(prompt)
        
        try:
            start_idx = response.find('[')
            end_idx = response.rfind(']') + 1
            queries_str = response[start_idx:end_idx]
            queries = json.loads(queries_str)
            
            if isinstance(queries, list):
                return queries
        except:
            pass
        
        # Fallback queries
        fallback_queries = [
            f"{subtopic} tutorial",
            f"learn {subtopic}",
            f"{subtopic} explained",
            f"{subtopic} course",
            f"{subtopic} guide"
        ]
        
        if main_topic:
            fallback_queries.append(f"{main_topic} {subtopic}")
        
        return fallback_queries
    
    async def _search_with_api(self, query: str) -> List[Dict[str, Any]]:
        """Search using YouTube Data API v3"""
        
        if not self.api_key:
            return await self._search_without_api(query)
        
        url = "https://www.googleapis.com/youtube/v3/search"
        params = {
            'key': self.api_key,
            'q': query,
            'part': 'snippet',
            'type': 'video',
            'maxResults': 10,
            'order': 'relevance',
            'videoDuration': 'medium',  # 4-20 minutes
            'videoDefinition': 'high'
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.get(url, params=params) as response:
                if response.status == 200:
                    data = await response.json()
                    return self._parse_api_response(data)
                else:
                    # Fallback to library search
                    return await self._search_without_api(query)
    
    async def _search_without_api(self, query: str) -> List[Dict[str, Any]]:
        """Search using youtube-search-python library"""
        
        try:
            videosSearch = VideosSearch(query, limit=10)
            results = videosSearch.result()
            
            return self._parse_library_response(results)
        except Exception as e:
            return []
    
    def _parse_api_response(self, data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Parse YouTube API response"""
        videos = []
        
        for item in data.get('items', []):
            video = {
                'title': item['snippet']['title'],
                'url': f"https://www.youtube.com/watch?v={item['id']['videoId']}",
                'channel': item['snippet']['channelTitle'],
                'description': item['snippet']['description'],
                'thumbnail': item['snippet']['thumbnails']['medium']['url'],
                'published': item['snippet']['publishedAt']
            }
            videos.append(video)
        
        return videos
    
    def _parse_library_response(self, results: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Parse youtube-search-python library response"""
        videos = []
        
        for item in results.get('result', []):
            try:
                video = {
                    'title': item.get('title', ''),
                    'url': item.get('link', ''),
                    'channel': item.get('channel', {}).get('name', ''),
                    'description': item.get('descriptionSnippet', [{}])[0].get('text', ''),
                    'thumbnail': item.get('thumbnails', [{}])[0].get('url', ''),
                    'duration': item.get('duration', ''),
                    'views': item.get('viewCount', {}).get('text', ''),
                    'published': item.get('publishedTime', '')
                }
                videos.append(video)
            except (KeyError, IndexError, TypeError):
                continue
        
        return videos
    
    async def _process_videos(self, videos: List[Dict[str, Any]], subtopic: str) -> List[Resource]:
        """Process and convert videos to Resource objects"""
        resources = []
        
        for video in videos:
            try:
                # Basic filtering
                if not self._is_educational_content(video['title'], video.get('description', '')):
                    continue
                
                # Assess relevance to subtopic
                relevance_score = await self._assess_relevance(video, subtopic)
                
                if relevance_score < 0.3:  # Skip low relevance videos
                    continue
                
                # Create Resource object
                resource = Resource(
                    title=video['title'],
                    url=video['url'],
                    type=ResourceType.YOUTUBE,
                    description=video.get('description', ''),
                    author=video.get('channel', ''),
                    duration=video.get('duration', ''),
                    source="YouTube",
                    rating=relevance_score * 5  # Convert to 1-5 scale
                )
                
                resources.append(resource)
                
            except Exception as e:
                continue
        
        return resources
    
    def _is_educational_content(self, title: str, description: str) -> bool:
        """Check if content appears to be educational"""
        
        educational_keywords = [
            'tutorial', 'learn', 'course', 'guide', 'explained', 'introduction',
            'beginner', 'basics', 'fundamentals', 'how to', 'step by step',
            'complete', 'comprehensive', 'masterclass', 'training', 'lesson'
        ]
        
        non_educational_keywords = [
            'reaction', 'funny', 'comedy', 'entertainment', 'music', 'song',
            'movie', 'trailer', 'review', 'unboxing', 'vlog', 'challenge'
        ]
        
        title_lower = title.lower()
        description_lower = description.lower()
        content = title_lower + " " + description_lower
        
        # Check for educational indicators
        educational_score = sum(1 for keyword in educational_keywords if keyword in content)
        non_educational_score = sum(1 for keyword in non_educational_keywords if keyword in content)
        
        return educational_score > non_educational_score
    
    async def _assess_relevance(self, video: Dict[str, Any], subtopic: str) -> float:
        """Assess how relevant a video is to the subtopic"""
        
        prompt = f"""
        Rate the relevance of this YouTube video to the subtopic "{subtopic}" on a scale of 0-1:
        
        Video Title: {video['title']}
        Channel: {video.get('channel', 'Unknown')}
        Description: {video.get('description', 'No description')[:200]}...
        
        Consider:
        1. Title relevance to subtopic
        2. Channel credibility for educational content
        3. Description content quality
        4. Apparent educational value
        
        Respond with just a decimal number between 0 and 1 (e.g., 0.75)
        """
        
        try:
            response = await self.call_llm(prompt)
            # Extract numeric value from response
            import re
            numbers = re.findall(r'0?\.\d+|1\.0|0|1', response.strip())
            if numbers:
                return min(1.0, max(0.0, float(numbers[0])))
        except:
            pass
        
        # Simple fallback relevance calculation
        title_lower = video['title'].lower()
        subtopic_words = subtopic.lower().split()
        
        relevance = sum(1 for word in subtopic_words if word in title_lower) / len(subtopic_words)
        return min(1.0, relevance)
    
    def _deduplicate_resources(self, resources: List[Resource]) -> List[Resource]:
        """Remove duplicate resources based on URL and similar titles"""
        
        seen_urls = set()
        unique_resources = []
        
        for resource in resources:
            if resource.url not in seen_urls:
                seen_urls.add(resource.url)
                unique_resources.append(resource)
        
        return unique_resources
    
    async def _rank_resources(self, resources: List[Resource], subtopic: str) -> List[Resource]:
        """Rank resources by quality and relevance"""
        
        # Simple ranking based on rating and channel quality
        def ranking_score(resource):
            score = resource.rating or 0
            
            # Boost score for known educational channels
            educational_channels = [
                'khan academy', 'coursera', 'edx', 'mit opencourseware',
                'stanford online', 'harvard', 'freecodecamp', 'the coding train',
                'sentdex', 'programming with mosh', 'net ninja', 'traversy media'
            ]
            
            channel_lower = (resource.author or '').lower()
            if any(edu_channel in channel_lower for edu_channel in educational_channels):
                score += 1.0
            
            return score
        
        # Sort by ranking score
        resources.sort(key=ranking_score, reverse=True)
        
        return resources
