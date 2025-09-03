import asyncio
import aiohttp
import json
import re
from typing import Dict, Any, List
from urllib.parse import quote_plus, urlparse
from bs4 import BeautifulSoup
from .base_agent import BaseAgent
from ..models import Resource, ResourceType
from ..config.settings import settings

class WebArticlesAgent(BaseAgent):
    """Agent specialized in finding web articles and blog posts"""
    
    def __init__(self):
        super().__init__(name="WebArticlesAgent", model_name="gpt-3.5-turbo")
        self.search_engines = {
            'google': 'https://www.googleapis.com/customsearch/v1',
            'serper': 'https://google.serper.dev/search'
        }
        
    async def _execute_core_logic(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Find relevant web articles for given subtopics"""
        
        self.validate_input(input_data, ["subtopics"])
        
        subtopics = input_data["subtopics"]
        topic = input_data.get("main_topic", "")
        
        # Find articles for each subtopic
        all_resources = []
        
        for subtopic in subtopics:
            try:
                resources = await self._find_articles_for_subtopic(subtopic, topic)
                all_resources.extend(resources)
            except Exception as e:
                continue
        
        return {
            "resources": [resource.dict() for resource in all_resources],
            "total_found": len(all_resources),
            "subtopics_processed": len(subtopics)
        }
    
    async def _find_articles_for_subtopic(self, subtopic: str, main_topic: str = "") -> List[Resource]:
        """Find web articles for a specific subtopic"""
        
        # Generate search queries
        search_queries = await self._generate_search_queries(subtopic, main_topic)
        
        resources = []
        
        for query in search_queries[:3]:  # Limit to top 3 queries per subtopic
            try:
                # Search using available methods
                search_results = await self._perform_web_search(query)
                
                # Process and filter results
                processed_articles = await self._process_search_results(search_results, subtopic)
                resources.extend(processed_articles)
                
                # Add delay between searches
                await asyncio.sleep(1.0)
                
            except Exception as e:
                continue
        
        # Deduplicate and rank
        unique_resources = self._deduplicate_resources(resources)
        ranked_resources = await self._rank_resources(unique_resources, subtopic)
        
        # Return top 5 resources per subtopic
        return ranked_resources[:5]
    
    async def _generate_search_queries(self, subtopic: str, main_topic: str = "") -> List[str]:
        """Generate effective search queries for finding articles"""
        
        prompt = f"""
        Generate 4-5 effective web search queries for finding high-quality articles about: "{subtopic}"
        {f"in the context of {main_topic}" if main_topic else ""}
        
        Focus on finding:
        1. Educational blog posts
        2. Tutorial articles
        3. Technical documentation
        4. Industry insights
        5. Best practices guides
        
        Prefer sources like:
        - Medium articles
        - Dev.to posts
        - Official documentation
        - Reputable tech blogs
        - Educational websites
        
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
            f"{subtopic} tutorial blog",
            f"learn {subtopic} article",
            f"{subtopic} guide medium",
            f"{subtopic} best practices",
            f"how to {subtopic}"
        ]
        
        if main_topic:
            fallback_queries.append(f"{main_topic} {subtopic} blog")
        
        return fallback_queries
    
    async def _perform_web_search(self, query: str) -> List[Dict[str, Any]]:
        """Perform web search using available search engines"""
        
        # Try different search methods in order of preference
        search_methods = [
            self._search_with_serper,
            self._search_with_duckduckgo,
            self._fallback_search
        ]
        
        for method in search_methods:
            try:
                results = await method(query)
                if results:
                    return results
            except:
                continue
        
        return []
    
    async def _search_with_serper(self, query: str) -> List[Dict[str, Any]]:
        """Search using Serper API (Google Search)"""
        
        if not settings.serper_api_key:
            raise Exception("Serper API key not available")
        
        url = "https://google.serper.dev/search"
        headers = {
            'X-API-KEY': settings.serper_api_key,
            'Content-Type': 'application/json'
        }
        
        payload = {
            'q': query + " site:medium.com OR site:dev.to OR site:blog OR tutorial OR guide",
            'num': 10
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, headers=headers) as response:
                if response.status == 200:
                    data = await response.json()
                    return self._parse_serper_response(data)
                else:
                    raise Exception(f"Serper API error: {response.status}")
    
    async def _search_with_duckduckgo(self, query: str) -> List[Dict[str, Any]]:
        """Search using DuckDuckGo (simplified)"""
        
        # This is a simplified approach - in production, you might use
        # libraries like duckduckgo-search
        
        formatted_query = quote_plus(query + " tutorial blog article guide")
        url = f"https://html.duckduckgo.com/html/?q={formatted_query}"
        
        headers = {
            'User-Agent': settings.user_agent
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.get(url, headers=headers) as response:
                if response.status == 200:
                    html_content = await response.text()
                    return self._parse_duckduckgo_response(html_content)
                else:
                    raise Exception(f"DuckDuckGo search failed: {response.status}")
    
    async def _fallback_search(self, query: str) -> List[Dict[str, Any]]:
        """Fallback search using predefined educational sources"""
        
        # Search specific educational platforms
        platforms = [
            {"name": "Medium", "url": "https://medium.com/search", "query_param": "q"},
            {"name": "Dev.to", "url": "https://dev.to/search", "query_param": "q"},
        ]
        
        results = []
        
        for platform in platforms:
            try:
                platform_results = await self._search_platform(platform, query)
                results.extend(platform_results)
            except:
                continue
        
        return results
    
    async def _search_platform(self, platform: Dict[str, str], query: str) -> List[Dict[str, Any]]:
        """Search a specific platform"""
        
        # This would need platform-specific implementation
        # For now, return mock results
        return [
            {
                'title': f"{query} - {platform['name']} Article",
                'url': f"{platform['url']}?{platform['query_param']}={quote_plus(query)}",
                'description': f"Educational article about {query} from {platform['name']}",
                'source': platform['name']
            }
        ]
    
    def _parse_serper_response(self, data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Parse Serper API response"""
        results = []
        
        for item in data.get('organic', []):
            result = {
                'title': item.get('title', ''),
                'url': item.get('link', ''),
                'description': item.get('snippet', ''),
                'source': self._extract_domain(item.get('link', '')),
                'position': item.get('position', 0)
            }
            results.append(result)
        
        return results
    
    def _parse_duckduckgo_response(self, html_content: str) -> List[Dict[str, Any]]:
        """Parse DuckDuckGo HTML response"""
        results = []
        
        try:
            soup = BeautifulSoup(html_content, 'html.parser')
            
            # Find search result elements
            result_elements = soup.find_all('div', class_='result')
            
            for element in result_elements:
                try:
                    title_element = element.find('a', class_='result__a')
                    snippet_element = element.find('a', class_='result__snippet')
                    
                    if title_element:
                        result = {
                            'title': title_element.get_text(strip=True),
                            'url': title_element.get('href', ''),
                            'description': snippet_element.get_text(strip=True) if snippet_element else '',
                            'source': self._extract_domain(title_element.get('href', ''))
                        }
                        results.append(result)
                except:
                    continue
                    
        except Exception as e:
            pass
        
        return results
    
    async def _process_search_results(self, search_results: List[Dict[str, Any]], subtopic: str) -> List[Resource]:
        """Process search results into Resource objects"""
        resources = []
        
        for result in search_results:
            try:
                # Basic filtering
                if not self._is_educational_content(result['title'], result.get('description', '')):
                    continue
                
                # Check if URL is accessible and educational
                if not await self._validate_url(result['url']):
                    continue
                
                # Assess relevance
                relevance_score = await self._assess_relevance(result, subtopic)
                
                if relevance_score < 0.3:  # Skip low relevance articles
                    continue
                
                # Extract additional metadata if possible
                metadata = await self._extract_metadata(result['url'])
                
                # Create Resource object
                resource = Resource(
                    title=result['title'],
                    url=result['url'],
                    type=ResourceType.ARTICLE,
                    description=result.get('description', ''),
                    author=metadata.get('author', ''),
                    source=result.get('source', ''),
                    rating=relevance_score * 5  # Convert to 1-5 scale
                )
                
                resources.append(resource)
                
            except Exception as e:
                continue
        
        return resources
    
    def _is_educational_content(self, title: str, description: str) -> bool:
        """Check if content appears to be educational"""
        
        educational_indicators = [
            'tutorial', 'guide', 'how to', 'learn', 'beginner', 'introduction',
            'explained', 'basics', 'fundamentals', 'step by step', 'complete',
            'course', 'lesson', 'training', 'documentation', 'reference'
        ]
        
        non_educational_indicators = [
            'news', 'gossip', 'entertainment', 'celebrity', 'sports',
            'politics', 'opinion', 'rant', 'meme', 'funny'
        ]
        
        content = (title + " " + description).lower()
        
        educational_score = sum(1 for indicator in educational_indicators if indicator in content)
        non_educational_score = sum(1 for indicator in non_educational_indicators if indicator in content)
        
        return educational_score > non_educational_score and educational_score > 0
    
    async def _validate_url(self, url: str) -> bool:
        """Validate that URL is accessible and appears to be educational"""
        
        try:
            # Basic URL validation
            parsed_url = urlparse(url)
            if not parsed_url.netloc:
                return False
            
            # Check if domain seems educational
            educational_domains = [
                'medium.com', 'dev.to', 'stackoverflow.com', 'github.com',
                'docs.', 'tutorial', 'guide', 'learn', 'education',
                'academy', 'course', 'university', '.edu'
            ]
            
            domain_lower = parsed_url.netloc.lower()
            is_educational_domain = any(edu_domain in domain_lower for edu_domain in educational_domains)
            
            return is_educational_domain
            
        except:
            return False
    
    async def _assess_relevance(self, result: Dict[str, Any], subtopic: str) -> float:
        """Assess how relevant an article is to the subtopic"""
        
        prompt = f"""
        Rate the relevance of this article to the subtopic "{subtopic}" on a scale of 0-1:
        
        Title: {result['title']}
        Description: {result.get('description', 'No description')}
        Source: {result.get('source', 'Unknown')}
        
        Consider:
        1. Title relevance to subtopic
        2. Description content quality
        3. Source credibility for educational content
        4. Apparent depth and usefulness
        
        Respond with just a decimal number between 0 and 1 (e.g., 0.75)
        """
        
        try:
            response = await self.call_llm(prompt)
            # Extract numeric value from response
            numbers = re.findall(r'0?\.\d+|1\.0|0|1', response.strip())
            if numbers:
                return min(1.0, max(0.0, float(numbers[0])))
        except:
            pass
        
        # Simple fallback relevance calculation
        title_lower = result['title'].lower()
        description_lower = result.get('description', '').lower()
        content = title_lower + " " + description_lower
        
        subtopic_words = subtopic.lower().split()
        relevance = sum(1 for word in subtopic_words if word in content) / len(subtopic_words)
        
        return min(1.0, relevance)
    
    async def _extract_metadata(self, url: str) -> Dict[str, Any]:
        """Extract additional metadata from the article URL"""
        
        metadata = {}
        
        try:
            headers = {'User-Agent': settings.user_agent}
            
            async with aiohttp.ClientSession() as session:
                async with session.get(url, headers=headers, timeout=10) as response:
                    if response.status == 200:
                        html_content = await response.text()
                        soup = BeautifulSoup(html_content, 'html.parser')
                        
                        # Extract author
                        author_selectors = [
                            'meta[name="author"]',
                            '.author',
                            '[rel="author"]',
                            '.byline'
                        ]
                        
                        for selector in author_selectors:
                            author_element = soup.select_one(selector)
                            if author_element:
                                if author_element.name == 'meta':
                                    metadata['author'] = author_element.get('content', '')
                                else:
                                    metadata['author'] = author_element.get_text(strip=True)
                                break
                        
                        # Extract publish date
                        date_selectors = [
                            'meta[property="article:published_time"]',
                            'meta[name="date"]',
                            '.publish-date',
                            '.date'
                        ]
                        
                        for selector in date_selectors:
                            date_element = soup.select_one(selector)
                            if date_element:
                                if date_element.name == 'meta':
                                    metadata['publish_date'] = date_element.get('content', '')
                                else:
                                    metadata['publish_date'] = date_element.get_text(strip=True)
                                break
                        
        except:
            pass
        
        return metadata
    
    def _extract_domain(self, url: str) -> str:
        """Extract domain from URL"""
        try:
            parsed_url = urlparse(url)
            return parsed_url.netloc
        except:
            return 'Unknown'
    
    def _deduplicate_resources(self, resources: List[Resource]) -> List[Resource]:
        """Remove duplicate resources"""
        
        seen_urls = set()
        unique_resources = []
        
        for resource in resources:
            if resource.url not in seen_urls:
                seen_urls.add(resource.url)
                unique_resources.append(resource)
        
        return unique_resources
    
    async def _rank_resources(self, resources: List[Resource], subtopic: str) -> List[Resource]:
        """Rank resources by quality and relevance"""
        
        def ranking_score(resource):
            score = resource.rating or 0
            
            # Boost score for reputable sources
            reputable_sources = [
                'medium.com', 'dev.to', 'stackoverflow.com', 'github.com',
                'mozilla.org', 'w3schools.com', 'freecodecamp.org'
            ]
            
            source_lower = (resource.source or '').lower()
            if any(rep_source in source_lower for rep_source in reputable_sources):
                score += 1.0
            
            return score
        
        # Sort by ranking score
        resources.sort(key=ranking_score, reverse=True)
        
        return resources
