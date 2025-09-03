import asyncio
import aiohttp
import json
import re
from typing import Dict, Any, List
import arxiv
from .base_agent import BaseAgent
from ..models import Resource, ResourceType
from ..config.settings import settings

class ResearchPapersAgent(BaseAgent):
    """Agent specialized in finding relevant research papers"""
    
    def __init__(self):
        super().__init__(name="ResearchPapersAgent", model_name="gpt-3.5-turbo")
        
    async def _execute_core_logic(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Find relevant research papers for given subtopics"""
        
        self.validate_input(input_data, ["subtopics"])
        
        subtopics = input_data["subtopics"]
        topic = input_data.get("main_topic", "")
        
        # Find research papers for each subtopic
        all_resources = []
        
        for subtopic in subtopics:
            try:
                resources = await self._find_papers_for_subtopic(subtopic, topic)
                all_resources.extend(resources)
            except Exception as e:
                continue
        
        return {
            "resources": [resource.dict() for resource in all_resources],
            "total_found": len(all_resources),
            "subtopics_processed": len(subtopics)
        }
    
    async def _find_papers_for_subtopic(self, subtopic: str, main_topic: str = "") -> List[Resource]:
        """Find research papers for a specific subtopic"""
        
        # Generate research queries
        search_queries = await self._generate_research_queries(subtopic, main_topic)
        
        resources = []
        
        # Search different academic sources
        search_methods = [
            self._search_arxiv,
            self._search_semantic_scholar,
            self._search_google_scholar,
            self._search_academic_apis
        ]
        
        for query in search_queries[:2]:  # Limit to top 2 queries per subtopic
            for method in search_methods:
                try:
                    papers = await method(query)
                    processed_papers = await self._process_papers(papers, subtopic)
                    resources.extend(processed_papers)
                    
                    # Add delay between searches
                    await asyncio.sleep(1.0)
                    
                except Exception as e:
                    continue
        
        # Deduplicate and rank
        unique_resources = self._deduplicate_resources(resources)
        ranked_resources = await self._rank_resources(unique_resources, subtopic)
        
        # Return top 3 papers per subtopic
        return ranked_resources[:3]
    
    async def _generate_research_queries(self, subtopic: str, main_topic: str = "") -> List[str]:
        """Generate research-focused search queries"""
        
        prompt = f"""
        Generate 3-4 academic research queries for finding scholarly papers about: "{subtopic}"
        {f"in the context of {main_topic}" if main_topic else ""}
        
        Focus on:
        1. Recent research developments
        2. Methodologies and techniques
        3. Applications and case studies
        4. Theoretical foundations
        
        Make queries suitable for academic databases like:
        - arXiv
        - Google Scholar
        - Semantic Scholar
        - IEEE Xplore
        - ACM Digital Library
        
        Use academic terminology and focus on research aspects.
        
        Return as a JSON list:
        ["query1", "query2", "query3", "query4"]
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
        
        # Fallback research queries
        fallback_queries = [
            f"{subtopic} research methodology",
            f"{subtopic} applications survey",
            f"{subtopic} algorithms techniques"
        ]
        
        if main_topic:
            fallback_queries.append(f"{main_topic} {subtopic} analysis")
        
        return fallback_queries
    
    async def _search_arxiv(self, query: str) -> List[Dict[str, Any]]:
        """Search arXiv for research papers"""
        
        try:
            # Use arxiv library for searching
            search = arxiv.Search(
                query=query,
                max_results=10,
                sort_by=arxiv.SortCriterion.Relevance
            )
            
            papers = []
            for result in search.results():
                paper = {
                    'title': result.title,
                    'authors': [author.name for author in result.authors],
                    'abstract': result.summary,
                    'url': result.entry_id,
                    'pdf_url': result.pdf_url,
                    'published': result.published.isoformat() if result.published else None,
                    'categories': result.categories,
                    'source': 'arXiv',
                    'paper_type': 'preprint'
                }
                papers.append(paper)
            
            return papers
            
        except Exception as e:
            return []
    
    async def _search_semantic_scholar(self, query: str) -> List[Dict[str, Any]]:
        """Search Semantic Scholar API"""
        
        try:
            url = "https://api.semanticscholar.org/graph/v1/paper/search"
            params = {
                'query': query,
                'limit': 10,
                'fields': 'title,authors,abstract,url,venue,year,citationCount,publicationTypes'
            }
            
            headers = {
                'User-Agent': settings.user_agent
            }
            
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params, headers=headers) as response:
                    if response.status == 200:
                        data = await response.json()
                        return self._parse_semantic_scholar_response(data)
                    
        except Exception as e:
            pass
        
        return []
    
    def _parse_semantic_scholar_response(self, data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Parse Semantic Scholar API response"""
        
        papers = []
        
        for item in data.get('data', []):
            try:
                paper = {
                    'title': item.get('title', ''),
                    'authors': [author.get('name', '') for author in item.get('authors', [])],
                    'abstract': item.get('abstract', ''),
                    'url': item.get('url', ''),
                    'venue': item.get('venue', ''),
                    'year': item.get('year'),
                    'citation_count': item.get('citationCount', 0),
                    'publication_types': item.get('publicationTypes', []),
                    'source': 'Semantic Scholar',
                    'paper_type': 'peer_reviewed'
                }
                papers.append(paper)
            except:
                continue
        
        return papers
    
    async def _search_google_scholar(self, query: str) -> List[Dict[str, Any]]:
        """Search Google Scholar (simplified - would need proper API or scraping)"""
        
        # Note: Google Scholar doesn't have a public API
        # This is a placeholder for potential implementation
        # You might use libraries like scholarly or implement scraping
        
        # Mock implementation
        return [
            {
                'title': f"Research on {query}",
                'authors': ["Dr. Research", "Prof. Academic"],
                'abstract': f"This paper investigates {query} and its applications...",
                'url': f"https://scholar.google.com/search?q={query.replace(' ', '+')}",
                'venue': "Academic Journal",
                'year': 2023,
                'citation_count': 15,
                'source': 'Google Scholar',
                'paper_type': 'peer_reviewed'
            }
        ]
    
    async def _search_academic_apis(self, query: str) -> List[Dict[str, Any]]:
        """Search other academic APIs (IEEE, ACM, etc.)"""
        
        papers = []
        
        # Search multiple academic sources
        academic_sources = [
            self._search_ieee_xplore,
            self._search_acm_digital_library,
            self._search_pubmed  # For medical/bio topics
        ]
        
        for source_method in academic_sources:
            try:
                source_papers = await source_method(query)
                papers.extend(source_papers)
            except:
                continue
        
        return papers
    
    async def _search_ieee_xplore(self, query: str) -> List[Dict[str, Any]]:
        """Search IEEE Xplore (mock implementation)"""
        
        # Mock implementation - would need IEEE API key and proper implementation
        return [
            {
                'title': f"IEEE Research: {query}",
                'authors': ["IEEE Author"],
                'abstract': f"Technical paper on {query} from IEEE...",
                'url': f"https://ieeexplore.ieee.org/search?q={query.replace(' ', '+')}",
                'venue': "IEEE Conference/Journal",
                'year': 2023,
                'source': 'IEEE Xplore',
                'paper_type': 'peer_reviewed'
            }
        ]
    
    async def _search_acm_digital_library(self, query: str) -> List[Dict[str, Any]]:
        """Search ACM Digital Library (mock implementation)"""
        
        # Mock implementation - would need ACM API access
        return [
            {
                'title': f"ACM Research: {query}",
                'authors': ["ACM Researcher"],
                'abstract': f"Computer science research on {query}...",
                'url': f"https://dl.acm.org/action/doSearch?q={query.replace(' ', '+')}",
                'venue': "ACM Conference/Journal",
                'year': 2023,
                'source': 'ACM Digital Library',
                'paper_type': 'peer_reviewed'
            }
        ]
    
    async def _search_pubmed(self, query: str) -> List[Dict[str, Any]]:
        """Search PubMed for medical/biological research (if applicable)"""
        
        # Only search PubMed for relevant topics
        bio_keywords = ['biology', 'medical', 'health', 'medicine', 'bioinformatics', 'genomics']
        
        if not any(keyword in query.lower() for keyword in bio_keywords):
            return []
        
        try:
            # Mock implementation - would use NCBI E-utilities API
            return [
                {
                    'title': f"Biomedical Research: {query}",
                    'authors': ["Medical Researcher"],
                    'abstract': f"Medical research on {query}...",
                    'url': f"https://pubmed.ncbi.nlm.nih.gov/?term={query.replace(' ', '+')}",
                    'venue': "Medical Journal",
                    'year': 2023,
                    'source': 'PubMed',
                    'paper_type': 'peer_reviewed'
                }
            ]
        except:
            return []
    
    async def _process_papers(self, papers: List[Dict[str, Any]], subtopic: str) -> List[Resource]:
        """Process research papers into Resource objects"""
        
        resources = []
        
        for paper in papers:
            try:
                # Assess relevance
                relevance_score = await self._assess_paper_relevance(paper, subtopic)
                
                if relevance_score < 0.4:  # Higher threshold for research papers
                    continue
                
                # Extract citation information
                citation_info = self._generate_citation(paper)
                
                # Create Resource object
                resource = Resource(
                    title=paper['title'],
                    url=paper.get('url', paper.get('pdf_url', '')),
                    type=ResourceType.RESEARCH_PAPER,
                    description=paper.get('abstract', '')[:300] + "..." if len(paper.get('abstract', '')) > 300 else paper.get('abstract', ''),
                    author=", ".join(paper.get('authors', [])[:3]),  # Limit to first 3 authors
                    source=paper.get('source', ''),
                    rating=relevance_score * 5  # Convert to 1-5 scale
                )
                
                resources.append(resource)
                
            except Exception as e:
                continue
        
        return resources
    
    async def _assess_paper_relevance(self, paper: Dict[str, Any], subtopic: str) -> float:
        """Assess how relevant a research paper is to the subtopic"""
        
        prompt = f"""
        Rate the relevance of this research paper to the subtopic "{subtopic}" on a scale of 0-1:
        
        Title: {paper['title']}
        Authors: {', '.join(paper.get('authors', [])[:3])}
        Abstract: {paper.get('abstract', 'No abstract')[:200]}...
        Venue: {paper.get('venue', 'Unknown')}
        Source: {paper.get('source', 'Unknown')}
        Citation Count: {paper.get('citation_count', 'Unknown')}
        
        Consider:
        1. Title and abstract relevance to subtopic
        2. Academic credibility (venue, citation count)
        3. Research quality and novelty
        4. Applicability to learning the subtopic
        
        High-citation papers and those from reputable venues should get higher scores.
        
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
        title_lower = paper['title'].lower()
        abstract_lower = paper.get('abstract', '').lower()
        content = title_lower + " " + abstract_lower
        
        subtopic_words = subtopic.lower().split()
        relevance = sum(1 for word in subtopic_words if word in content) / len(subtopic_words)
        
        # Boost based on citation count
        citation_count = paper.get('citation_count', 0)
        if citation_count > 100:
            relevance *= 1.3
        elif citation_count > 50:
            relevance *= 1.2
        elif citation_count > 10:
            relevance *= 1.1
        
        # Boost based on source reputation
        reputable_sources = ['nature', 'science', 'ieee', 'acm', 'springer']
        source_lower = paper.get('source', '').lower()
        venue_lower = paper.get('venue', '').lower()
        
        if any(rep in source_lower or rep in venue_lower for rep in reputable_sources):
            relevance *= 1.2
        
        return min(1.0, relevance)
    
    def _generate_citation(self, paper: Dict[str, Any]) -> str:
        """Generate a citation string for the paper"""
        
        authors = paper.get('authors', [])
        if len(authors) > 3:
            author_str = f"{authors[0]} et al."
        else:
            author_str = ", ".join(authors)
        
        title = paper.get('title', 'Unknown Title')
        venue = paper.get('venue', 'Unknown Venue')
        year = paper.get('year', 'Unknown Year')
        
        citation = f"{author_str} ({year}). {title}. {venue}."
        
        return citation
    
    def _deduplicate_resources(self, resources: List[Resource]) -> List[Resource]:
        """Remove duplicate resources based on title similarity"""
        
        unique_resources = []
        seen_titles = set()
        
        for resource in resources:
            # Normalize title for comparison
            normalized_title = resource.title.lower().strip()
            
            # Check for similar titles (basic similarity check)
            is_duplicate = False
            for seen_title in seen_titles:
                if self._titles_are_similar(normalized_title, seen_title):
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                seen_titles.add(normalized_title)
                unique_resources.append(resource)
        
        return unique_resources
    
    def _titles_are_similar(self, title1: str, title2: str) -> bool:
        """Check if two titles are similar (basic implementation)"""
        
        # Simple similarity check based on word overlap
        words1 = set(title1.split())
        words2 = set(title2.split())
        
        # If titles share more than 70% of words, consider them similar
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        if len(union) == 0:
            return False
        
        similarity = len(intersection) / len(union)
        return similarity > 0.7
    
    async def _rank_resources(self, resources: List[Resource], subtopic: str) -> List[Resource]:
        """Rank research papers by quality and relevance"""
        
        def ranking_score(resource):
            score = resource.rating or 0
            
            # Boost score for reputable sources
            reputable_sources = [
                'arxiv', 'ieee', 'acm', 'springer', 'nature', 'science',
                'semantic scholar', 'pubmed'
            ]
            
            source_lower = (resource.source or '').lower()
            if any(rep_source in source_lower for rep_source in reputable_sources):
                score += 1.0
            
            # Boost score based on author count (collaborative research)
            if resource.author and ',' in resource.author:
                score += 0.3
            
            # Boost score for recent papers (if we had date info)
            # This would require extracting publication dates
            
            return score
        
        # Sort by ranking score
        resources.sort(key=ranking_score, reverse=True)
        
        return resources
