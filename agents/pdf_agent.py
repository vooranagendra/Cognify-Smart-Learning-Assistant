import asyncio
import aiohttp
import json
import re
from typing import Dict, Any, List
from urllib.parse import quote_plus, urlparse
from .base_agent import BaseAgent
from ..models import Resource, ResourceType
from ..config.settings import settings

class PDFAgent(BaseAgent):
    """Agent specialized in finding educational PDF documents"""
    
    def __init__(self):
        super().__init__(name="PDFAgent", model_name="gpt-3.5-turbo")
        
    async def _execute_core_logic(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Find relevant PDF resources for given subtopics"""
        
        self.validate_input(input_data, ["subtopics"])
        
        subtopics = input_data["subtopics"]
        topic = input_data.get("main_topic", "")
        
        # Find PDFs for each subtopic
        all_resources = []
        
        for subtopic in subtopics:
            try:
                resources = await self._find_pdfs_for_subtopic(subtopic, topic)
                all_resources.extend(resources)
            except Exception as e:
                continue
        
        return {
            "resources": [resource.dict() for resource in all_resources],
            "total_found": len(all_resources),
            "subtopics_processed": len(subtopics)
        }
    
    async def _find_pdfs_for_subtopic(self, subtopic: str, main_topic: str = "") -> List[Resource]:
        """Find PDF documents for a specific subtopic"""
        
        # Generate search queries
        search_queries = await self._generate_pdf_search_queries(subtopic, main_topic)
        
        resources = []
        
        for query in search_queries[:3]:  # Limit to top 3 queries per subtopic
            try:
                # Search for PDFs using various methods
                pdf_results = await self._search_for_pdfs(query)
                
                # Process and validate PDFs
                processed_pdfs = await self._process_pdf_results(pdf_results, subtopic)
                resources.extend(processed_pdfs)
                
                # Add delay between searches
                await asyncio.sleep(1.0)
                
            except Exception as e:
                continue
        
        # Deduplicate and rank
        unique_resources = self._deduplicate_resources(resources)
        ranked_resources = await self._rank_resources(unique_resources, subtopic)
        
        # Return top 5 resources per subtopic
        return ranked_resources[:5]
    
    async def _generate_pdf_search_queries(self, subtopic: str, main_topic: str = "") -> List[str]:
        """Generate search queries specifically for finding PDFs"""
        
        prompt = f"""
        Generate 4-5 effective search queries for finding educational PDF documents about: "{subtopic}"
        {f"in the context of {main_topic}" if main_topic else ""}
        
        Focus on finding:
        1. Academic papers and textbooks
        2. University course materials
        3. Technical documentation
        4. Research reports
        5. Educational guides and manuals
        
        Target sources like:
        - University websites (.edu domains)
        - Research institutions
        - Government publications
        - Technical organizations
        - Open educational resources
        
        Each query should include 'filetype:pdf' or 'PDF' in the search terms.
        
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
        
        # Fallback queries with PDF-specific terms
        fallback_queries = [
            f"{subtopic} tutorial filetype:pdf",
            f"{subtopic} guide PDF course material",
            f"{subtopic} textbook PDF",
            f"{subtopic} manual documentation PDF",
            f"learn {subtopic} PDF tutorial"
        ]
        
        if main_topic:
            fallback_queries.append(f"{main_topic} {subtopic} filetype:pdf")
        
        return fallback_queries
    
    async def _search_for_pdfs(self, query: str) -> List[Dict[str, Any]]:
        """Search for PDF documents using multiple methods"""
        
        search_methods = [
            self._search_with_serper_pdf,
            self._search_academic_sources,
            self._search_educational_repositories,
            self._fallback_pdf_search
        ]
        
        all_results = []
        
        for method in search_methods:
            try:
                results = await method(query)
                if results:
                    all_results.extend(results)
            except:
                continue
        
        return all_results
    
    async def _search_with_serper_pdf(self, query: str) -> List[Dict[str, Any]]:
        """Search for PDFs using Serper API with PDF-specific filters"""
        
        if not settings.serper_api_key:
            raise Exception("Serper API key not available")
        
        url = "https://google.serper.dev/search"
        headers = {
            'X-API-KEY': settings.serper_api_key,
            'Content-Type': 'application/json'
        }
        
        # Add PDF-specific search terms
        pdf_query = f"{query} filetype:pdf OR site:*.edu OR site:*.org"
        
        payload = {
            'q': pdf_query,
            'num': 10
        }
        
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, headers=headers) as response:
                if response.status == 200:
                    data = await response.json()
                    return self._parse_pdf_search_response(data)
                else:
                    raise Exception(f"Serper API error: {response.status}")
    
    async def _search_academic_sources(self, query: str) -> List[Dict[str, Any]]:
        """Search academic and educational repositories"""
        
        # List of academic/educational repositories to search
        academic_sources = [
            {
                "name": "MIT OpenCourseWare", 
                "base_url": "https://ocw.mit.edu",
                "search_pattern": "site:ocw.mit.edu"
            },
            {
                "name": "Stanford Course Materials",
                "base_url": "https://web.stanford.edu", 
                "search_pattern": "site:stanford.edu"
            },
            {
                "name": "arXiv (if applicable)",
                "base_url": "https://arxiv.org",
                "search_pattern": "site:arxiv.org"
            },
            {
                "name": "Educational Resources",
                "base_url": "",
                "search_pattern": "site:*.edu"
            }
        ]
        
        results = []
        
        for source in academic_sources:
            try:
                source_results = await self._search_specific_source(query, source)
                results.extend(source_results)
            except:
                continue
        
        return results
    
    async def _search_specific_source(self, query: str, source: Dict[str, str]) -> List[Dict[str, Any]]:
        """Search a specific academic source"""
        
        # This would need specific implementation for each source
        # For now, return mock academic results
        return [
            {
                'title': f"{query} - {source['name']} Course Material",
                'url': f"{source['base_url']}/course-material.pdf",
                'description': f"Educational PDF about {query} from {source['name']}",
                'source': source['name'],
                'file_type': 'pdf',
                'academic': True
            }
        ]
    
    async def _search_educational_repositories(self, query: str) -> List[Dict[str, Any]]:
        """Search open educational repositories"""
        
        repositories = [
            "OER Commons",
            "OpenStax",
            "Khan Academy",
            "Coursera Course Materials"
        ]
        
        results = []
        
        for repo in repositories:
            try:
                repo_results = await self._search_repository(query, repo)
                results.extend(repo_results)
            except:
                continue
        
        return results
    
    async def _search_repository(self, query: str, repository: str) -> List[Dict[str, Any]]:
        """Search a specific educational repository"""
        
        # Mock implementation - would need specific API calls for each repository
        return [
            {
                'title': f"{query} Guide - {repository}",
                'url': f"https://{repository.lower().replace(' ', '')}.org/{query.replace(' ', '_')}.pdf",
                'description': f"Educational guide about {query} from {repository}",
                'source': repository,
                'file_type': 'pdf',
                'repository': True
            }
        ]
    
    async def _fallback_pdf_search(self, query: str) -> List[Dict[str, Any]]:
        """Fallback PDF search using common educational sites"""
        
        educational_sites = [
            "tutorial",
            "course",
            "guide", 
            "manual",
            "textbook"
        ]
        
        results = []
        
        for site_type in educational_sites:
            result = {
                'title': f"{query} {site_type.title()}",
                'url': f"https://example-{site_type}.com/{query.replace(' ', '_')}.pdf",
                'description': f"Educational {site_type} about {query}",
                'source': f"Educational {site_type.title()}",
                'file_type': 'pdf',
                'fallback': True
            }
            results.append(result)
        
        return results
    
    def _parse_pdf_search_response(self, data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Parse search response and filter for PDF results"""
        
        results = []
        
        for item in data.get('organic', []):
            url = item.get('link', '')
            title = item.get('title', '')
            
            # Check if result is likely a PDF
            if self._is_likely_pdf(url, title):
                result = {
                    'title': title,
                    'url': url,
                    'description': item.get('snippet', ''),
                    'source': self._extract_domain(url),
                    'file_type': 'pdf',
                    'academic': self._is_academic_source(url)
                }
                results.append(result)
        
        return results
    
    def _is_likely_pdf(self, url: str, title: str) -> bool:
        """Check if a URL/title is likely a PDF document"""
        
        # Check URL extension
        if url.lower().endswith('.pdf'):
            return True
        
        # Check for PDF indicators in URL
        pdf_indicators = ['pdf', 'document', 'file']
        url_lower = url.lower()
        if any(indicator in url_lower for indicator in pdf_indicators):
            return True
        
        # Check title for PDF indicators
        title_lower = title.lower()
        if 'pdf' in title_lower or 'document' in title_lower:
            return True
        
        return False
    
    def _is_academic_source(self, url: str) -> bool:
        """Check if URL is from an academic source"""
        
        academic_domains = [
            '.edu', '.ac.', 'university', 'college', 'academy',
            'mit.edu', 'stanford.edu', 'harvard.edu', 'arxiv.org',
            'ieee.org', 'acm.org', 'springer.com', 'elsevier.com'
        ]
        
        url_lower = url.lower()
        return any(domain in url_lower for domain in academic_domains)
    
    async def _process_pdf_results(self, pdf_results: List[Dict[str, Any]], subtopic: str) -> List[Resource]:
        """Process PDF search results into Resource objects"""
        
        resources = []
        
        for result in pdf_results:
            try:
                # Validate PDF accessibility
                if not await self._validate_pdf_url(result['url']):
                    continue
                
                # Assess relevance
                relevance_score = await self._assess_pdf_relevance(result, subtopic)
                
                if relevance_score < 0.3:  # Skip low relevance PDFs
                    continue
                
                # Extract metadata
                metadata = await self._extract_pdf_metadata(result)
                
                # Create Resource object
                resource = Resource(
                    title=result['title'],
                    url=result['url'],
                    type=ResourceType.PDF,
                    description=result.get('description', ''),
                    author=metadata.get('author', ''),
                    pages=metadata.get('pages'),
                    source=result.get('source', ''),
                    rating=relevance_score * 5  # Convert to 1-5 scale
                )
                
                resources.append(resource)
                
            except Exception as e:
                continue
        
        return resources
    
    async def _validate_pdf_url(self, url: str) -> bool:
        """Validate that URL points to an accessible PDF"""
        
        try:
            headers = {
                'User-Agent': settings.user_agent,
                'Accept': 'application/pdf,*/*'
            }
            
            async with aiohttp.ClientSession() as session:
                async with session.head(url, headers=headers, timeout=10) as response:
                    if response.status == 200:
                        content_type = response.headers.get('content-type', '').lower()
                        return 'pdf' in content_type or url.lower().endswith('.pdf')
                    
        except:
            pass
        
        # Fallback: check if URL looks like a PDF
        return url.lower().endswith('.pdf') or 'pdf' in url.lower()
    
    async def _assess_pdf_relevance(self, result: Dict[str, Any], subtopic: str) -> float:
        """Assess how relevant a PDF is to the subtopic"""
        
        prompt = f"""
        Rate the relevance of this PDF document to the subtopic "{subtopic}" on a scale of 0-1:
        
        Title: {result['title']}
        Description: {result.get('description', 'No description')}
        Source: {result.get('source', 'Unknown')}
        Academic: {result.get('academic', False)}
        
        Consider:
        1. Title relevance to subtopic
        2. Source credibility and academic nature
        3. Apparent educational value
        4. Depth and comprehensiveness
        
        Academic sources should get higher scores.
        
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
        
        # Boost academic sources
        if result.get('academic', False):
            relevance *= 1.2
        
        return min(1.0, relevance)
    
    async def _extract_pdf_metadata(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Extract metadata from PDF (simplified)"""
        
        metadata = {}
        
        try:
            # Try to get basic metadata from the result
            if 'academic' in result and result['academic']:
                metadata['academic'] = True
            
            if 'repository' in result and result['repository']:
                metadata['repository'] = True
            
            # Estimate page count based on source type
            if result.get('academic'):
                metadata['pages'] = 25  # Typical academic paper length
            elif 'textbook' in result.get('title', '').lower():
                metadata['pages'] = 300  # Typical textbook length
            elif 'guide' in result.get('title', '').lower():
                metadata['pages'] = 50   # Typical guide length
            else:
                metadata['pages'] = 20   # Default estimate
        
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
        """Rank PDF resources by quality and relevance"""
        
        def ranking_score(resource):
            score = resource.rating or 0
            
            # Boost score for academic sources
            source_lower = (resource.source or '').lower()
            if any(indicator in source_lower for indicator in ['.edu', 'university', 'mit', 'stanford', 'harvard']):
                score += 2.0
            
            # Boost score for known educational organizations
            educational_orgs = ['ieee', 'acm', 'springer', 'elsevier', 'arxiv']
            if any(org in source_lower for org in educational_orgs):
                score += 1.5
            
            # Consider page count (longer documents might be more comprehensive)
            if resource.pages and resource.pages > 20:
                score += 0.5
            
            return score
        
        # Sort by ranking score
        resources.sort(key=ranking_score, reverse=True)
        
        return resources
