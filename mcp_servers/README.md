# 🎓 Multi-Agent Learning Path Generator

A comprehensive learning path generator that uses specialized AI agents to create structured learning paths with curated resources from multiple sources.

## 🌟 Features

### Multi-Agent Architecture
- **Learning Planner Agent** - Creates structured learning paths with subtopics and objectives
- **Plan Approval Agent** - Reviews and approves learning plans for quality assurance  
- **YouTube Agent** - Finds relevant educational YouTube videos
- **Web Articles Agent** - Discovers educational articles and blog posts
- **PDF Agent** - Locates academic PDF documents and guides
- **Research Papers Agent** - Finds scholarly research papers from academic databases
- **Blog Aggregator Agent** - Creates comprehensive blog content from all resources

### Comprehensive Resource Discovery
- 📺 YouTube video tutorials
- 📰 Educational articles and blog posts  
- 📄 Academic PDF documents
- 🔬 Research papers from arXiv, Semantic Scholar, and other sources
- 📚 Books and online courses
- 🎓 University course materials

### Intelligent Content Generation
- Structured learning paths with logical progression
- Quality review and approval workflow
- Comprehensive blog posts with curated resources
- Reference sections with all source links
- Learning objectives and prerequisites for each subtopic

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- API keys for external services (OpenAI, YouTube, etc.)

### Installation

1. **Clone or create the project structure:**
```bash
mkdir learning_path_multiagent
cd learning_path_multiagent
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Configure environment variables:**
```bash
cp .env.template .env
# Edit .env with your actual API keys
```

4. **Run the application:**
```bash
python main.py
```

The API will be available at `http://localhost:8000`

### Docker Setup (Optional)

```bash
# Build the image
docker build -t learning-path-generator .

# Run the container
docker run -p 8000:8000 --env-file .env learning-path-generator
```

## 📖 API Usage

### Create Learning Path

**POST** `/create-learning-path`

```json
{
  "topic": "Machine Learning",
  "user_level": "beginner",
  "specific_focus": ["neural networks", "practical applications"],
  "max_subtopics": 6,
  "include_advanced": false
}
```

**Response:**
```json
{
  "success": true,
  "session_id": "uuid-here",
  "learning_path": {
    "topic": "Machine Learning",
    "description": "Comprehensive course description...",
    "subtopics": [...],
    "total_estimated_duration": "24-34 hours"
  },
  "resources": {
    "youtube": [...],
    "articles": [...],
    "pdfs": [...],
    "research_papers": [...],
    "total_resources": 45
  },
  "blog": {
    "content": "Complete blog content with resources...",
    "word_count": 2500,
    "resource_count": 45
  }
}
```

### Other Endpoints

- **GET** `/health` - Check system health
- **GET** `/session/{session_id}/status` - Get session status  
- **GET** `/agents` - Get information about available agents
- **GET** `/sessions` - List active sessions
- **GET** `/docs` - Swagger UI documentation

## 🔧 Configuration

### Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `OPENAI_API_KEY` | OpenAI API key for GPT models | Yes |
| `ANTHROPIC_API_KEY` | Anthropic API key for Claude models | Optional |
| `YOUTUBE_API_KEY` | YouTube Data API v3 key | Optional |
| `SERPER_API_KEY` | Serper API key for Google search | Optional |
| `MAX_SUBTOPICS` | Maximum subtopics per learning path | No |
| `TIMEOUT_SECONDS` | Agent timeout in seconds | No |

### Agent Configuration

Each agent can be configured with:
- Model selection (GPT-3.5, GPT-4, Claude)
- Retry attempts and timeout settings
- Resource limits and filtering criteria

## 🏗️ Architecture

### Multi-Agent Workflow

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│ Learning        │    │ Plan Approval    │    │ Resource Agents │
│ Planner Agent   │───▶│ Agent           │───▶│ (Parallel)      │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                                        │
┌─────────────────┐    ┌──────────────────┐           │
│ Blog            │◀───│ Orchestrator     │◀──────────┘
│ Aggregator      │    │                  │
└─────────────────┘    └──────────────────┘
```

### Resource Discovery Pipeline

1. **YouTube Agent** searches for educational videos
2. **Web Articles Agent** finds blog posts and articles  
3. **PDF Agent** locates academic documents
4. **Research Papers Agent** searches academic databases
5. **Blog Aggregator** combines all resources into comprehensive content

## 🤖 MCP Server Integration

The system supports MCP (Model Context Protocol) servers for enhanced capabilities:

```python
# Example MCP server integration
from mcp_servers.research_server import ResearchMCPServer

server = ResearchMCPServer()
await server.initialize()
```

## 📊 Example Output

For topic "Python Programming", the system generates:

- **8 structured subtopics** (Python Basics, OOP, Libraries, etc.)  
- **40+ curated resources** across different media types
- **Comprehensive blog post** (2000+ words) with learning guide
- **Quality score** and approval feedback
- **Reference section** with all source links

## 🔍 Quality Assurance

### Plan Approval Process
- Structure and flow evaluation
- Content quality assessment  
- Learning progression review
- Completeness verification
- Improvement suggestions

### Resource Filtering
- Educational content detection
- Relevance scoring
- Source credibility checking
- Duplicate removal
- Quality ranking

## 🛠️ Development

### Project Structure
```
learning_path_multiagent/
├── agents/                 # Individual agent implementations
├── mcp_servers/           # MCP server integrations  
├── templates/             # HTML templates
├── static/               # Static files
├── utils/                # Utility functions
├── config/               # Configuration files
├── models.py             # Pydantic models
├── orchestrator.py       # Main coordination logic
├── main.py              # FastAPI application
└── requirements.txt      # Dependencies
```

### Adding New Agents

1. Create agent class inheriting from `BaseAgent`
2. Implement `_execute_core_logic` method
3. Add to orchestrator workflow
4. Update configuration

```python
class CustomAgent(BaseAgent):
    async def _execute_core_logic(self, input_data):
        # Your agent logic here
        return {"result": "processed"}
```

### Testing

```bash
# Run tests
pytest tests/

# Run with coverage
pytest --cov=agents tests/
```

## 🌐 Deployment

### Production Deployment

1. **Set environment variables:**
```bash
export OPENAI_API_KEY="your-key"
export ANTHROPIC_API_KEY="your-key"
```

2. **Use production ASGI server:**
```bash
gunicorn main:app -w 4 -k uvicorn.workers.UvicornWorker
```

3. **Configure reverse proxy (nginx):**
```nginx
server {
    listen 80;
    server_name your-domain.com;
    
    location / {
        proxy_pass http://localhost:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

### Monitoring

- Health checks at `/health`
- Session tracking via `/sessions`  
- Logging with structured JSON format
- Metrics collection for agent performance

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

### Development Guidelines

- Follow PEP 8 style guide
- Add type hints to all functions
- Include docstrings for public methods
- Write tests for new features
- Update documentation

## 📋 Roadmap

- [ ] **Enhanced MCP Integration** - More protocol servers
- [ ] **Real-time Progress** - WebSocket updates for long operations  
- [ ] **Caching Layer** - Redis for resource caching
- [ ] **User Authentication** - JWT-based user management
- [ ] **Analytics Dashboard** - Usage metrics and insights
- [ ] **Mobile App** - React Native companion app
- [ ] **Offline Mode** - Local resource processing

## 🐛 Troubleshooting

### Common Issues

**Agent timeout errors:**
- Increase `TIMEOUT_SECONDS` in configuration
- Check API rate limits
- Verify network connectivity

**Missing resources:**
- Ensure API keys are configured correctly
- Check agent-specific error logs
- Verify external service availability

**Quality approval failures:**  
- Review learning path structure
- Check subtopic progression logic
- Ensure content completeness

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- OpenAI for GPT models
- Anthropic for Claude models
- YouTube Data API for video content
- arXiv for research paper access
- All the educational content creators whose resources we index

## 📧 Support

For support and questions:
- Create an issue on GitHub
- Check existing documentation
- Review troubleshooting guide

---

**Built with ❤️ using Python, FastAPI, and AI**
