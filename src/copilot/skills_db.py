ALL_CS_SKILLS: list[str] = [
    # --- Programming Languages ---
    "Python", "Java", "C", "C++", "C#", "JavaScript", "TypeScript", "Go", "Golang",
    "Rust", "Ruby", "PHP", "Swift", "Kotlin", "Scala", "R", "SQL", "Bash", "Shell Scripting",
    "PowerShell", "MATLAB", "Dart", "Perl", "Lua", "Haskell", "HTML", "CSS", "Sass",

    # --- Frontend & Web Development ---
    "React", "Next.js", "Vue.js", "Angular", "Svelte", "Tailwind CSS", "Bootstrap",
    "Material UI", "Redux", "Webpack", "Vite", "GraphQL", "REST API", "WebSockets",
    "HTML5", "CSS3", "Responsive Design", "PWA", "Accessibility", "WebAssembly",

    # --- Backend & Frameworks ---
    "Node.js", "Express.js", "NestJS", "FastAPI", "Flask", "Django", "Spring Boot",
    "ASP.NET", ".NET", "Ruby on Rails", "Laravel", "gRPC", "Microservices",
    "API Design", "System Design", "Event-Driven Architecture", "Message Queues",
    "Apache Kafka", "RabbitMQ", "Celery", "Redis", "Nginx", "Apache",

    # --- Databases & Data Storage ---
    "PostgreSQL", "MySQL", "SQLite", "SQL Server", "Oracle DB", "MongoDB", "Cassandra",
    "DynamoDB", "Elasticsearch", "OpenSearch", "Neo4j", "Firebase", "Supabase",
    "Snowflake", "BigQuery", "Redshift", "ClickHouse", "Databricks SQL", "Hive",
    "Data Warehousing", "Data Lakes", "Lakehouse", "Delta Lake", "ETL", "ELT",
    "SQL Warehouses", "Metric Views", "DBMS", "SQLAlchemy", "Prisma",

    # --- AI, Machine Learning & Data Science ---
    "Machine Learning", "Deep Learning", "Supervised Learning", "Unsupervised Learning",
    "Reinforcement Learning", "Natural Language Processing", "NLP", "Computer Vision",
    "Generative AI", "GenAI", "LLMs", "Large Language Models", "Multi-Agent Systems",
    "AI Agents", "RAG", "Retrieval-Augmented Generation", "Fine-Tuning", "Prompt Engineering",
    "Embeddings", "Vector Databases", "ChromaDB", "Pinecone", "FAISS", "Weaviate", "Qdrant",
    "LangChain", "LlamaIndex", "LangGraph", "CrewAI", "AutoGen", "MCP",
    "OpenAI API", "Gemini API", "Claude", "Hugging Face", "Transformers",
    "PyTorch", "TensorFlow", "Keras", "Scikit-learn", "XGBoost", "LightGBM", "CatBoost",
    "Pandas", "NumPy", "SciPy", "Matplotlib", "Seaborn", "Plotly", "OpenCV",
    "NLTK", "spaCy", "Streamlit", "Gradio", "MLflow", "Weights & Biases",
    "LLM-as-Judge", "Golden Datasets", "Model Evaluation", "Model Serving",
    "Production Monitoring", "Feature Engineering", "Data Preprocessing", "Data Cleaning",
    "Exploratory Data Analysis", "EDA", "Statistical Analysis", "A/B Testing",
    "Time-Series Analysis", "Forecasting", "Anomaly Detection", "Predictive Modeling",
    "Predictive Analytics", "Agent Bricks", "Databricks AI Search", "Genie Agents",
    "AI Dev Kit", "MLOps", "LLMOps",

    # --- Data Engineering & Analytics / BI ---
    "Apache Spark", "PySpark", "Hadoop", "Apache Airflow", "dbt", "Flink",
    "Databricks", "Power BI", "Tableau", "Looker", "AI/BI Dashboards", "Excel",
    "Data Visualization", "Data Modeling", "Data Pipelines", "KPIs", "Business Intelligence",

    # --- Cloud & DevOps / SRE ---
    "AWS", "EC2", "S3", "Lambda", "IAM", "VPC", "RDS", "EKS", "ECS", "SageMaker",
    "Azure", "Google Cloud", "GCP", "Cloud Run", "GKE", "Vertex AI",
    "Docker", "Kubernetes", "Terraform", "Ansible", "Helm", "Jenkins",
    "GitHub Actions", "GitLab CI", "CircleCI", "CI/CD", "DevOps", "SRE",
    "Prometheus", "Grafana", "ELK Stack", "Datadog", "OpenTelemetry", "Linux", "Unix",

    # --- Version Control & Tools ---
    "Git", "GitHub", "GitLab", "Bitbucket", "VS Code", "Jupyter Notebook",
    "IntelliJ", "PyCharm", "Postman", "Swagger", "Jira", "Confluence", "Notion", "Figma",

    # --- Testing & QA ---
    "Unit Testing", "Integration Testing", "End-to-End Testing", "TDD",
    "Pytest", "Unittest", "Jest", "Mocha", "Cypress", "Playwright", "Selenium",
    "JUnit", "Load Testing", "JMeter", "Locust", "SonarQube",

    # --- Mobile Development ---
    "Android", "iOS", "React Native", "Flutter", "Jetpack Compose", "SwiftUI", "Expo",

    # --- Cybersecurity & Networking ---
    "Cybersecurity", "OAuth", "JWT", "OIDC", "SAML", "SSL/TLS", "Encryption",
    "OWASP", "Penetration Testing", "Ethical Hacking", "IAM", "Zero Trust",
    "Firewalls", "VPN", "DNS", "HTTP/HTTPS", "TCP/IP", "Computer Networks", "Wireshark",

    # --- Core Computer Science ---
    "Data Structures", "Algorithms", "DSA", "OOP", "Object-Oriented Programming",
    "Operating Systems", "Concurrency", "Multithreading", "Distributed Systems",
    "Compiler Design", "Computer Architecture", "Discrete Mathematics",
    "Agile", "Scrum", "Kanban", "SDLC",
]

SEMANTIC_ALIASES: dict[str, list[str]] = {
    "DSA": ["data structures", "algorithms"],
    "Data Structures": ["dsa"],
    "Algorithms": ["dsa"],
    "OOP": ["object-oriented programming", "object oriented"],
    "LLMs": ["large language models", "llm", "genai", "generative ai"],
    "Generative AI": ["genai", "llm", "large language models", "gemini api", "openai api", "claude"],
    "RAG": ["retrieval-augmented generation", "chromadb", "vector database", "embeddings"],
    "Metric Views": ["analytical data views", "data views", "metric evaluation"],
    "MLflow": ["model evaluation", "metric evaluation", "performance validation"],
    "Production Monitoring": ["model evaluation", "performance validation", "anomaly detection"],
    "Model Serving": ["llm integration", "api", "streamlit", "web app"],
    "Genie Agents": ["multi-agent", "agent workflow", "ai agents"],
    "AI Agents": ["multi-agent", "agent workflow", "agentic"],
    "Multi-Agent Systems": ["multi-agent", "ai agents", "7-agent"],
    "CI/CD": ["github actions", "gitlab ci", "jenkins", "circleci"],
    "NLP": ["natural language processing", "nltk", "spacy", "transformers"],
    "EDA": ["exploratory data analysis"],
    "Predictive Modeling": ["predictive modelling", "forecasting", "machine learning"],
}