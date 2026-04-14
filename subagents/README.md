# LangChain Agent Patterns: Subagents & Isolated Histories

This repository demonstrates advanced multi-agent architectural patterns using **LangChain** and **LangGraph**. It focuses on the **Subagent Pattern**, where a supervisor agent delegates tasks to specialized agents, each maintaining its own isolated and persistent conversation history.

## 🚀 Key Concepts

### 1. Isolated Persistent Histories
In complex multi-agent systems, passing the entire conversation history to every sub-agent leads to "context bloat," high token costs, and potential confusion. This project shows how to:
- Derive unique **Thread IDs** for sub-agents (e.g., `user_123` -> `user_123:calendar`).
- Maintain modular memory where each specialist only "remembers" what is relevant to its domain.
- Prevent sensitive or irrelevant data from leaking between specialists.

### 2. The Supervisor-Specialist Pattern
A central **Supervisor Agent** acts as the orchestrator. It doesn't perform specialized tasks directly but instead uses specialists (wrapped as tools) to fulfill user requests.

```mermaid
graph TD
    User((User)) --> Supervisor[Executive Supervisor]
    Supervisor -->|Delegates| Calendar[Calendar Specialist]
    Supervisor -->|Delegates| Email[Email Specialist]
    Calendar -->|API| CalTool[Create Event]
    Email -->|API| EmailTool[Send Email]
    
    subgraph "Isolated Memory"
    MemS[Supervisor History]
    MemC[Calendar History]
    MemE[Email History]
    end
```

## 📂 Project Structure

- **`01_subagents.ipynb`**: The primary tutorial. A step-by-step guide to building a Calendar & Email coordination system with isolated histories. **Start here for learning.**
- **`02_travel_assistant.py`**: A standalone Python implementation of a Travel Concierge system (Flights + Hotels) using the same subagent pattern.
- **`requirements.txt`**: Project dependencies.
- **`.env.example`**: Configuration template for API keys.

## 🛠️ Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd agent-patterns
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Environment:**
   - Rename `.env.example` to `.env`.
   - For using Google/Gemini Models fill in your `GOOGLE_API_KEY`
   - For using Azure OpenAI models, fill in your `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, and `AZURE_OPENAI_DEPLOYMENT_NAME`.
   - 

## 📖 How to Use

### Tutorial Notebook
Open `01_subagents.ipynb` in VS Code or Jupyter:
- Walk through the logic of tool definition.
- Learn how to wrap agents as tools.
- See how `RunnableConfig` is used to programmatically manage thread IDs.
- Inspect the isolated histories of each agent after a complex run.

### Standalone Script
Run the Travel Assistant CLI:
```bash
python 02_travel_assistant.py
```

---
*Built with ❤️ using LangChain and LangGraph.*
