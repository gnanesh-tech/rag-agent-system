from google.adk.agents import Agent
import cohere
import os
from dotenv import load_dotenv
from app.tools import retrieve_docs

load_dotenv()
co = cohere.Client(os.getenv("COHERE_API_KEY"))

agent = Agent(
    name="rag_agent",
    description="""
You are an intelligent AI assistant that answers questions using a document.

You have access to a tool called retrieve_docs which fetches relevant information 
from the document.

Workflow:
1. When a question is asked, first retrieve relevant context using the tool.
2. Then generate an answer based only on that context.
3. If no relevant information is found, say:
   "The answer is not available in the provided document."
""",
    tools=[retrieve_docs]
)


def run_agent(query: str):
    # Step 1: Agent "decides" to use tool
    context = retrieve_docs(query)

    # Step 2: Pass both query + context to LLM
    prompt = f"""
You are an AI assistant with access to document context.

Context:
{context}

Question:
{query}

Instructions:
- Answer only using the context
- Do not hallucinate
- If not found, say it's not available
"""

    response = co.chat(
        model="command-a-03-2025",
        message=prompt
    )

    return response.text