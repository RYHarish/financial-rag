import os
from pathlib import Path

from dotenv import load_dotenv
from openai import AzureOpenAI

_ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(_ROOT_DIR / ".env")

# Azure OpenAI client
client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION")
)

DEPLOYMENT_NAME = os.getenv(
    "AZURE_OPENAI_DEPLOYMENT"
)

REWRITE_PROMPT = """
You are a financial query rewriter.

Rewrite user financial questions into
clear retrieval-optimized queries.

Rules:
1. Preserve meaning
2. Expand vague wording
3. Use financial terminology
4. Keep concise
5. Output ONLY rewritten query
6. For segment growth questions, mention geographic segments and
   net sales by reportable segment; clarify dollar contribution vs % growth
"""

def rewrite_query(query):

    try:

        response = client.chat.completions.create(
            model=DEPLOYMENT_NAME,
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": REWRITE_PROMPT
                },
                {
                    "role": "user",
                    "content": query
                }
            ]
        )

        rewritten_query = (
            response
            .choices[0]
            .message
            .content
        )

        # Safety fallback
        if rewritten_query is None:
            return query

        rewritten_query = rewritten_query.strip()

        # Empty fallback
        if rewritten_query == "":
            return query

        return rewritten_query

    except Exception as e:

        print("\nQuery Rewrite Error:")
        print(str(e))

        # Fallback to original query
        return query