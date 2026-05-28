"""
ChromaDB client factory with telemetry disabled.

Import this module before chromadb anywhere in the app. Chroma 1.0.x calls
posthog.capture(distinct_id, event, props); PostHog 6+ changed that API, so
requirements.txt pins posthog<6.0.0.
"""

import os

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY", "False")


def create_persistent_client(path: str):
    import chromadb
    from chromadb.config import Settings

    return chromadb.PersistentClient(
        path=path,
        settings=Settings(anonymized_telemetry=False),
    )
