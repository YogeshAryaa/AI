"""How YOUR RAG backend calls this service (after it has retrieved + authorised the chunks).
Edit configs/rag_adapter.yaml -> chunk_field_mapping to match your backend's chunk JSON. Nothing is guessed."""
from app.integration.rag_adapter import NlgClient

raw_chunks_from_your_rag = [  # whatever your retrieval returns; mapping tells the adapter where fields live
    {"id": "chunk-001", "text": "October sales were INR 15 lakh.", "source": "sales-report.pdf", "page": 2, "metadata": {}}]

client = NlgClient()                                   # reads SERVICE_API_KEY from the environment
result = client.answer(session_id="user42-session1", tenant_id="acme", query="What were October sales?",
                       raw_chunks=raw_chunks_from_your_rag, tone="friendly")
print(result["answer"], result["citations"], result["faithfulness_status"])
