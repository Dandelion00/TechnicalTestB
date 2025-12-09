
1. The refactor breaks these into dedicated classes:
a. EmbeddingService isolates embedding behavior.
b. DocumentStore (with subclasses) isolates data operations.
c. RagWorkflow owns the retrieval → answer pipeline and LangGraph graph.
d. FastAPI routes do nothing except call workflow methods.

2. Removed global state & added explicit dependencies 
Previously, the app relied on global variables such as docs_memory, chain, and USING_QDRANT. Currently, the document store and embedder are instantiated explicitly through init_document_store(). Also, RagWorkflow receives dependencies through its constructor.

3. Avoiding branched logic (if USING_QDRANT:), an abstract DocumentStore base class defines two operations:
a. add(text, embedding)
b. search(embedding, query)
Both QdrantDocumentStore and InMemoryDocumentStore follow this.

4.Encapsulated RAG Logic in RagWorkflow
Retrieval and answer nodes previously a functions tied to global state have moved into RagWorkflow

5. Previously Document ID used a fragile len(docs_memory) index. The new version uses a deterministic hash-based ID (safe for Qdrant upsert)