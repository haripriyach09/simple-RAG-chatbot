from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document

from prompts.prompt import RAG_PROMPT
from services.llm import LLM


class HybridRetriever(BaseRetriever):

    vector_db: object
    k: int = 5

    def _get_relevant_documents(self, query, *, run_manager=None):

        # Use Chroma's semantic similarity search
        documents = self.vector_db.similarity_search(
            query,
            k=self.k
        )

        return documents


class RAGService:

    @staticmethod
    def create_chain(vector_db):

        retriever = HybridRetriever(
            vector_db=vector_db,
            k=5
        )

        document_chain = create_stuff_documents_chain(
            llm=LLM.load(),
            prompt=RAG_PROMPT
        )

        retrieval_chain = create_retrieval_chain(
            retriever,
            document_chain
        )

        return retrieval_chain