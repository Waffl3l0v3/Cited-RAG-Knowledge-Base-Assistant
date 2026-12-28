from pathlib import Path
import pickle

from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

from langchain_chroma import Chroma
from embedding import get_embedding
from citations import get_citations


BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_PATH = BASE_DIR / "vector_db"
BM25_INDEX_PATH = BASE_DIR / "bm25_index.pkl"
K=5

# def vector_search(processed_query):
    
#     db = Chroma(
#         persist_directory = str(CHROMA_PATH),
#         embedding_function = get_embedding()
#     )

#     # results = db.similarity_search_with_score(processed_query, k=1)
#     results = db.similarity_search(processed_query, k=K)
#     return results


# def bm25_search(processed_query, k=K):
#     with open(BM25_INDEX_PATH, "rb") as f:
#         bm25_retriever = pickle.load(f)

#     bm25_retriever.k = k

#     results = bm25_retriever.invoke(processed_query)
#     return results
def get_bm25_retriever(k=K):
    with open(BM25_INDEX_PATH, "rb") as f:
        bm25_retriever = pickle.load(f)

    bm25_retriever.k = k
    return bm25_retriever
    
def get_vector_retriver():
    db = Chroma(
        persist_directory = str(CHROMA_PATH),
        embedding_function = get_embedding()
    )
    vector_retriever = db.as_retriever(
        search_kwargs={"k": K}
    )
    return vector_retriever

def RRF(processed_query):
    vector_retriever = get_vector_retriver()
    bm25_retriever = get_bm25_retriever()

    rrf_retriever = EnsembleRetriever(
        retrievers = [vector_retriever, bm25_retriever],
        weights = [0.5,0.5]
    )
    rrf_result = rrf_retriever.invoke(processed_query)
    return rrf_result

def hybrid_search(query_dict):
    processed_query = query_dict["processed"]

    # res_vector = vector_search(processed_query, vector_retriver)
    # res_bm25 = bm25_search(processed_query)

    fused_results = RRF(processed_query)

    return {
        **query_dict, 
        "rrf_results" : fused_results
    }
    

    




    