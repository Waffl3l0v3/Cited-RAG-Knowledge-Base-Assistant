from retrieval import hybrid_search
from reranker import rerank_results
from generation import get_final_answer

def query_rag(query_text):
    query_text_processed=" ".join(query_text.strip().split())
    data =  {
        "original" : query_text,
        "processed" : query_text_processed
    }
    # result_dict = hybrid_search(data)
    # reranked_dict = rerank_results(result_dict)
    # get_final_answer(reranked_dict)
    return data
