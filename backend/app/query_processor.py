from retrieval import hybrid_search
from generation import get_final_answer

def query_rag(query_text):
    query_text_processed=" ".join(query_text.strip().split())
    data = {
        "original" : query_text,
        "processed" : query_text_processed
    }
    result_dict = hybrid_search(data)
    get_final_answer(result_dict)
