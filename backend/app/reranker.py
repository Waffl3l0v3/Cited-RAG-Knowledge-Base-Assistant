from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker

def rerank_results(result_dict):
    rrf_result=result_dict["rrf_result"]
    processed_query=result_dict["processed"]

    # reranker=HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-v2-m3")
    reranker=HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L6-v2")
    reranker_compressor=CrossEncoderReranker(model=reranker,top_n=3)
    # A cross-encoder is a neural network model that takes a search query and a candidate document together as a single combined input and outputs a relevance score from 0 to 1.
    
    reranked_result=reranker_compressor.compress_documents(documents=rrf_result,query=processed_query)

    return{
        **result_dict,
        "reranked_result":reranked_result
    }