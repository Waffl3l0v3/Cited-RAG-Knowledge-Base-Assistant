from query_processor import query_rag
from retrieval import hybrid_search
from reranker import rerank_results
from generation import get_final_answer

from langchain_core.runnables import RunnableLambda

def main():
    query_text = input("You: ").strip()

    # query_rag(query_text)
    process_query = RunnableLambda(query_rag)
    run_hybrid_search = RunnableLambda(hybrid_search)
    rerank_documents = RunnableLambda(rerank_results)
    generate_answer = RunnableLambda(get_final_answer)

    rag_chain = process_query | run_hybrid_search | rerank_documents | generate_answer

    response = rag_chain.invoke(query_text)
    print(response["answer"])
    print("\n------------\n")
    print(response["sources"])
    

if __name__ == "__main__":
    main()