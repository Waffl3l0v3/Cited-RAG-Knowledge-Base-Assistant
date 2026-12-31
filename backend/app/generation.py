from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaLLM
from langchain_core.output_parsers import StrOutputParser

from citations import get_citations

LLM_MODEL_NAME = "qwen2.5:0.5b"

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""


def get_final_answer(reranked_dict):
    reranked_result = reranked_dict["reranked_result"]
    
    context_text = "\n\n---\n\n".join([doc.page_content for doc in reranked_result])

    #PROMPT
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    
    # prompt = prompt_template.format(context=context_text, question=reranked_dict["processed"])
    
    #LLM
    model = OllamaLLM(model=LLM_MODEL_NAME)

    #OUTPUT PARSER
    parser = StrOutputParser()

    # response_text = model.invoke(prompt)

    # Creates a RunnableSequence
    chain = prompt_template | model | parser
    response_text = chain.invoke({"context": context_text, "question":reranked_dict["processed"]})
    
    sources = get_citations(reranked_result)
    
    # print(response_text)
    # print(sources)

    return {
        "answer": response_text,
        "sources": sources
    }