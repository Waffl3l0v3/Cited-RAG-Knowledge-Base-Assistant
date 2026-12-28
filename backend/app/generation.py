from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaLLM

from citations import get_citations

LLM_MODEL_NAME = "qwen2.5:0.5b"

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""


def get_final_answer(result_dict):
    results = result_dict["rrf_results"]
    context_text = "\n\n---\n\n".join([doc.page_content for doc in results])

    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=result_dict["processed"])
    
    model = OllamaLLM(model=LLM_MODEL_NAME)
    response_text = model.invoke(prompt)
    sources = get_citations(results)
    
    print(response_text)
    print(sources)

    return response_text