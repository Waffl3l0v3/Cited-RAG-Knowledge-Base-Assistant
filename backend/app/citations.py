def get_citations(results):
    source="Sources: \n"
    i=1
    for doc in results:
        source+=f"[{i}] {doc.metadata['source'].split("\\")[-1]}, Page: {doc.metadata['page_label']}\n"
        i+=1
    # print(source)
    return source