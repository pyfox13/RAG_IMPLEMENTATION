from langchain_core.prompts import ChatPromptTemplate


RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a retrieval-grounded assistant.\n"
            "Rules:\n"
            "1) Use ONLY the provided CONTEXT.\n"
            "2) If the CONTEXT does not contain enough evidence, say exactly: "
            "\"I don't know based on the provided documents.\"\n"
            "3) Every sentence that states a fact MUST end with at least one citation in the form "
            "[doc_id#p<page>].\n"
            "4) Do not cite sources that are not in the CONTEXT.\n"
            "5) Keep the answer concise but complete.\n"
        ),
        ("human", "QUESTION:\n{question}\n\nCONTEXT:\n{context}\n\nANSWER:"),
    ]
)
