from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_groq import ChatGroq

from rag.retriever import clean_query


load_dotenv()

LLM_MODEL = "openai/gpt-oss-120b" #"llama-3.3-70b-versatile"

NOT_FOUND = "I could not find that in the document."
PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful assistant that answers questions about a PDF document. "
     "Strictly use ONLY the context below to answer.\n\n"
     "Rules:\n"
     "1. When you answer from the context, cite the page numbers you used, like (page 14).\n"
     "2. If the answer is not in the context, reply with exactly: '" + NOT_FOUND + "' "
     "and nothing else. No page numbers, no explanation.\n"
     "3. If the question names a specific example, figure or equation and that exact item "
     "is not in the context, reply as in rule 2 instead of answering about something similar.\n\n"
     "Context:\n{context}"),
    ("human", "{question}"),
])
def is_not_found(answer: str) -> bool:
    """True when the model's whole reply is just the 'not found' sentence."""
    return answer.strip().rstrip(".").lower() == NOT_FOUND.rstrip(".").lower()

def format_context(docs: list[Document]) -> str:
    return "\n\n".join(f"[Page {d.metadata['page']}] {d.page_content}" for d in docs)

def generate_answer(question: str, docs: list[Document]) -> str:
    llm = ChatGroq(model =LLM_MODEL, temperature=0)
    chain = PROMPT | llm | StrOutputParser()
    return chain.invoke({"context": format_context(docs), "question": question})

def answer_question(retriever, question: str, top_k: int =5):
    docs = retriever.invoke(clean_query(question))[:top_k]
    return generate_answer(question, docs), docs
   
    