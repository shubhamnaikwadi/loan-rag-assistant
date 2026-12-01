# M13 Capstone: RAG-backed loan assistant with:
# - Retrieval from the persisted Chroma store (built by ingest.py)
# - Follow-up question handling via a condense step
# - Structured LoanDecision output with cited sections
#
# PREREQUISITE: run `python ingest.py` first (if you haven't already) so
# ./chroma_db exists with your real policy chunks. This script does NOT
# rebuild the store — it only reads from it.

import os
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage
from pydantic import BaseModel, Field
from typing import List
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
import re

load_dotenv()



class LoanDecision(BaseModel):
    approved: bool = Field(description="Whether the loan should be pre-approved")
    risk_score: int = Field(description="Risk score from 1 (low risk) to 10 (high risk)")
    reason: str = Field(description="Reason for the decision")
    cited_sections: List[str] = Field(description="Policy chunk IDs or sections used to support this decision")


# ── Connect to the EXISTING persisted store (no documents=, no rebuild) ──
PERSIST_DIR = "./chroma_db"
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings, collection_name="loan_policy")
# vectorstore = Chroma.from_documents(
#     documents=doc,
#     embedding=embeddings,
#     persist_directory="./chroma_db"
# )
retriver = vectorstore.as_retriever(search_kwargs={"k": 2})

model = ChatGoogleGenerativeAI(model="gemini-3.6-flash")

session_store = {}

def get_session_history(session_id: str):
    if session_id not in session_store:
        session_store[session_id] = InMemoryChatMessageHistory()
    return session_store[session_id]

condense_prompt = ChatPromptTemplate.from_messages([
     ("system", "Given the conversation history and a follow-up question, "
               "rephrase the follow-up into a standalone question that contains "
               "all necessary context. If the follow-up is already standalone, "
               "return it unchanged. Output ONLY the rewritten question, nothing else."),
    MessagesPlaceholder("chat_history"),
    ("human", "{question}"),
])

condense_chain = condense_prompt | model | StrOutputParser()


condense_chain_with_history = RunnableWithMessageHistory(
    condense_chain,
    get_session_history,
    input_messages_key="question",
    history_messages_key="chat_history",
)


decision_prompt = ChatPromptTemplate.from_template(
    "You are a loan pre-screening assistant. Using ONLY the context below, "
    "make a pre-approval decision. Cite the page numbers you used in cited_sections.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}"
)

structured_model = model.with_structured_output(LoanDecision)

# ── The full flow: sequential, not a single LCEL pipe (condense's OUTPUT
# feeds retrieval's INPUT — a real dependency, not parallel fan-out) ──

def format_docs(docs):
    return "\n\n".join(f"[page {d.metadata.get('page', '?')}] {d.page_content}" for d in docs)


def run_rag_decision(question: str,session_id: str):
    standalone_question = condense_chain_with_history.invoke({   
        "question": question,
        },        config={"configurable": {"session_id": session_id}},
)

    docs = retriver.invoke(standalone_question)

    context = format_docs(docs)

    decision = (decision_prompt | structured_model).invoke({
    "context": context,
    "question": standalone_question
    })
    return decision, standalone_question

if __name__ == "__main__":
    history = []
    session_id = "applicant_001"
    q1 ="What's the minimum credit score for a personal loan?"
    decision1, standalone_q1 = run_rag_decision(q1, session_id)
    print("=== Turn 1 ===")
    print("Standalone Q1:", standalone_q1)
    print(decision1)
    print()

    history.append(HumanMessage(content=q1))
    history.append(AIMessage(content=str(decision1.reason)))

    q2 = "What about for a two-wheeler?"
    decision2, standalone2 = run_rag_decision(q2, session_id)
    print("=== Turn 2 ===")
    print("Standalone Q2:", standalone2)
    print(decision2)


    docs = retriver.invoke("minimum credit score")
    for d in docs:
        print(d.metadata)

