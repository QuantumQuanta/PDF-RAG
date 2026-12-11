from rag.retriever import build_hybrid_retriever
from rag.generator import answer_question

pdf_name = "concepts_of_physics_by_h.c._verma_volume_1.pdf"
retriever = build_hybrid_retriever(pdf_name)

questions = [
    "Tell me about this topic: Motion with Constant Acceleration",
]

for q in questions:
    answer, docs = answer_question(retriever, q)
    print(f"\n=== {q} ===")
    print(answer)
    # print("Sources (pages):", sorted({d.metadata["page"] for d in docs}))