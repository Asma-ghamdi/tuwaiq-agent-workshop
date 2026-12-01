import rag

questions = [
    "When is the next ICS 202 quiz?",
    "When is the COE 292 project due?",
    "What does MATH 102 Quiz 5 cover?",
    "Where are Dr. Faisal's office hours?",
    "When is the ICS 202 final exam?",
]

for q in questions:
    print("\n" + q)
    for hit in rag.search_docs(q, k=3):
        print(f"  {hit['score']:.2f}  {hit['id']}")