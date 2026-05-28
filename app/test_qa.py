from qa_chain import ask_question

q = "What caused revenue growth?"

out = ask_question(q)

print(out["rewritten_query"])
print(out["answer"])
print(out["contexts"][:1])
