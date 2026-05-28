from retriever import retrieve

query = """
What caused revenue growth?
"""

results = retrieve(query)

documents = results["documents"][0]
metadatas = results["metadatas"][0]

for i in range(len(documents)):

    print("\n" + "=" * 100)

    print("METADATA:")
    print(metadatas[i])

    print("\nDOCUMENT:")
    print(documents[i][:1500])