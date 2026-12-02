from vector_rag.rag import vector_rag
from graph_rag.rag import graph_rag
from relation_rag.rag import relation_rag


def print_result(result):
    print("\n" + "=" * 60)
    print("ANSWER")
    print("=" * 60)
    print(result["answer"])

    print("\nSOURCES")
    print("-" * 60)

    for key in ["sources", "vector_sources", "graph_sources"]:
        for source in result.get(key, []):
            print(source)


def main():
    print("\n========== RelationRAG ==========")
    print("1. Vector RAG")
    print("2. GraphRAG")
    print("3. Combined RelationRAG")
    print("4. Exit")

    while True:
        choice = input("\nChoose an option: ").strip()

        if choice == "4":
            print("Exiting...")
            break

        if choice not in ["1", "2", "3"]:
            print("Invalid choice.")
            continue

        query = input("\nEnter your question: ").strip()

        if not query:
            print("Please enter a question.")
            continue

        try:
            if choice == "1":
                result = vector_rag(query)

            elif choice == "2":
                result = graph_rag(query)

            else:
                result = relation_rag(query)

            print_result(result)

        except Exception as error:
            print(f"\nError: {error}")


if __name__ == "__main__":
    main()