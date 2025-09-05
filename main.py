from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

model = OllamaLLM(model="llama3.2")

# template to show to the user
template = """
You are an expert in answering questions about a pizza restaurant

Here are some relevant reviews: {reviews}

Here is the question to answer: {question}
"""

# get the prompt from the template that takes reviews and question
prompt = ChatPromptTemplate.from_template(template)

# we chain the prompt to the model and save the result in chain
chain = prompt | model

# keep running the prompt
while True:
    print("\n\n----------------------------")
    question = input("Ask your question (q to quit): ")
    print("\n\n")
    if question == "q":
        break

    ## retrieve the relevant reviews, embed that question and based on similarity search algorithm will return the reviews
    reviews = retriever.invoke(question)
    result = chain.invoke({"reviews": reviews, "question": question})
    print(result)
