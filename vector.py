from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd

## read the csv file as a dataframe
df = pd.read_csv("realistic_restaurant_reviews.csv")
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

## vector database location
db_location = "./chrome_langchain_db"
## check and see if database exists, if not then create it
add_documents = not os.path.exists(db_location)

## create lists for documents and ids for retreival
if add_documents:
    documents = []
    ids = []

    ## go row wise in the dataframe
    for i, row in df.iterrows():
        
        document = Document(
            ## combine the title of review with review itself
            page_content=row["Title"] + " " + row["Review"],
            ## additional information but won't be querying based on it
            metadata={"rating": row["Rating"], "date": row["Date"]},
            ## convert the id to a string
            id=str(i)
        )
        ## append the id to the ids list
        ids.append(str(i))
        ## append the document to the documents list
        documents.append(document)

## add this to the vector store
vector_store = Chroma(
    ## collection name to be stored in the database
    collection_name="restaurant_reviews",
    ## store persistently instead of in memory, so that we don't keep generating it
    persist_directory=db_location,
    embedding_function=embeddings
)

## if document is present then add to the vector database with the documents and the ids
if add_documents:
    vector_store.add_documents(documents=documents, ids=ids)

## retrieve the result from the vector store
retriever = vector_store.as_retriever(
    ## keyword arguments will look up n entries, here it will look at 5 reviews
    search_kwargs={"k": 5}
)
