import os
from dotenv import load_dotenv
import weaviate
from weaviate.classes.init import AdditionalConfig, Auth
from weaviate.classes.query import MetadataQuery
import cohere
import pandas as pd

def loadAPIKeys():
    print(f"Current working directory: {os.getcwd()}")
    loaded = load_dotenv(override=True)
    print(f"dotenv loaded: {loaded}")


def createWeaviateClient():
    WEAVIATE_URL = os.getenv("WEAVIATE_URL")
    WEAVIATE_API_KEY = os.getenv("WEAVIATE_API_KEY")
    OPENAI_APIKEY = os.getenv("OPENAI_APIKEY")
    COHERE_API_KEY = os.getenv("COHERE_API_KEY")

    if not OPENAI_APIKEY:
        raise ValueError("Missing OPENAI_APIKEY")

    headers = {
        "X-OpenAI-Api-Key": OPENAI_APIKEY
    }


    client = weaviate.connect_to_weaviate_cloud(
        cluster_url=WEAVIATE_URL,
        auth_credentials=Auth.api_key(WEAVIATE_API_KEY),
        headers=headers  
    )

    return client

def closeWeaviateConnection(client: weaviate.WeaviateClient):
    client.close()

def denseRetrieval(client: weaviate.WeaviateClient, properties=["title", "url", "content"]):
        
        articles = client.collections.get("Article")

        response = articles.query.near_text(
            query="President of India",
            limit=6,
            return_metadata=MetadataQuery(distance=True),
            return_properties=["title", "url", "content"]
        )
        all_properties = [obj.properties for obj in response.objects]
        return all_properties

def print_result(result):
    """ Print results with colorful formatting """
    for i,item in enumerate(result):
        print(f'Item {i} :')
        for key in item.keys():
            print(f"{key} : {item.get(key)}")
            print()
        print()

def main():
    client_wv = None
    # query = "What is the most viewed televised event?"
    query = "Kings of Egypt?"
    try :
        client_wv = createWeaviateClient()
        result = denseRetrieval(client_wv)
        print_result(result=result)
    finally:
        closeWeaviateConnection(client_wv)

if __name__ == "__main__" :
    loadAPIKeys()
    main()
