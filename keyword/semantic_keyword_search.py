import os
from dotenv import load_dotenv
import weaviate
from weaviate.classes.init import AdditionalConfig, Auth


def loadAPIKeys():
    print(f"Current working directory: {os.getcwd()}")
    loaded = load_dotenv(override=True)
    print(f"dotenv loaded: {loaded}")

def createWeaviateClient():

    WEAVIATE_URL = os.environ['WEAVIATE_URL']
    WEAVIATE_API_KEY = os.environ['WEAVIATE_API_KEY']
    COHERE_API_KEY = os.environ['COHERE_API_KEY']


    client = weaviate.connect_to_weaviate_cloud(
            cluster_url=WEAVIATE_URL,
            auth_credentials=Auth.api_key(WEAVIATE_API_KEY),
            additional_config=AdditionalConfig(
                headers={
                    "X-Cohere-Api-Key": COHERE_API_KEY
                }
            )
        )
    
    return client

def keyword_search(client: weaviate.WeaviateClient, query, properties=["title", "url", "content"], num_results=3):

    articles = client.collections.get("Article")

    response = articles.query.bm25(
        query=query,
        # filters=Filter.by_property("lang").equal(results_lang),
        limit=num_results,
        return_properties=properties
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

def closeWeaviateConnection(client: weaviate.WeaviateClient):
    client.close()


def main():
    client_wv = None
    # query = "What is the most viewed televised event?"
    query = "Kings of Egypt?"
    try :
        client_wv = createWeaviateClient()
        keyword_search_results = keyword_search(client_wv, query)
        print_result(keyword_search_results)
    finally:
        closeWeaviateConnection(client_wv)

if __name__ == "__main__" :
    loadAPIKeys()
    main()
    
