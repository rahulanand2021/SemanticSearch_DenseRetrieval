import os
from dotenv import load_dotenv
import weaviate
from weaviate.classes.init import AdditionalConfig, Auth
from weaviate.collections.classes.filters import Filter
from weaviate.classes.config import Configure, Property, DataType
import pandas as pd
import ast

def loadAPIKeys():
    load_dotenv(override=True)

def createWeaviateClient():

    global client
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


def create_article_schema(client: weaviate.WeaviateClient) -> None:
    """
    Creates the 'Article' collection in Weaviate if it doesn't already exist.
    Uses text2vec-openai with ada-002 model, skips vectorizing title and url.
    """
    if client.collections.exists("Article"):
        print("Collection 'Article' already exists. Skipping creation.")
        return

    client.collections.create(
        name="Article",
        description="An article from the Simple English Wikipedia data set",
        
        # Vectorizer configuration: OpenAI text-embedding-ada-002
        # Set vectorize_collection_name=False here (equivalent to old vectorizeClassName: false)
        
        vectorizer_config=Configure.Vectorizer.text2vec_openai(
            model="ada",
            model_version="002",
            vectorize_collection_name=False,   # <--- This is the correct parameter
        ),
        
        # Optional: customize HNSW index settings (only pass parameters that actually exist)
        # No skip_vectorize_collection_name here!
        vector_index_config=Configure.VectorIndex.hnsw(
            # Example tunable params (add only if needed)
            # ef_construction=128,
            # max_connections=64,
            # distance_metric=VectorDistances.COSINE,
        ),
        
        properties=[
            Property(
                name="title",
                data_type=DataType.TEXT,
                description="The title of the article",
                skip_vectorization=True
            ),
            Property(
                name="content",
                data_type=DataType.TEXT,
                description="The content of the article",
                # This field will be vectorized
            ),
            Property(
                name="url",
                data_type=DataType.TEXT,
                description="URL of the article",
                skip_vectorization=True
            ),
        ]
    )
    
    print("Successfully created collection 'Article'")

def closeWeaviateConnection(client: weaviate.WeaviateClient):
    client.close()

  

def load_articles_from_csv(client: weaviate.WeaviateClient, csv_path: str = "D:/LLM/vector_database_wikipedia_articles_embedded.csv") -> None:
    """
    Loads articles from the given CSV file into the 'Article' collection.
    Expects columns: id, url, title, text, content_vector
    Uses dynamic batching for efficient import.
    """
    if not os.path.exists(csv_path):
        print(f"Error: CSV file not found at {csv_path}")
        return

    collection = client.collections.get("Article")

    # Settings
    counter = 0
    progress_interval = 100

    # Read CSV in chunks to avoid loading everything into memory
    csv_iterator = pd.read_csv(
        csv_path,
        usecols=['id', 'url', 'title', 'text', 'content_vector'],
        chunksize=100,
        # nrows=500,          # uncomment to test with smaller subset
    )

    print("Starting import...")

    with collection.batch.dynamic() as batch:
        for chunk in csv_iterator:
            for index, row in chunk.iterrows():
                properties = {
                    "title": row['title'],
                    "content": row['text'],
                    "url": row['url']
                }

                # Parse the vector string into list[float]
                try:
                    vector = ast.literal_eval(row['content_vector'])
                    if not isinstance(vector, list) or not all(isinstance(x, (int, float)) for x in vector):
                        print(f"Warning: Invalid vector at row {index} - skipping")
                        continue
                except Exception as e:
                    print(f"Error parsing vector at row {index}: {e}")
                    continue

                # Add to batch with pre-computed vector
                batch.add_object(
                    properties=properties,
                    vector=vector,
                    # uuid=row['id'] if valid UUID → add if needed
                )

                counter += 1
                if counter % progress_interval == 0:
                    print(f"Imported {counter} articles...")

    print(f"Import completed. Total articles imported: {counter}")

def createWeaviateClientAndSchema():

    client_wv = None
    try :
        client_wv = createWeaviateClient()
        create_article_schema(client=client_wv)
        #  query = "What is the most viewed televised event?"
        #  keyword_search_results = keyword_search(query)
        #  print(keyword_search_results)
    finally:
        closeWeaviateConnection(client_wv)

def loadWikiArticles():
    client_wv = None
    try :
        client_wv = createWeaviateClient()
        load_articles_from_csv(client=client_wv, csv_path="D:/LLM/vector_database_wikipedia_articles_embedded.csv")
    finally:
        closeWeaviateConnection(client_wv)    
        
if __name__ == "__main__" :
     
    loadAPIKeys()
    #  createWeaviateClientAndSchema()
    loadWikiArticles()