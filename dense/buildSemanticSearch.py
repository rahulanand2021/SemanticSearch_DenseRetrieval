import os
from dotenv import load_dotenv
import weaviate
from weaviate.classes.init import AdditionalConfig, Auth
from weaviate.classes.query import MetadataQuery
import cohere
import pandas as pd
import numpy as np
import faiss

def loadAPIKeys():
    print(f"Current working directory: {os.getcwd()}")
    loaded = load_dotenv(override=True)
    print(f"dotenv loaded: {loaded}")


def buildEmbeddings():
    text = """
        Interstellar is a 2014 epic science fiction film co-written, directed, and produced by Christopher Nolan.
        It stars Matthew McConaughey, Anne Hathaway, Jessica Chastain, Bill Irwin, Ellen Burstyn, Matt Damon, and Michael Caine.
        Set in a dystopian future where humanity is struggling to survive, the film follows a group of astronauts who travel through a wormhole near Saturn in search of a new home for mankind.

        Brothers Christopher and Jonathan Nolan wrote the screenplay, which had its origins in a script Jonathan developed in 2007.
        Caltech theoretical physicist and 2017 Nobel laureate in Physics[4] Kip Thorne was an executive producer, acted as a scientific consultant, and wrote a tie-in book, The Science of Interstellar.
        Cinematographer Hoyte van Hoytema shot it on 35 mm movie film in the Panavision anamorphic format and IMAX 70 mm.
        Principal photography began in late 2013 and took place in Alberta, Iceland, and Los Angeles.
        Interstellar uses extensive practical and miniature effects and the company Double Negative created additional digital effects.

        Interstellar premiered on October 26, 2014, in Los Angeles.
        In the United States, it was first released on film stock, expanding to venues using digital projectors.
        The film had a worldwide gross over $677 million (and $773 million with subsequent re-releases), making it the tenth-highest grossing film of 2014.
        It received acclaim for its performances, direction, screenplay, musical score, visual effects, ambition, themes, and emotional weight.
        It has also received praise from many astronomers for its scientific accuracy and portrayal of theoretical astrophysics. Since its premiere, Interstellar gained a cult following,[5] and now is regarded by many sci-fi experts as one of the best science-fiction films of all time.
        Interstellar was nominated for five awards at the 87th Academy Awards, winning Best Visual Effects, and received numerous other accolades"""
    
    texts = text.split('.')
    texts = np.array([t.strip(' \n') for t in texts])

    # Adding Title to each line 
    title = 'Interstellar (film)'
    texts = np.array([f"{title} {t}" for t in texts])
    
    with cohere.Client(os.environ['COHERE_API_KEY']) as co:
        response = co.embed(texts=texts.tolist()).embeddings

    embeds = np.array(response).astype('float32')
    return embeds, texts

def buildSearchIndex(embeds):
    dimension = embeds.shape[1]
    nlist = embeds.shape[0]  # Cluster should be equal to the no of items at most

    quantizer = faiss.IndexFlatL2(dimension)
    index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_L2)
    print("Training index...")
    index.train(embeds)

    print("Adding vectors...")
    index.add(embeds)

    print("Saving index...")
    faiss.write_index(index, "test.faiss")

    print(f"Index built with {index.ntotal} vectors")

    
    return index

def semanticSearch(search_index, query, final_texts):

# Get the query's embedding
    with cohere.Client(os.environ['COHERE_API_KEY']) as co:
        query_embed = co.embed(texts=[query]).embeddings
    
    query_vector = np.array(query_embed).astype('float32')  # shape: (1, dim)
    
    # Retrieve the nearest neighbors
    # k = number of nearest neighbors
    k = 2

    distances, indices = search_index.search(query_vector, k)
    
    # distances shape: (1, k), indices shape: (1, k)
    # Take the first (and only) row
    distances = distances[0]      # shape: (k,)
    similar_item_ids = indices[0] # shape: (k,)
    
    print(f"Distance : {distances}")
    print(f"similar_item_ids : {similar_item_ids}")
    
    # Format the results
    results = pd.DataFrame({
        'texts': final_texts[similar_item_ids],
        'distance': distances
    })
    
    # Optional: print the matching texts (same as your original)
    print("Top matching texts:")
    for text in final_texts[similar_item_ids]:
        print(text)
        print("-" * 80)
    
    return results

if __name__ == "__main__" :
    loadAPIKeys()
    embeds, final_texts = buildEmbeddings()
    search_index = buildSearchIndex(embeds)
    query = "IN which year what the film premiered"
    semanticSearch(search_index=search_index, query=query, final_texts=final_texts)