import os
from dotenv import load_dotenv
import weaviate
from weaviate.classes.init import AdditionalConfig, Auth
from weaviate.collections.classes.filters import Filter
from weaviate.classes.config import Configure, Property, DataType
import pandas as pd
import ast
import cohere
import umap
import altair as alt
import umap
import numpy as np
import matplotlib.pyplot as plt


def loadAPIKeys():
    print(f"Current working directory: {os.getcwd()}")
    loaded = load_dotenv(override=True)
    print(f"dotenv loaded: {loaded}")

def embed_1():
    three_words = pd.DataFrame({'text':
                    [
                        'joy',
                        'happiness',
                        'potato'
                    ]})
    
    co = cohere.ClientV2(os.environ['COHERE_API_KEY'])
    three_words_emb = co.embed(texts=list(three_words['text']),
                           model='embed-english-v2.0').embeddings
    
    word_1 = three_words_emb[0]
    word_2 = three_words_emb[1]
    word_3 = three_words_emb[2]

    print(len(word_1))
    print(word_1[:100])

def embed_sentence():
    sentences = pd.DataFrame({'text':
        [
        'Where is the world cup?',
        'The world cup is in Qatar',
        'What color is the sky?',
        'The sky is blue',
        'Where does the bear live?',
        'The bear lives in the the woods',
        'What is an apple?',
        'An apple is a fruit',
        ]})
    
    
    with cohere.Client(os.environ['COHERE_API_KEY']) as co:
        emb = co.embed(texts=list(sentences['text']),
                model='embed-english-v2.0').embeddings

    return emb

def reduceDimensonAndPlot(emb):
    X = np.array(emb)   # emb is your embeddings list

    reducer = umap.UMAP(n_components=2, random_state=42)
    X_2d = reducer.fit_transform(X)

    plt.figure(figsize=(10,7))
    plt.scatter(X_2d[:,0], X_2d[:,1], s=10)
    plt.title("Embedding Visualization (UMAP 2D)")
    plt.show()

if __name__ == "__main__" :
    loadAPIKeys()
    # embed_1()
    embedings = embed_sentence()
    reduceDimensonAndPlot(emb=embedings)