import os
from modules.extraction.preprocessing import DocumentProcessing
from modules.extraction.embedding import Embedding
from modules.retrieval.index.bruteforce import FaissBruteForce
from modules.retrieval.reranker import Reranker
from modules.generator.question_answering import QA_Generator
from flask import Flask, request, jsonify
import time

STORAGE_DIRECTORY = "storage/"
CHUNKING_STRATEGY = 'fixed-length' # or 'sentence'
EMBEDDING_MODEL = 'all-MiniLM-L6-v2'
CHUNK_SIZE = 300
NUM_SENTENCES = 1
OVERLAP_SIZE = 100
METRIC = "cosine"
K = 5
RERANKER_TYPE = "tfidf"

app = Flask(__name__)

chunks = None
# Initialize reranker
reranker = Reranker(type=RERANKER_TYPE)

def chunker():
    """
    1. Parse through all the documents contained in storage directory
    2. Chunk the documents using either a'sentence' and 'fixed-length' chunking strategies (indicated by the CHUNKING_STRATEGY value):
        - The CHUNKING_STRATEGY will configure either fixed chunk or sentence chunking
    3. Store all chunks file names in separate list 
    4. Return all chunks and respective chunk file name
    """
    # Chunk all storage documents
    processing = DocumentProcessing()
    # Parse through all documents
    all_chunks = []
    for file_name in os.listdir(STORAGE_DIRECTORY):
        document_filename = f"{STORAGE_DIRECTORY}{file_name}"
        # Chunk document via chunking strategy
        if CHUNKING_STRATEGY == "fixed-length":
            chunks = processing.fixed_length_chunking(document_filename=document_filename, chunk_size=CHUNK_SIZE, overlap_size=OVERLAP_SIZE)
        elif CHUNKING_STRATEGY == "sentence":
            chunks = processing.sentence_chunking(document_filename=document_filename, num_sentences=NUM_SENTENCES, overlap_size=OVERLAP_SIZE)
        else: 
            return ValueError("Invalid Chunking Strategy")
        # Append chunks into all_chunks
        all_chunks.extend(chunks)
    return all_chunks

def initialize_index():
    """
    1. Parse and Chunk all of storage.
    2. Embed each chunk using Embedding class, using 'all-MiniLM-L6-v2' text embedding model as default.
    3. Store vector embeddings of these chunks in a BruteForce index, along with the chunks as metadata. 
    4. This function should return the FAISS index
    """
    all_chunks, all_chunk_filenames = chunker()
    embedding_model = Embedding(EMBEDDING_MODEL)
    # Encode Chunks
    encoded_chunks = []
    for c in all_chunks: 
        encoded_chunks.append(embedding_model.encode(c))

    # Store vector embeddings in bf FAISS index
    index = FaissBruteForce(dim=len(encoded_chunks[0]), metric=METRIC)
    # Encode chunks as metadata
    index.add_embeddings(encoded_chunks, all_chunks)
    # Return index and filenames of all chunks
    return index, all_chunk_filenames

@app.route("/generate", methods=["POST"])
def generate_answer():
    """
    Generate an answer to a given query by running the retrieval and reranking pipeline.

    This endpoint accepts a POST request with a JSON body containing the "query" field.
    It preprocesses and indexes the corpus if necessary, retrieves top-k relevant documents,
    and uses a language model to generate a final answer.

    Example curl command:
    curl -X POST http://localhost:5000/generate -H "Content-Type: application/json" -d "{\"query\": \"What is the role of antioxidants in green tea?\"}"

    :return: JSON response containing the generated answer.
    """
    # Verify inputs
    content_type = request.headers.get('Content_type')
    if not content_type: 
        # No content type included
        return jsonify({"error": "Content Type not provided as part of request"}), 400
    # Verify content_type is application/json
    if content_type != 'application/json':
        # Wrong type of content type
        return jsonify({"error": "Content Type must be application/json"}), 400
    # Verify query dictionary is present
    data = request.get_json()
    if not data: 
        return jsonify({"error": "Invalid JSON"}), 400
    if 'query' not in data: 
        # No query in dictionary
        return jsonify({"error": "Missing query field"}), 400
    
    # Retrieve the top-k relevant documents
    # Store query
    query = data['query']
    # retrieve docs, indices, and scores via reranker
    docs, _, scores = reranker.rerank(query, chunks, "cosine", K * 2, K)
    # Show the top K scores
    top_docs = docs[:K]
    top_scores = scores[:K]

    # Instantiate Generateor
    API_KEY = os.environ["MISTRAL_API_KEY"]
    generator = QA_Generator(api_key=API_KEY)
    answer = generator.generate_answer(query = query, context = top_docs)

    # Format answer so that each chunk ends with score
    #answer = [f"{top_3_docs[i]} | Score: {top_3_scores[i]}\n" for i in range(len(top_3_docs))]
    # Return closest result
    return jsonify({"answer": answer}), 200

if __name__ == "__main__":
    # Initialize the index with all chunks and metadata
    chunks = chunker()
    app.run(debug=True)



