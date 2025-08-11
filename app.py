import streamlit as st
import pinecone
from sentence_transformers import SentenceTransformer
import re

# Initialize Pinecone client
pc = pinecone.Pinecone(api_key="pcsk_5Ls1tm_HbngnRCTtcV1t4aRBb9yvZiQx5j8r2KVc2SysfintLJ1XBDZQAkSQxzPx8ZuaY6")

# Connect to the Pinecone index
index = pc.Index("resume-search")

# Load the embedding model
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

def extract_top_k(query):
    """Extracts the number of resumes requested from the query."""
    match = re.search(r'top\s*(\d+)', query, re.IGNORECASE)
    return int(match.group(1)) if match else 5  # Default to 5 if no number found

def search_resumes(query):
    """Searches resumes in Pinecone based on the query."""
    
    # Extract dynamic top_k value
    top_k = extract_top_k(query)
    
    # Convert query into an embedding
    query_vector = model.encode(query).tolist()

    # Search in Pinecone
    results = index.query(vector=query_vector, top_k=top_k, include_metadata=True)

    # Prepare result list
    result_texts = []
    for match in results['matches']:
        result_texts.append(f"*Score:* {match['score']:.4f}\n*Resume Snippet:* {match['metadata']['text'][:300]}...\n")
    
    return result_texts

# Streamlit UI
st.title("🔍 Resume Search Engine")
st.write("Enter a query to find resumes related to a specific job role.")

# User Input
user_query = st.text_input("Enter your search query (e.g., 'Give me top 3 resumes for Data Science job')")

# Search Button
if st.button("Search"):
    if user_query:
        st.subheader("Search Results:")
        results = search_resumes(user_query)
        for res in results:
            st.markdown(res)
    else:
        st.warning("Please enter a query.")