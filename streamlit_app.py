# import packages
import streamlit as st
import pandas as pd
import re
from groq import Groq
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Initialize Groq client
try:
    api_key = st.secrets["GROQ_API_KEY"]
    client = Groq(api_key=api_key)
except KeyError:
    st.error("GROQ_API_KEY not found in Streamlit secrets. Please add it to your secrets.toml file.")
    st.stop()

# Load a pre-trained sentence embedding model once
@st.cache_resource
def load_embedding_model():
    # 'all-MiniLM-L6-v2' is a great model for this task. It's fast and effective.
    return SentenceTransformer('all-MiniLM-L6-v2')

embedding_model = load_embedding_model()

# Helper function to clean text
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()
    text = re.sub(r'[^\w\s]', '', text)
    return text

# RAG functions
def create_embeddings(df):
    """Generate and store embeddings for each review."""
    reviews = df["CLEANED_SUMMARY"].tolist()
    # Generate embeddings for all reviews
    embeddings = embedding_model.encode(reviews)
    # Store the embeddings in the session state for later use
    st.session_state["review_embeddings"] = embeddings
    st.session_state["reviews_list"] = reviews

def find_relevant_reviews(query, num_reviews=10):
    """Find the most relevant reviews using semantic search."""
    # Generate embedding for the user's query
    query_embedding = embedding_model.encode([query])[0]
    
    # Calculate cosine similarity between the query and all review embeddings
    similarities = cosine_similarity([query_embedding], st.session_state["review_embeddings"])[0]
    
    # Get the indices of the top N most similar reviews
    top_indices = np.argsort(similarities)[-num_reviews:][::-1]
    
    # Retrieve the actual reviews
    relevant_reviews = [st.session_state["reviews_list"][i] for i in top_indices]
    
    return relevant_reviews

def create_context(relevant_reviews, max_length=1000):
    """Combine relevant reviews into a single context string."""
    context = ""
    for review in relevant_reviews:
        if len(context) + len(review) + 1 > max_length:
            break
        context += review + " "
    return context.strip()

def answer_query_with_context(query, context):
    """Use Groq to answer query with context."""
    if not context:
        return "No relevant reviews were found to answer this question."

    prompt = f"""
    Use the following customer reviews to answer the question. If you can't answer based on the reviews, state that you don't have enough information. Do not make up any information.

    Reviews:
    {context}

    Question: {query}

    Answer:
    """
    
    try:
        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that analyzes customer reviews."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=250,
            temperature=0.1
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error with Groq API call: {str(e)}"

# Streamlit App
st.title("Hello, GenAI! Powered by Groq 🤖")
st.write("This is your Groq-powered data processing and RAG app.")

# Layout two buttons side by side
col1, col2 = st.columns(2)

with col1:
    if st.button("📥 Ingest Dataset"):
        try:
            st.session_state["df"] = pd.read_csv("customer_reviews.csv")
            st.success("Dataset loaded successfully! ✅")
        except FileNotFoundError:
            st.error("Dataset not found. Please ensure 'customer_reviews.csv' is in the same directory.")

with col2:
    if st.button("🧹 Parse Reviews"):
        if "df" in st.session_state and "SUMMARY" in st.session_state["df"].columns:
            st.session_state["df"]["CLEANED_SUMMARY"] = st.session_state["df"]["SUMMARY"].apply(clean_text)
            st.success("Reviews parsed and cleaned! ✨")
            # Generate embeddings immediately after parsing
            with st.spinner("Generating embeddings..."):
                create_embeddings(st.session_state["df"])
            st.success("Embeddings generated! 🧠")
        else:
            st.warning("Please ingest the dataset first and ensure it has a 'SUMMARY' column.")


st.divider()

# Display the dataset if it exists
if "df" in st.session_state:
    st.subheader("🔍 Filter by Product")
    products = ["All Products"] + list(st.session_state["df"]["PRODUCT"].unique())
    product = st.selectbox("Choose a product", products)
    st.subheader(f"📁 Reviews for {product}")

    if product != "All Products":
        filtered_df = st.session_state["df"][st.session_state["df"]["PRODUCT"] == product]
    else:
        filtered_df = st.session_state["df"]
    st.dataframe(filtered_df)
    
    st.divider()

    st.subheader("📊 Sentiment Score by Product")
    if "SENTIMENT_SCORE" in st.session_state["df"].columns:
        grouped = st.session_state["df"].groupby(["PRODUCT"])["SENTIMENT_SCORE"].mean()
        st.bar_chart(grouped)
    else:
        st.warning("The 'SENTIMENT_SCORE' column is not available in the dataset.")
        
        

    st.divider()


    # RAG Query Section
    st.subheader("🔍 Ask Questions About Reviews")
    query = st.text_input("Enter your question about the reviews:")

    if query:
        if "df" in st.session_state and "review_embeddings" in st.session_state:
            # Use semantic search to find relevant reviews
            relevant_reviews = find_relevant_reviews(query)
            context = create_context(relevant_reviews)
            
            answer = answer_query_with_context(query, context)
            
            st.write("**Answer:**")
            st.info(answer)

        else:
            st.warning("Please ingest and parse the dataset first.")