
import streamlit as st
from langchain_community.chat_models import ChatLlamaCpp
from langchain_core.prompts import ChatPromptTemplate

st.set_page_config(
    page_title="CineMind AI",
    page_icon="🎬",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.stApp {
    background-color: #0b0b16;
    color: white;
}
h1 {
    color: #a78bfa;
    text-align: center;
}
h2, h3 {
    color: #c4b5fd;
}
.stTextArea textarea {
    background-color: #151526;
    color: white;
    border-radius: 10px;
}
.stButton button {
    background: linear-gradient(90deg, #7c3aed, #a855f7);
    color: white;
    border-radius: 10px;
    width: 100%;
    border: none;
}
</style>
""", unsafe_allow_html=True)


# Load model
@st.cache_resource
def load_model():
    return ChatLlamaCpp(
        model_path=r"C:\Users\User\Downloads\tinyllama-1.1b-chat-v1.0.Q2_K.gguf",
        temperature=0.1,
        max_tokens=300,
        n_ctx=2048,
        verbose=False
    )

model = load_model()


# Prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", """
    You are a movie information extraction expert.
    Extract information ONLY from the paragraph.
    Never invent information.
    If information is missing, write Not Mentioned.
    """),
    ("human", """
    Extract these details:

    1. Movie Name
    2. Director Name
    3. Movie Genre
    4. Movie Summary

    Movie Paragraph:
    {para}
    """)
])


# Main interface
st.title("🎬 CineMind AI")

st.markdown(
    "<p style='text-align:center;color:#9999b5;'>"
    "AI Powered Movie Information Extractor"
    "</p>",
    unsafe_allow_html=True
)

st.divider()

st.subheader("📝 Enter Movie Paragraph")

para = st.text_area(
    "Movie Description",
    height=200,
    placeholder="Paste your movie paragraph here..."
)

if st.button(" Extract Movie Information"):

    if para.strip():

        with st.spinner("Analyzing movie information..."):

            messages = prompt.invoke({"para": para})
            response = model.invoke(messages)

        st.success("Extraction completed!")

        st.subheader("🎥 Movie Information")
        st.markdown(response.content)

    else:
        st.warning("Please enter a movie paragraph.")

st.divider()

st.markdown(
    "<p style='text-align:center;color:gray;'>"
    "Powered by TinyLlama & LangChain | CineMind AI"
    "</p>",
    unsafe_allow_html=True
)
