from langchain_core.prompts import ChatPromptTemplate
from langchain_community.chat_models import ChatLlamaCpp
model = ChatLlamaCpp(
    model_path=r"C:\Users\User\Downloads\tinyllama-1.1b-chat-v1.0.Q2_K.gguf",
    temperature=1,
    max_tokens=200,
    n_ctx=2048,
    verbose=False
)
prompt=ChatPromptTemplate.from_messages ([   ("system", """You are a movie information extractor.
From the movie paragraph, extract:

Director: Name of the director
Summary: A short summary of the movie
Genre: Movie genre

If information is not mentioned, write Unknown.
Use only information supported by the paragraph.
Keep the output in this exact format."""),
    ("human", "Movie paragraph:\n{movie_para}")
])
para=input("enter para")
final_prompt=prompt.invoke({"movie_para":para})
response=model.invoke(final_prompt)
print(response.content)
