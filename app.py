
import streamlit as st
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

# LangSmith tracking
os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGSMITH_API_KEY", "")
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "chatbot"


# Prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Please respond to user queries."),
    ("human", "Question: {question}")
])


# Generate response function
def generate_response(question, api_key, model, temperature, max_tokens):

    llm = ChatGroq(
        model=model,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens
    )

    # Create LCEL chain
    chain = prompt | llm | StrOutputParser()

    # Invoke chain
    response = chain.invoke({
        "question": question
    })

    return response


# Streamlit UI
st.title("SIVA CHAT BOT")

st.sidebar.title("Settings")

api_key = st.sidebar.text_input(
    "Enter your Groq API key:",
    type="password"
)

llm = st.sidebar.selectbox(
    "Select AI Model",
    [
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b"
    ]
)

temperature = st.sidebar.slider(
    "Temperature",
    min_value=0.0,
    max_value=1.0,
    value=0.7
)

max_tokens = st.sidebar.slider(
    "Max Tokens",
    min_value=50,
    max_value=400,
    value=150
)

st.write("Come on buddy ask me something...")

user_input = st.text_input("You:")

if st.button("Generate Response"):

    if not api_key:
        st.warning("Please enter your Groq API key.")

    elif not user_input:
        st.warning("Please enter your question.")

    else:
        try:
            with st.spinner("Generating response..."):

                response = generate_response(
                    user_input,
                    api_key,
                    llm,
                    temperature,
                    max_tokens
                )

            st.subheader("AI Response")
            st.write(response)

        except Exception as e:
            st.error(f"Error: {str(e)}")
