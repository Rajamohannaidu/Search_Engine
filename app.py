import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun, DuckDuckGoSearchRun

# ✅ Compatible imports (works across latest LangChain 0.2+)
from langchain.agents.react.agent import create_react_agent
from langchain.agents import AgentExecutor

from langchain import hub
from langchain.callbacks import StreamlitCallbackHandler
from dotenv import load_dotenv
import os

# ---------------- ENV ----------------
load_dotenv()

# ---------------- TOOLS ----------------
arxiv = ArxivQueryRun(
    api_wrapper=ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=200)
)

wiki = WikipediaQueryRun(
    api_wrapper=WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=200)
)

search = DuckDuckGoSearchRun(name="Search")

tools = [search, arxiv, wiki]

# ---------------- UI ----------------
st.title("🔎 LangChain Chat with Search")

st.sidebar.title("Settings")
api_key = st.sidebar.text_input("Enter Groq API Key", type="password")

# ---------------- SESSION ----------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi, I can search Arxiv, Wikipedia, and the web. Ask me anything!"}
    ]

# Display chat history
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# ---------------- CHAT INPUT ----------------
if prompt := st.chat_input("Ask anything..."):

    # Store user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    # Initialize LLM
    llm = ChatGroq(
        groq_api_key=api_key,
        model_name="llama-3.3-70b-versatile",
        streaming=True
    )

    # Pull ReAct prompt
    react_prompt = hub.pull("hwchase17/react")

    # Create agent
    agent = create_react_agent(llm, tools, react_prompt)

    # Create executor
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True
    )

    # ---------------- RESPONSE ----------------
    with st.chat_message("assistant"):
        st_cb = StreamlitCallbackHandler(
            st.container(),
            expand_new_thoughts=False
        )

        response = agent_executor.invoke(
            {"input": prompt},
            callbacks=[st_cb]
        )

        output = response["output"]

        # Save response
        st.session_state.messages.append({
            "role": "assistant",
            "content": output
        })

        st.write(output)