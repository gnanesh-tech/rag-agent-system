import streamlit as st
from app.agent import run_agent

# Page config
st.set_page_config(
    page_title="RAG Agent UI",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 Chat with RAG Agent")
st.markdown("Ask questions based on your uploaded document.")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar (extra feature 🔥)
with st.sidebar:
    st.header("⚙️ Controls")
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
if prompt := st.chat_input("Ask something about your document..."):

    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("🤖 Thinking..."):
            try:
                response = run_agent(prompt)

                # Show response
                st.markdown(response)

                # Save response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response
                })

            except Exception as e:
                st.error(f"❌ Error: {e}")