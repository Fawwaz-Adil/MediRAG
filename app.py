import streamlit as st
from rag_engine import answer

st.set_page_config(
    page_title="MediRAG Chatbot",
    page_icon="🏥",
    layout="centered"
)

st.markdown("""
<style>
.stChatMessage { border-radius: 12px; padding: 4px 8px; }
.source-box {
    background-color: #f0f2f6;
    border-left: 4px solid #4CAF50;
    padding: 8px 12px;
    margin: 4px 0;
    border-radius: 4px;
    font-size: 0.85em;
    color: #333;
}
</style>
""", unsafe_allow_html=True)

st.title("🏥 MediRAG — Medical Information Chatbot")
st.caption("Answers retrieved from a small, AI-generated medical reference corpus. Educational demo — always consult a real doctor.")

tab1, tab2 = st.tabs(["👶 Children's Health", "🧑 Adult Wellbeing"])

def chat_interface(category_key, placeholder_text):
    session_key = f"messages_{category_key}"
    if session_key not in st.session_state:
        st.session_state[session_key] = []

    # Display chat history
    for msg in st.session_state[session_key]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "sources" in msg:
                with st.expander("📄 Source chunks used"):
                    for i, chunk in enumerate(msg["sources"], 1):
                        st.markdown(
                            f'<div class="source-box"><b>Chunk {i}:</b> {chunk[:300]}...</div>',
                            unsafe_allow_html=True
                        )

    # Input box
    user_input = st.chat_input(placeholder_text)
    if user_input:
        st.session_state[session_key].append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Searching medical knowledge base..."):
                response_text, sources = answer(user_input, category_key)
            st.markdown(response_text)
            with st.expander("📄 Source chunks used"):
                for i, chunk in enumerate(sources, 1):
                    st.markdown(
                        f'<div class="source-box"><b>Chunk {i}:</b> {chunk[:300]}...</div>',
                        unsafe_allow_html=True
                    )

        st.session_state[session_key].append({
            "role": "assistant",
            "content": response_text,
            "sources": sources
        })

with tab1:
    st.markdown("Ask about **children's health** — illnesses, vaccines, nutrition, development.")
    chat_interface("children", "e.g. What are signs of fever in infants?")

with tab2:
    st.markdown("Ask about **adult wellbeing** — chronic conditions, mental health, nutrition.")
    chat_interface("adult", "e.g. How do I manage high blood pressure?")