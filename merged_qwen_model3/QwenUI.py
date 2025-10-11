import streamlit as st
import requests
import os

st.set_page_config(page_title="ChidiGPT", page_icon="🤖")
st.title("🤖 ChidiGPT")
st.write("Ask anything below...")

# Backend URL
BACKEND_URL = os.environ.get("BACKEND_URL", "https://chidexnj--chidigpt-qwen-backend-serve.modal.run")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Display full chat history
for chat in st.session_state.chat_history:
    st.chat_message("user").markdown(chat["user"])
    st.chat_message("assistant").markdown(chat["assistant"])

def send_to_backend(question: str) -> str:
    try:
        resp = requests.post(BACKEND_URL, json={"question": question}, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        return data.get("response", "[no response]")
    except Exception as e:
        return f"Error contacting backend: {e}"

user_input = st.chat_input("Type your message...")

if user_input:
    st.chat_message("user").markdown(user_input)
    answer = send_to_backend(user_input)
    st.chat_message("assistant").markdown(answer)
    st.session_state.chat_history.append({"user": user_input, "assistant": answer})

# Download chat log
if st.sidebar.button("💾 Download Chat History"):
    if st.session_state.chat_history:
        content = []
        for i, m in enumerate(st.session_state.chat_history, 1):
            content.append(f"{i}. User: {m['user']}\nAssistant: {m['assistant']}\n")
        txt = "\n".join(content)
        st.download_button(
            "Download chat (.txt)",
            txt.encode("utf-8"),
            file_name="ChidiGPT_Chat_History.txt",
            mime="text/plain"
        )
    else:
        st.sidebar.info("No chat history yet.")
