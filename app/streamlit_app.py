"""
streamlit_app.py — Simple chat UI for the Recipe Chatbot API.

Run with: streamlit run streamlit_app.py
Make sure the FastAPI server is running on port 8000 first.
"""

import requests
import streamlit as st

API_URL = "http://localhost:8000"

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title = "🍽️ Recipe Chatbot",
    page_icon  = "🍽️",
    layout     = "centered",
)

st.title("🍽️ Indian Recipe Chatbot")
st.caption("Powered by Pinecone + Groq + Redis")

# ── Session state ─────────────────────────────────────────────────────────────
if "messages"   not in st.session_state:
    st.session_state.messages   = []
if "session_id" not in st.session_state:
    st.session_state.session_id = "streamlit_user"

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")

    session_id = st.text_input(
        "Session ID",
        value = st.session_state.session_id,
        help  = "Different session IDs have separate history and favourites"
    )
    st.session_state.session_id = session_id

    st.divider()

    # Show favourites
    st.header("⭐ Favourites")
    if st.button("Refresh Favourites"):
        try:
            resp = requests.get(f"{API_URL}/favourites/{session_id}")
            if resp.status_code == 200:
                favs = resp.json()["favourites"]
                if favs:
                    for fav in favs:
                        st.write(f"• {fav['recipe_name']}")
                        st.caption(f"{fav['cuisine']}, {fav['time']} mins")
                else:
                    st.info("No favourites saved yet")
        except Exception:
            st.error("Could not connect to API")

    st.divider()

    # Clear session
    if st.button("🔄 Clear Chat History", type="secondary"):
        try:
            requests.delete(f"{API_URL}/session/{session_id}")
            st.session_state.messages = []
            st.success("History cleared!")
            st.rerun()
        except Exception:
            st.error("Could not connect to API")

    # Health check
    st.divider()
    if st.button("Check API Status"):
        try:
            resp = requests.get(f"{API_URL}/health")
            if resp.status_code == 200:
                st.success("✅ API is running")
            else:
                st.error("❌ API not ready")
        except Exception:
            st.error("❌ Cannot reach API")

# ── Chat history display ──────────────────────────────────────────────────────
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ── Chat input ────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask me about Indian recipes..."):

    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Call API
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                resp = requests.post(
                    f"{API_URL}/chat",
                    json = {
                        "question"  : prompt,
                        "session_id": st.session_state.session_id,
                    },
                    timeout = 60,
                )

                if resp.status_code == 200:
                    answer = resp.json()["answer"]
                elif resp.status_code == 429:
                    answer = "⚠️ Rate limit reached. Please wait a few minutes and try again."
                else:
                    answer = f"⚠️ Error: {resp.json().get('detail', 'Unknown error')}"

            except requests.exceptions.ConnectionError:
                answer = "❌ Cannot connect to API. Make sure the server is running on port 8000."
            except requests.exceptions.Timeout:
                answer = "⚠️ Request timed out. The server is taking too long to respond."
            except Exception as e:
                answer = f"⚠️ Unexpected error: {str(e)}"

        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})