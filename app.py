import streamlit as st

from src.graph import dugout_app

st.set_page_config(page_title="DugoutAI — Football Analyst", page_icon="⚽", layout="wide")
st.title("⚽ DugoutAI — Multi-Agent RAG Football Analyst")
st.caption("Didukung oleh Groq (Router), IFAB Laws RAG, Top 5 Liga Eropa Stats, DuckDuckGo News, dan Gemini (Pundit).")

if "messages" not in st.session_state:
    st.session_state.messages = []


def render_trace(trace: dict):
    with st.expander("🔍 Dugout Trace", expanded=False):
        agents = trace.get("active_agents", [])
        st.markdown(f"**Agen Aktif:** `{', '.join(agents) if agents else 'Tidak ada'}`")
        if trace.get("routing_reasoning"):
            st.markdown(f"**Alasan Router:** {trace['routing_reasoning']}")
        if trace.get("rules_result"):
            st.markdown("#### 📜 Rules Agent (IFAB Laws)")
            st.markdown(trace["rules_result"])
        if trace.get("stats_result"):
            st.markdown("#### 📊 Stats Agent (Top 5 Liga Eropa CSV)")
            st.markdown(trace["stats_result"])
        if trace.get("news_result"):
            st.markdown("#### 📰 News Agent (DuckDuckGo)")
            st.markdown(trace["news_result"])


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("trace"):
            render_trace(msg["trace"])

if prompt := st.chat_input("Tanyakan aturan IFAB, statistik Top 5 liga Eropa, atau berita bola terbaru..."):
    recent_history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[-6:]
    ]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Menganalisis dari ruang ganti..."):
            result = dugout_app.invoke({"question": prompt, "chat_history": recent_history})
        answer = result.get("final_answer", "Maaf, tidak ada respons yang dihasilkan.")
        trace = {
            "active_agents": result.get("active_agents", []),
            "routing_reasoning": result.get("routing_reasoning", ""),
            "rules_result": result.get("rules_result", ""),
            "stats_result": result.get("stats_result", ""),
            "news_result": result.get("news_result", ""),
        }
        st.markdown(answer)
        render_trace(trace)

    st.session_state.messages.append({"role": "assistant", "content": answer, "trace": trace})
