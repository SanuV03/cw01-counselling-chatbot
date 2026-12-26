"""CampusCare interface. Run with: streamlit run app.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import chat  # noqa: E402
import config  # noqa: E402
import ontology_engine as oe  # noqa: E402
import pipeline  # noqa: E402
import safety  # noqa: E402
from ingest import read_document  # noqa: E402

LABELS = {
    "general_guidance": ("General guidance", "blue"),
    "institutional_info": ("University information", "violet"),
    "national_service": ("National service", "red"),
}
STARTERS = {
    "📚 Study planning": "How can I plan my study and remember what I learn?",
    "📝 Exam stress": "My heart races before every exam. What can I do?",
    "🏠 Settling in": "I feel lonely since moving into the hostel",
    "🤝 Find support": "How do I reach the counselling service?",
}

st.set_page_config(page_title="CampusCare", page_icon="🎓", layout="wide")
st.markdown(
    """<style>
    .block-container {max-width: 1050px; padding-top: 4rem;}
    .hero {background: linear-gradient(120deg, #283593, #00838F); color: white;
           padding: 1.4rem 1.8rem; border-radius: 16px; margin-bottom: 1rem;}
    .hero h1 {color: white; margin: 0; padding: 0; font-size: 1.9rem;}
    .hero p {margin: .35rem 0 0; opacity: .92;}
    </style>""",
    unsafe_allow_html=True,
)

st.session_state.setdefault("history", [])
st.session_state.setdefault("memory", {})


@st.cache_data
def documents():
    return [read_document(p)[0] for p in sorted(config.KB_DIR.glob("*.md"))]


def badge(source_type):
    text, colour = LABELS.get(source_type, (source_type, "gray"))
    return f":{colour}-background[{text}]"


with st.sidebar:
    st.markdown("## 🎓 CampusCare")
    page = st.radio("Menu", ["💬 Chat", "⚖️ Compare", "🧠 Knowledge map"])
    mode = st.radio("Chat retrieval mode", ["ontology", "ordinary"],
                    format_func=lambda m: f"{m.title()} RAG")
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.history.clear()
        st.session_state.memory.clear()
    st.divider()
    st.caption(f"**Model** {config.LLM_MODEL} (local)\n\n"
               f"**Documents** {len(documents())}\n\n"
               "**Privacy** chats are not saved to disk")

st.markdown(
    '<div class="hero"><h1>CampusCare</h1>'
    "<p>Study and wellbeing information for undergraduates, answered from cited sources "
    "by a model running on this computer.</p></div>",
    unsafe_allow_html=True,
)
st.caption("⚠️ Not a counsellor. It cannot diagnose or contact anyone. In immediate "
           "danger seek urgent help or call **1926**. Do not type names or ID numbers.")


def show(reply):
    if reply["type"] == "safety":
        st.error(reply["answer"], icon="🆘")
        return
    st.markdown(reply["answer"])
    if reply["type"] != "answer":
        return
    for referral in reply["referrals"]:
        st.warning(f"**Suggested support: {referral['name']}**  \n{referral['detail']}",
                   icon="🤝")
    for n, hit in enumerate(reply["hits"], start=1):
        m = hit["meta"]
        with st.container(border=True):
            st.markdown(f"**[{n}] [{m['title']}]({m['url']})**  \n"
                        f"{badge(m['source_type'])} {m['publisher']}")
    with st.expander("🔍 How this answer was produced"):
        one, two = st.tabs(["Ontology", "Retrieved passages"])
        with one:
            info = reply["ontology"]
            if info:
                st.write("**Concerns:**", ", ".join(info["concerns"]) or "none")
                st.write("**Related:**", ", ".join(info["related"]) or "none")
                st.write("**Linked documents:**", ", ".join(info["documents"]) or "none")
            else:
                st.write("Ordinary mode does not use the ontology.")
        with two:
            for hit in reply["hits"]:
                st.markdown(f"**{hit['id']}** · similarity {hit['score']:.3f} · "
                            f"ontology-linked: {'yes' if hit['linked'] else 'no'}")
                st.text(hit["text"])
    st.caption(f"Answered in {reply['seconds']} s · best similarity {reply['best']:.3f}")


def chat_page():
    picked = None
    welcome = st.empty()
    if not st.session_state.history:
        with welcome.container():
            st.markdown("#### What would you like help with?")
            for column, (label, question) in zip(st.columns(len(STARTERS)), STARTERS.items()):
                if column.button(label, use_container_width=True):
                    picked = question
    for item in st.session_state.history:
        with st.chat_message(item["role"]):
            if item["role"] == "user":
                st.markdown(item["text"])
            else:
                show(item["reply"])
    message = st.chat_input("Ask about study, exams, settling in or support") or picked
    if message:
        welcome.empty()
        st.session_state.history.append({"role": "user", "text": message})
        with st.chat_message("user"):
            st.markdown(message)
        with st.chat_message("assistant"):
            with st.spinner("Searching sources and writing an answer..."):
                reply = chat.respond(message, st.session_state.memory, mode)
            show(reply)
        st.session_state.history.append({"role": "assistant", "reply": reply})


def compare_page():
    st.subheader("Ordinary vs ontology-enhanced retrieval")
    st.caption("Retrieval and referrals only. The language model is not called.")
    query = st.text_input("Student query",
                          "I failed a module and I cannot keep up with lectures")
    if not st.button("Compare", type="primary"):
        return
    risk = safety.check(query)
    if risk:
        st.error(safety.MESSAGES[risk], icon="🆘")
        return
    for column, name in zip(st.columns(2), ["ordinary", "ontology"]):
        hits, info, _ = pipeline.retrieve(query, name)
        with column:
            st.markdown(f"#### {name.title()} RAG")
            if info:
                st.write("**Concerns:**", ", ".join(info["concerns"]) or "none")
                for r in info["referrals"]:
                    st.warning(f"**Referral:** {r['name']}")
            if not hits:
                st.info("Not enough evidence: it would abstain.")
            for hit in hits:
                with st.container(border=True):
                    st.markdown(f"**{hit['id']}** · {hit['score']:.3f}  \n{hit['meta']['title']}")


def map_page():
    st.subheader("Ontology knowledge map")
    st.caption("Drawn live from counselling.ttl after reasoning.")
    graph, cc = oe.load(), oe.CC
    title = lambda uri: str(graph.value(uri, cc.title))
    concerns = {title(c): c for c in oe.concerns()}
    concern = concerns[st.selectbox("Concern", sorted(concerns))]
    lines = ['digraph G { rankdir=LR; node [shape=box, style="rounded,filled", '
             'fontname="Arial", fillcolor="#E8EAF6"]; edge [fontname="Arial", fontsize=10];',
             f'"{title(concern)}" [fillcolor="#3949AB", fontcolor=white];']
    for predicate, label, colour in ((cc.relatedTo, "relatedTo", "#E0F2F1"),
                                     (cc.supportedBy, "supportedBy", "#FFF8E1"),
                                     (cc.requiresReferral, "requiresReferral", "#FFEBEE")):
        for other in graph.objects(concern, predicate):
            if other == concern:
                continue
            lines.append(f'"{title(other)}" [fillcolor="{colour}"]; '
                         f'"{title(concern)}" -> "{title(other)}" [label="{label}"];')
    st.graphviz_chart("\n".join(lines) + "}")
    st.subheader("Knowledge base")
    st.dataframe(
        [{"ID": d["doc_id"], "Title": d["title"], "Type": LABELS[d["source_type"]][0],
          "Publisher": d["publisher"]} for d in documents()],
        hide_index=True, use_container_width=True)


{"💬 Chat": chat_page, "⚖️ Compare": compare_page, "🧠 Knowledge map": map_page}[page]()
