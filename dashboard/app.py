
import os
import requests
import streamlit as st


# =========================================================
# 1. CONFIGURATION
# =========================================================

def get_api_base_url():
    """Read API URL from Streamlit Secrets or environment."""

    try:
        api_url = st.secrets.get("API_BASE_URL", "")
    except Exception:
        api_url = ""

    if not api_url:
        api_url = os.getenv("API_BASE_URL", "")

    if not api_url:
        api_url = "http://localhost:8000"

    return api_url.strip().rstrip("/")


API = get_api_base_url()

GENERATION_PROVIDER = os.getenv(
    "GENERATION_PROVIDER",
    "gemini"
).upper()


st.set_page_config(
    page_title="AeroIntel | Aerospace Compliance",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. CUSTOM CSS
# =========================================================

st.html("""
<style>

.stApp {
    background-color: #F4F7FB;
}

.block-container {
    max-width: 1450px;
    padding-top: 1.8rem;
    padding-bottom: 3rem;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background-color: #101D35;
}

[data-testid="stSidebar"] * {
    color: #E7EDF7;
}

[data-testid="stSidebar"] hr {
    border-color: #34445F;
}

/* Typography */

h1, h2, h3 {
    color: #14233D;
    font-weight: 700;
}

/* Hero banner */

.hero {
    background: linear-gradient(
        120deg,
        #10213F 0%,
        #173C69 65%,
        #176B91 100%
    );
    padding: 36px;
    border-radius: 18px;
    margin-bottom: 28px;
    color: white;
    box-shadow: 0 8px 24px rgba(16, 33, 63, 0.12);
}

.hero-label {
    color: #8BD8F0;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 12px;
}

.hero h1 {
    color: white;
    font-size: 32px;
    margin-bottom: 10px;
}

.hero p {
    color: #D7E5F5;
    font-size: 14px;
    margin-bottom: 0;
}

/* Section labels */

.section-label {
    color: #64748B;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 8px;
}

/* Answer card */

.answer-label {
    color: #1685B5;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.4px;
    margin-bottom: 12px;
}

/* Metric cards */

.metric-label {
    color: #64748B;
    font-size: 12px;
    font-weight: 600;
}

/* Buttons */

.stButton > button,
.stFormSubmitButton > button {
    border-radius: 9px;
    font-weight: 650;
    min-height: 44px;
}

.stButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"] {
    background: #176B91;
    border-color: #176B91;
}

/* Inputs */

.stTextArea textarea {
    background: white;
    border: 1px solid #D6E0EA;
    border-radius: 10px;
    color: #14233D;
}

/* Expanders */

[data-testid="stExpander"] {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    margin-bottom: 9px;
}

/* Footer */

.footer {
    text-align: center;
    color: #94A3B8;
    font-size: 12px;
    padding-top: 24px;
    border-top: 1px solid #E2E8F0;
    margin-top: 35px;
}

</style>
""")


# =========================================================
# 3. API FUNCTIONS
# =========================================================

@st.cache_data(ttl=10, show_spinner=False)
def check_api_health():
    """Check whether FastAPI is available."""

    try:
        response = requests.get(
            f"{API}/health",
            timeout=15
        )

        return response.ok

    except requests.RequestException:
        return False


def ask_question(question, top_k):
    """Send a question to the RAG backend."""

    response = requests.post(
        f"{API}/ask",
        json={
            "question": question,
            "top_k": top_k
        },
        timeout=240
    )

    response.raise_for_status()

    return response.json()


# =========================================================
# 4. EVIDENCE DISPLAY
# =========================================================

def display_evidence(sources):

    if not sources:
        st.info("No supporting evidence was retrieved.")
        return

    st.markdown(
        '<div class="section-label">RETRIEVED DOCUMENTS</div>',
        unsafe_allow_html=True
    )

    st.subheader("Evidence Library")

    st.caption(
        f"{len(sources)} evidence passages retrieved."
    )

    for index, source in enumerate(sources, start=1):

        filename = source.get(
            "source",
            "Unknown document"
        )

        page = source.get("page", "N/A")

        doc_type = source.get(
            "document_type",
            "UNKNOWN"
        ).upper()

        chunk_id = source.get(
            "chunk_id",
            "N/A"
        )

        with st.expander(
            f"{index:02d}  |  {filename}  |  PDF Page {page}",
            expanded=(index == 1)
        ):

            col1, col2, col3 = st.columns(3)

            with col1:
                st.caption("DOCUMENT TYPE")
                st.markdown(f"**{doc_type}**")

            with col2:
                st.caption("PDF PAGE")
                st.markdown(f"**{page}**")

            with col3:
                st.caption("SOURCE")
                st.markdown(f"**{filename}**")

            st.divider()

            st.markdown("**Extracted passage**")

            st.text(source.get("text", ""))

            st.divider()

            st.caption(f"Chunk ID: {chunk_id}")


# =========================================================
# 5. RESPONSE METRICS
# =========================================================

def display_metrics(result):

    sources = result.get("sources", [])

    citation_data = result.get(
        "citation_validation",
        {}
    )

    citation_count = citation_data.get(
        "citation_count",
        0
    )

    valid = citation_data.get(
        "all_citations_valid",
        False
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Evidence passages",
            len(sources)
        )

    with col2:
        st.metric(
            "Citations resolved",
            citation_count
        )

    with col3:
        st.metric(
            "Citation format",
            "Valid" if valid else "Review"
        )


# =========================================================
# 6. SIDEBAR
# =========================================================

api_healthy = check_api_health()

with st.sidebar:

    st.markdown(
        """
        <div style="padding: 8px 0 22px 0;">
            <div style="font-size: 25px; font-weight: 800;">
                ✈️ AeroIntel
            </div>
            <div style="font-size: 11px; color: #A9BCD5;
                        letter-spacing: 1.5px;">
                AVIATION KNOWLEDGE SYSTEM
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### System Status")

    if api_healthy:
        st.success("API Connected")
    else:
        st.error("API Unavailable")

    st.caption("Backend: FastAPI")
    st.caption("Vector database: Qdrant")
    st.caption(f"Generation: {GENERATION_PROVIDER}")

    st.divider()

    st.markdown("### Retrieval Settings")

    top_k = st.slider(
        "Evidence passages",
        min_value=1,
        max_value=10,
        value=5
    )

    st.caption(
        "Number of evidence passages returned "
        "to the answer-generation stage."
    )

    st.divider()

    st.markdown("### Supported Documents")

    st.markdown("""
    - **AC** — Advisory Circular
    - **AD** — Airworthiness Directive
    - **SAIB** — Special Airworthiness Information Bulletin
    """)

    st.divider()

    st.markdown("### Usage Notice")

    st.warning(
        "Research and educational use only. "
        "Not intended for operational aircraft maintenance, "
        "airworthiness or compliance decisions."
    )


# =========================================================
# 7. HERO HEADER
# =========================================================

st.html("""
<div class="hero">

    <div class="hero-label">
        AI-POWERED AVIATION DOCUMENT INTELLIGENCE
    </div>

    <h1>Aerospace Compliance Assistant</h1>

    <p>
        Search public FAA aviation publications,
        retrieve supporting evidence and generate
        citation-grounded answers using Retrieval-Augmented Generation.
    </p>

</div>
""")


# =========================================================
# 8. QUESTION INPUT
# =========================================================

st.markdown(
    '<div class="section-label">KNOWLEDGE SEARCH</div>',
    unsafe_allow_html=True
)

st.subheader("What would you like to know?")

st.caption(
    "Ask questions about FAA Advisory Circulars, "
    "Airworthiness Directives or SAIB publications."
)

with st.form("question_form"):

    question = st.text_area(
        "Your question",
        placeholder=(
            "Example: Are SAIB recommendations mandatory?\n"
            "Example: What does an Airworthiness Directive require?"
        ),
        height=115,
        max_chars=2000,
        label_visibility="collapsed"
    )

    submit = st.form_submit_button(
        "Search Documents and Generate Answer  →",
        type="primary",
        use_container_width=True
    )


# =========================================================
# 9. PROCESS QUESTION
# =========================================================

if submit:

    if not question.strip():

        st.warning("Please enter a question.")

    elif len(question.strip()) < 3:

        st.warning("Please enter a longer question.")

    elif not api_healthy:

        st.error(
            "API is unavailable. Please try again later."
        )

    else:

        try:

            with st.spinner(
                "Searching FAA documents and generating your answer..."
            ):

                result = ask_question(
                    question.strip(),
                    top_k
                )

            st.session_state["last_result"] = result
            st.session_state["last_question"] = question.strip()

        except requests.Timeout:

            st.error(
                "The request timed out. "
                "The hosted backend may be waking up or processing "
                "the request. Please try again."
            )

        except requests.HTTPError as exc:

            try:
                detail = exc.response.json().get(
                    "detail",
                    str(exc)
                )
            except (ValueError, AttributeError):
                detail = str(exc)

            st.error(f"API error: {detail}")

        except requests.RequestException as exc:

            st.error(
                f"Could not communicate with API: {exc}"
            )

        except Exception as exc:

            st.error(
                f"Unexpected dashboard error: {exc}"
            )


# =========================================================
# 10. DISPLAY RESULTS
# =========================================================

if "last_result" in st.session_state:

    result = st.session_state["last_result"]

    st.divider()

    st.markdown(
        '<div class="section-label">ANALYSIS RESULTS</div>',
        unsafe_allow_html=True
    )

    st.subheader("Generated Response")

    if result.get("blocked"):

        st.error("Request blocked by safety guardrails.")

        st.write(result.get("answer", ""))

    elif result.get("abstained"):

        st.warning("Insufficient Supporting Evidence")

        st.markdown(result.get("answer", ""))

    else:

        with st.container(border=True):

            st.markdown(
                '<div class="answer-label">AI-GENERATED RESPONSE</div>',
                unsafe_allow_html=True
            )

            st.markdown(result.get("answer", ""))

    display_metrics(result)

    validation = result.get(
        "citation_validation",
        {}
    )

    if validation.get("all_citations_valid"):

        st.success(
            "Citation references passed format validation."
        )

    else:

        st.info(
            "Citation references require review. "
            "Format validation does not establish factual support."
        )

    st.divider()

    display_evidence(
        result.get("sources", [])
    )


# =========================================================
# 11. FOOTER
# =========================================================

st.html("""
<div class="footer">

    <strong>
        AeroIntel | Aerospace Compliance RAG Assistant
    </strong>

    <br><br>

    Built with FastAPI · Streamlit · Qdrant · BM25 ·
    FastEmbed · Gemini

    <br><br>

    AI-generated answers may contain errors.
    Always verify evidence against current official FAA publications.

    <br>

    Research and educational use only.

</div>
""")
