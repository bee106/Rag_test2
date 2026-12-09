import json
import re
from pathlib import Path
import streamlit as st
import tiktoken
from loguru import logger

from langchain_core.messages import ChatMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    UnstructuredPowerPointLoader,
    CSVLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langserve import RemoteRunnable

BASE_DIR = Path(__file__).resolve().parent
HISTORY_FILE = BASE_DIR / "chat_history.json"
DEFAULT_CSV_FILE = BASE_DIR / "indata_kor.csv"
DEFAULT_LLM_URL = "https://neon-steam-shortage.ngrok-free.dev/llm/"
MAX_HISTORY_TURNS = 4
DEFAULT_SESSION_ID = "abc123"

LANG_RULES = [
    ("English", r"(영어|english|영문)"),
    ("Japanese", r"(일본어|일어|japanese)"),
    ("Korean", r"(한국어|한글|korean)"),
]
LANG_UNION_PATTERN = r"(?:영어|english|영문|일본어|일어|japanese|한국어|한글|korean)"
PREV_ANSWER_REF_PATTERN = (
    r"^(?:위의?|위|이전|직전|방금|앞(?:의|쪽)?)\s*"
    r"(?:답변|대답|말|내용|문장|결과|것|거)$"
)
GENERIC_PRONOUN_PATTERN = (
    r"^(?:그거|그것|이거|이것|저거|저것|"
    r"방금\s*말|이전\s*말|앞\s*말|방금\s*거|이전\s*거)$"
)


def tiktoken_len(text):
    tokenizer = tiktoken.get_encoding("cl100k_base")
    tokens = tokenizer.encode(text)
    return len(tokens)


def load_history_file():
    if not HISTORY_FILE.exists():
        return []
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        return [
            ChatMessage(role=item["role"], content=item["content"])
            for item in data
            if "role" in item and "content" in item
        ]
    except Exception as e:
        logger.warning(f"히스토리 불러오기 실패: {e}")
        return []


def save_history_file(messages):
    serialized = [{"role": msg.role, "content": msg.content} for msg in messages]
    HISTORY_FILE.write_text(
        json.dumps(serialized, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def format_history_messages(messages, max_turns=MAX_HISTORY_TURNS):
    if not messages:
        return "이전 대화 없음"
    recent = list(messages)[-(max_turns * 2):]
    if not recent:
        return "이전 대화 없음"
    lines = []
    for msg in recent:
        msg_type = getattr(msg, "type", None) or getattr(msg, "role", "")
        role_name = "사용자" if msg_type in ("user", "human") else "AI"
        lines.append(f"{role_name}: {msg.content}")
    return "\n".join(lines)


def get_session_history(session_ids: str) -> BaseChatMessageHistory:
    if session_ids not in st.session_state["store"]:
        history = ChatMessageHistory()
        for msg in st.session_state.get("messages", [])[-(MAX_HISTORY_TURNS * 2):]:
            if msg.role in ("user", "human"):
                history.add_user_message(msg.content)
            else:
                history.add_ai_message(msg.content)
        st.session_state["store"][session_ids] = history
    return st.session_state["store"][session_ids]


def _match_target_lang(text: str, recent_messages=None):
    for lang, lang_pat in LANG_RULES:
        if re.search(lang_pat, text, re.IGNORECASE):
            return lang

    if recent_messages and re.search(r"(그럼|그거|방금|이전|앞에|위의?)", text, re.IGNORECASE):
        for msg in reversed(list(recent_messages)[-4:]):
            if getattr(msg, "role", "") in ("user", "human"):
                for lang, lang_pat in LANG_RULES:
                    if re.search(lang_pat, msg.content, re.IGNORECASE):
                        return lang
    return None


def _has_translation_intent(text: str) -> bool:
    return bool(
        re.search(
            r"(?:번역|통역|바꿔\s*줘|바꿔줘|바꾸면|변경\s*해\s*줘|변경해줘|변경|해\s*줘|해줘|해\s*주면|하면)",
            text,
            re.IGNORECASE,
        )
    )


def _clean_explicit_target(raw_target: str) -> str:
    cleaned = raw_target.strip()
    cleaned = re.sub(r"^(?:아니+|음+|글쎄+|어+|그냥+|잠깐+)\s+", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip("\"'“”‘’")
    cleaned = re.sub(r"(?:을|를|은|는|이|가|와|과|도)\s*$", "", cleaned)
    cleaned = re.sub(r"\s*번역\s*$", "", cleaned)
    return cleaned.strip()


def _is_reference_to_previous(candidate: str) -> bool:
    if not candidate:
        return True
    if re.fullmatch(PREV_ANSWER_REF_PATTERN, candidate):
        return True
    if re.fullmatch(GENERIC_PRONOUN_PATTERN, candidate):
        return True
    return False


def extract_translation_request(user_input: str, recent_messages=None):
    """
    반환값: (target_lang, explicit_target_text)
    - 번역 요청이 아니면 (None, None)
    - 번역 요청이지만 대상이 명시되지 않았으면 (target_lang, None) -> 직전 AI 답변 사용
    - 대상이 명시되었으면 (target_lang, explicit_target_text) -> 해당 텍스트 번역
    """
    text = user_input.strip()
    if not text or len(text) > 120:
        return None, None

    target_lang = _match_target_lang(text, recent_messages)

    if not target_lang:
        if re.search(PREV_ANSWER_REF_PATTERN, text) or (
            _has_translation_intent(text)
            and re.search(r"(?:위|이전|직전|방금|그거|그것|이거|이것|답변|대답|말|내용)", text)
        ):
            target_lang = "English"
        else:
            return None, None

    # 패턴 1: "<대상>을/를/은/는/도/공백 일본어로/영어로 ..."
    m1 = re.search(
        rf"^(?:아니+\s+)?(.+?)(?:을|를|은|는|도|\s+)\s*{LANG_UNION_PATTERN}(?:로|으로)?\s*(?:변경\s*해\s*줘|변경해줘|변경|해\s*주면|하면|해\s*줘|해줘|말해\s*줘|말해줘|바꿔\s*줘|바꿔줘|바꾸면|번역\s*해\s*줘|번역해줘|번역|표현|뜻|뭐야|뭐예요|뭐임|인가요|일까|\?)*\s*$",
        text,
        re.IGNORECASE,
    )
    if m1:
        candidate = _clean_explicit_target(m1.group(1))
        if _is_reference_to_previous(candidate):
            return target_lang, None
        return target_lang, candidate

    # 패턴 2: "일본어로/영어로 <대상> (번역/변경/해줘/말해줘/뭐야/뜻)"
    m2 = re.search(
        rf"^{LANG_UNION_PATTERN}(?:로|으로)?\s+(.+?)\s*(?:변경\s*해\s*줘|변경해줘|변경|번역\s*해\s*줘|번역해줘|번역|해\s*줘|해줘|말해\s*줘|말해줘|바꿔\s*줘|바꿔줘|뜻|뭐야|뭐예요|\?)*\s*$",
        text,
        re.IGNORECASE,
    )
    if m2:
        candidate = _clean_explicit_target(m2.group(1))
        if _is_reference_to_previous(candidate):
            return target_lang, None
        if not re.fullmatch(
            r"(?:하면|해\s*주면|해\s*줘|해줘|바꿔\s*줘|바꿔줘|번역\s*해\s*줘|번역해줘|번역|말해\s*줘|말해줘|변경\s*해\s*줘|변경해줘|변경)",
            candidate,
        ):
            return target_lang, candidate

    # 패턴 3: 단순 번역 요청 ("위 답변을 번역해줘", "일본어로 하면?", "영어로 변경해줘" 등)
    if (
        _has_translation_intent(text)
        or re.search(rf"{LANG_UNION_PATTERN}\s*번역", text, re.IGNORECASE)
        or re.fullmatch(rf"\s*{LANG_UNION_PATTERN}\s*[?.!~]*\s*", text, re.IGNORECASE)
    ):
        return target_lang, None

    return None, None


def expand_retrieval_query(question: str) -> str:
    """'주소' 질문 시 '집주소/거주지' 문맥도 함께 검색되도록 확장"""
    expanded = question
    if re.search(r"(?<!집)주소", expanded):
        expanded = f"{expanded} 집주소 거주지"
    return expanded


def get_last_ai_message(messages) -> str:
    for msg in reversed(messages):
        if msg.role not in ("user", "human") and msg.content.strip():
            return msg.content.strip()
    return ""


def clean_model_output(text: str, is_translation: bool = False) -> str:
    for stop_word in (
        "\nQuestion:",
        "Question:",
        "\n사용자:",
        "\nHuman:",
        "\nText:",
        "Text:",
        "\nSource text:",
        "Source text:",
        "당신은 동서울대학교",
    ):
        if stop_word in text:
            text = text.split(stop_word)[0]

    cleaned = text.strip().strip("\"'“”‘’")
    if is_translation:
        cleaned = cleaned.splitlines()[0].strip() if cleaned else ""
        cleaned = re.sub(r"[.。]+$", "", cleaned).strip()
    return cleaned


@st.cache_data
def load_default_csv_docs():
    if DEFAULT_CSV_FILE.exists() and DEFAULT_CSV_FILE.is_file():
        for enc in ("utf-8", "utf-8-sig", "cp949"):
            try:
                docs = CSVLoader(file_path=str(DEFAULT_CSV_FILE), encoding=enc).load()
                logger.info(
                    f"Loaded default CSV ({enc}): {DEFAULT_CSV_FILE.name}"
                    f" ({len(docs)} rows)"
                )
                return docs
            except Exception as e:
                logger.warning(f"CSV 로드 시도 실패 ({enc}): {e}")
    return []


def get_text(docs):
    doc_list = []
    for doc in docs:
        file_name = Path(doc.name).name
        with open(file_name, "wb") as file:
            file.write(doc.getvalue())
            logger.info(f"Uploaded {file_name}")
        if file_name.endswith(".pdf"):
            loader = PyPDFLoader(file_name)
            documents = loader.load_and_split()
        elif file_name.endswith(".docx"):
            loader = Docx2txtLoader(file_name)
            documents = loader.load_and_split()
        elif file_name.endswith(".pptx"):
            loader = UnstructuredPowerPointLoader(file_name)
            documents = loader.load_and_split()
        else:
            continue
        doc_list.extend(documents)
    return doc_list


def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=100,
        length_function=tiktoken_len,
    )
    return text_splitter.split_documents(text)


@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="intfloat/multilingual-e5-small",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_retriever_from_docs(documents):
    if not documents:
        return None
    text_chunks = get_text_chunks(documents)
    vectorstore = FAISS.from_documents(text_chunks, get_embeddings())
    return vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 4})


def format_docs(docs):
    if not docs:
        return "관련 참고 자료 없음"
    return "\n\n".join(doc.page_content for doc in docs)


def main():
    st.set_page_config(page_title="Streamlit_remote_RAG", page_icon=":four_leaf_clover:")
    st.title("장은빈의 AI :red[_RAG_test2] :four_leaf_clover:")

    default_csv_docs = load_default_csv_docs()

    if "messages" not in st.session_state:
        st.session_state["messages"] = load_history_file()

    if "store" not in st.session_state:
        st.session_state["store"] = dict()

    if "uploaded_docs" not in st.session_state:
        st.session_state["uploaded_docs"] = []

    if "retriever" not in st.session_state:
        st.session_state["retriever"] = build_retriever_from_docs(default_csv_docs)

    def print_history():
        for msg in st.session_state.messages:
            st.chat_message(msg.role).write(msg.content)

    def add_history(role, content):
        st.session_state.messages.append(ChatMessage(role=role, content=content))
        save_history_file(st.session_state.messages)

    with st.sidebar:
        llm_url = st.text_input("LangServe ngrok URL", value=DEFAULT_LLM_URL).strip()
        if default_csv_docs:
            st.caption(f"기본 CSV 연결됨: `{DEFAULT_CSV_FILE.name}`")
        else:
            st.caption("`indata_kor.csv` 미감지 (업로드 문서만 사용 가능)")

        uploaded_files = st.file_uploader(
            "Upload your file",
            type=["pdf", "docx", "pptx"],
            accept_multiple_files=True,
        )
        process = st.button("Process")

        if st.button("대화 기록 초기화"):
            st.session_state["messages"] = []
            st.session_state["store"] = dict()
            if HISTORY_FILE.exists():
                HISTORY_FILE.unlink()
            st.rerun()

    if process:
        if not uploaded_files:
            st.sidebar.warning("먼저 파일을 업로드해 주세요.")
        else:
            new_docs = get_text(uploaded_files)
            st.session_state["uploaded_docs"] = new_docs
            combined_docs = default_csv_docs + st.session_state["uploaded_docs"]
            st.session_state["retriever"] = build_retriever_from_docs(combined_docs)
            st.sidebar.success("기본 CSV + 업로드 문서 반영 완료!")

    RAG_PROMPT_TEMPLATE = """당신은 동서울대학교 컴퓨터소프트웨어과에 다니는 장은빈의 커스텀 AI 입니다.
규칙:
1. 반드시 사용자가 질문한 언어(한국어, 영어, 일본어 등)로 답하세요.
2. 장은빈에 관한 질문은 Context와 이전 대화를 바탕으로 핵심만 짧게 답하고, 없는 정보는 "모르겠습니다."라고만 답하세요.
   ('주소' 질문은 Context의 '집주소' 또는 거주지 정보와 연결해 답하세요.)
3. 일반 상식 질문에는 변명이나 긴 문장 없이 핵심 정답만 아주 짧게 답하세요. (예: "일본의 수도는?" -> "도쿄")

이전 대화:
{chat_history}

Context:
{context}

Question: {question}
Answer:"""

    TRANSLATE_PROMPT_TEMPLATE = """Extract ONLY the core answer word or short phrase from the text below, and output it in {target_lang}.
Do NOT translate a full sentence or repeat the whole statement. Output ONLY the short core answer (1~2 words), with no explanations or punctuation.
Example concept: if the text says "이탈리아의 수도는 로마입니다" and target language is English -> output only "Rome".

Text: {target_text}
Core answer ({target_lang}):"""

    GENERAL_PROMPT_TEMPLATE = """당신은 친절하고 간결한 AI 입니다.
사용자가 질문한 언어로 핵심만 짧게 답하세요.

이전 대화:
{chat_history}

Question: {input}
Answer:"""

    print_history()

    if user_input := st.chat_input("메세지를 입력해 주세요"):
        st.chat_message("user").write(user_input)

        with st.chat_message("assistant"):
            llm = RemoteRunnable(
                llm_url or DEFAULT_LLM_URL,
                headers={"ngrok-skip-browser-warning": "true"},
            )
            chat_container = st.empty()
            chunks = []
            active_retriever = st.session_state.get("retriever")
            config = {"configurable": {"session_id": DEFAULT_SESSION_ID}}

            target_lang, explicit_target = extract_translation_request(
                user_input, st.session_state["messages"]
            )
            session_history = get_session_history(DEFAULT_SESSION_ID)
            last_ai_text = get_last_ai_message(st.session_state["messages"])
            text_to_translate = explicit_target or last_ai_text

            if target_lang and text_to_translate:
                translate_prompt = ChatPromptTemplate.from_template(TRANSLATE_PROMPT_TEMPLATE)
                translate_chain = translate_prompt | llm | StrOutputParser()
                stream = translate_chain.stream(
                    {
                        "target_lang": target_lang,
                        "target_text": text_to_translate,
                    }
                )
                for chunk in stream:
                    chunks.append(str(chunk))
                    chat_container.markdown(
                        clean_model_output("".join(chunks), is_translation=True)
                    )

                final_text = clean_model_output("".join(chunks), is_translation=True)
                session_history.add_user_message(user_input)
                session_history.add_ai_message(final_text)
            elif active_retriever is not None:
                prompt1 = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)
                rag_chain = (
                    RunnablePassthrough.assign(
                        context=lambda x: format_docs(
                            active_retriever.invoke(expand_retrieval_query(x["question"]))
                        ),
                        chat_history=lambda x: format_history_messages(x.get("history", [])),
                    )
                    | prompt1
                    | llm
                    | StrOutputParser()
                )
                chain_with_memory = RunnableWithMessageHistory(
                    rag_chain,
                    get_session_history,
                    input_messages_key="question",
                    history_messages_key="history",
                )
                stream = chain_with_memory.stream({"question": user_input}, config=config)
                for chunk in stream:
                    chunks.append(str(chunk))
                    chat_container.markdown(clean_model_output("".join(chunks)))

                final_text = clean_model_output("".join(chunks))
            else:
                prompt2 = ChatPromptTemplate.from_template(GENERAL_PROMPT_TEMPLATE)
                chain = (
                    RunnablePassthrough.assign(
                        chat_history=lambda x: format_history_messages(x.get("history", [])),
                    )
                    | prompt2
                    | llm
                    | StrOutputParser()
                )
                chain_with_memory = RunnableWithMessageHistory(
                    chain,
                    get_session_history,
                    input_messages_key="input",
                    history_messages_key="history",
                )
                stream = chain_with_memory.stream({"input": user_input}, config=config)
                for chunk in stream:
                    chunks.append(str(chunk))
                    chat_container.markdown(clean_model_output("".join(chunks)))

                final_text = clean_model_output("".join(chunks))

            add_history("user", user_input)
            add_history("ai", final_text)


if __name__ == "__main__":
    main()
