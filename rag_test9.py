import json
import os
import re
from pathlib import Path
import streamlit as st
import tiktoken
from loguru import logger

from langchain_core.messages import ChatMessage
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    UnstructuredPowerPointLoader,
    TextLoader,
    CSVLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langserve import RemoteRunnable

BASE_DIR = Path(__file__).resolve().parent
HISTORY_FILE = BASE_DIR / "chat_history.json"
UPLOAD_DIR = BASE_DIR / "uploaded_docs"
MAX_HISTORY_TURNS = 4

DEFAULT_LLM_URL = os.getenv(
    "LANGSERVE_LLM_URL",
    "http://127.0.0.1:8000/llm/",
)

DEFAULT_KNOWLEDGE_CANDIDATES = [
    BASE_DIR / "indata_kor.csv",
    BASE_DIR / "indata_kor.jsonl",
    BASE_DIR / "indata_kor.txt",
    BASE_DIR / "indata_kor",
]


def tiktoken_len(text: str) -> int:
    tokenizer = tiktoken.get_encoding("cl100k_base")
    return len(tokenizer.encode(text))


def load_saved_messages():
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
        logger.warning(f"Failed to load history file: {e}")
        return []


def save_messages(messages):
    serialized = [{"role": msg.role, "content": msg.content} for msg in messages]
    HISTORY_FILE.write_text(
        json.dumps(serialized, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def format_history(messages, max_turns=MAX_HISTORY_TURNS) -> str:
    recent = messages[-(max_turns * 2):]
    if not recent:
        return "이전 대화 없음"
    lines = []
    for msg in recent:
        speaker = "사용자" if msg.role in ("user", "human") else "AI"
        lines.append(f"{speaker}: {msg.content}")
    return "\n".join(lines)


def load_single_file(file_path: Path):
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return PyPDFLoader(str(file_path)).load_and_split()
    if suffix == ".docx":
        return Docx2txtLoader(str(file_path)).load_and_split()
    if suffix == ".pptx":
        return UnstructuredPowerPointLoader(str(file_path)).load_and_split()
    if suffix == ".csv":
        return CSVLoader(file_path=str(file_path), encoding="utf-8").load()
    return TextLoader(str(file_path), encoding="utf-8").load_and_split()

@st.cache_data
def load_default_docs():
    for candidate in DEFAULT_KNOWLEDGE_CANDIDATES:
        if candidate.exists() and candidate.is_file():
            try:
                docs = load_single_file(candidate)
                if docs:
                    logger.info(f"Loaded default knowledge file: {candidate}")
                    return docs, candidate.name
            except Exception as e:
                logger.warning(f"Failed to load {candidate}: {e}")
    return [], None


def save_and_load_uploaded_docs(uploaded_files):
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    doc_list = []
    for doc in uploaded_files:
        save_path = UPLOAD_DIR / Path(doc.name).name
        save_path.write_bytes(doc.getvalue())
        logger.info(f"Uploaded {save_path.name}")
        doc_list.extend(load_single_file(save_path))
    return doc_list


def get_text_chunks(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=100,
        length_function=tiktoken_len,
    )
    return text_splitter.split_documents(documents)


@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="jhgan/ko-sroberta-multitask",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


@st.cache_resource
def build_retriever_from_signature(doc_texts_tuple, doc_sources_tuple):
    from langchain_core.documents import Document

    docs = [
        Document(page_content=txt, metadata={"source": src})
        for txt, src in zip(doc_texts_tuple, doc_sources_tuple)
    ]
    chunks = get_text_chunks(docs)
    vectordb = FAISS.from_documents(chunks, get_embeddings())
    return vectordb.as_retriever(search_type="mmr", search_kwargs={"k": 6})


def make_retriever(documents):
    if not documents:
        return None
    texts = tuple(d.page_content for d in documents)
    sources = tuple(str(d.metadata.get("source", "")) for d in documents)
    return build_retriever_from_signature(texts, sources)


def clean_model_output(text: str) -> str:
    for stop_marker in ["\n사용자:", "\n질문:", "\nAI:", "사용자:", "질문:"]:
        if stop_marker in text:
            text = text.split(stop_marker)[0]

    # 같은 짧은 구절이 4번 이상 연속 반복되면 앞부분만 남김
    match = re.search(r"(.{1,12}?)\1{3,}", text)
    if match:
        text = text[: match.start() + len(match.group(1))]

    return text.strip()


def main():
    st.set_page_config(page_title="Custom AI Chatbot", page_icon=":robot_face:")
    st.title("나만의 Custom AI 챗봇 :robot_face:")

    default_docs, default_source = load_default_docs()
    default_retriever = make_retriever(default_docs)

    if "messages" not in st.session_state:
        st.session_state["messages"] = load_saved_messages()

    if "extra_docs" not in st.session_state:
        st.session_state["extra_docs"] = []

    if "retriever" not in st.session_state:
        st.session_state["retriever"] = default_retriever

    if "llm_url" not in st.session_state:
        st.session_state["llm_url"] = DEFAULT_LLM_URL

    with st.sidebar:
        st.subheader("연결 설정")
        llm_url_input = st.text_input(
            "LangServe / Ollama 엔드포인트 URL",
            value=st.session_state["llm_url"],
        )
        st.session_state["llm_url"] = llm_url_input.strip()

        if default_source:
            st.caption(f"기본 지식 파일 연결됨: `{default_source}`")
        else:
            st.caption("기본 지식 파일(`indata_kor`) 미감지")

        uploaded_files = st.file_uploader(
            "추가 문서 업로드",
            type=["pdf", "docx", "pptx", "txt", "csv", "jsonl"],
            accept_multiple_files=True,
        )
        process = st.button("문서 반영하기")

        st.divider()
        st.subheader("대화 기록 관리")
        if st.button("저장된 예전 대화 다시 불러오기"):
            st.session_state["messages"] = load_saved_messages()
            st.rerun()

        if st.button("대화 기록 초기화"):
            st.session_state["messages"] = []
            if HISTORY_FILE.exists():
                HISTORY_FILE.unlink()
            st.rerun()

    if process:
        if not uploaded_files:
            st.sidebar.warning("먼저 파일을 업로드해 주세요.")
        else:
            new_docs = save_and_load_uploaded_docs(uploaded_files)
            st.session_state["extra_docs"].extend(new_docs)
            combined_docs = default_docs + st.session_state["extra_docs"]
            st.session_state["retriever"] = make_retriever(combined_docs)
            st.sidebar.success("기본 지식 + 업로드 문서가 반영되었습니다.")

    for msg in st.session_state.messages:
        st.chat_message(msg.role).write(msg.content)

    def format_docs(docs):
        if not docs:
            return "관련 참고 자료 없음"
        return "\n\n".join(doc.page_content for doc in docs)

    HYBRID_PROMPT_TEMPLATE = """당신은 개발자(장은빈) 정보와 일반 지식을 안내하는 AI입니다.

규칙:
1. 사용자가 '그걸', '방금 말한 거', '이전 내용'처럼 직전 대화를 가리키며 번역이나 후속 설명을 요청하면, '이전 대화'의 가장 최근 AI 답변을 기준으로만 답하고 '참고 자료'의 다른 정보는 꺼내지 마세요.
2. 그 외의 질문 중 개발자(장은빈)나 자료에 관한 질문은 '참고 자료'에 적힌 사실만 바탕으로 답하고, 자료에 없으면 "제공된 자료에 해당 정보가 없습니다."라고만 답하세요.
3. 사용자가 영어·일본어 등 다른 언어를 요청하면 반드시 요청한 언어로 답하세요.
4. 불릿(-, *)이나 목록 형식을 쓰지 말고 1~2문장으로 짧게 답하세요. '사용자:', '질문:', 'AI:' 같은 대화 턴을 이어 쓰지 마세요.

이전 대화:
{chat_history}

참고 자료:
{context}

질문: {question}
답변:"""

    GENERAL_PROMPT_TEMPLATE = """당신은 친절하고 간결한 AI입니다.

규칙:
1. 사용자가 '그걸', '방금 말한 거', '이전 내용'처럼 직전 대화를 가리키며 번역이나 후속 설명을 요청하면, '이전 대화'의 가장 최근 AI 답변을 기준으로만 답하세요.
2. 사용자가 영어·일본어 등 다른 언어를 요청하면 반드시 요청한 언어로 답하세요.
3. 불릿(-, *)이나 목록 형식을 쓰지 말고 1~2문장으로 짧게 답하세요. '사용자:', '질문:', 'AI:' 같은 대화 턴을 이어 쓰지 마세요.

이전 대화:
{chat_history}

질문: {input}
답변:"""

    if user_input := st.chat_input("메시지를 입력해 주세요"):
        history_snapshot = format_history(st.session_state.messages)

        user_msg = ChatMessage(role="user", content=user_input)
        st.session_state.messages.append(user_msg)
        save_messages(st.session_state.messages)
        st.chat_message("user").write(user_input)

        with st.chat_message("assistant"):
            chat_container = st.empty()
            active_retriever = st.session_state.get("retriever")
            chunks = []
            
            # 여기에 넣기 (stream 실행 전)
            if active_retriever is not None:
                retrieved_docs = active_retriever.invoke(user_input)
                with st.expander("검색된 참고 자료 확인"):
                    st.write(f"문서 수: {len(retrieved_docs)}")
                    for i, d in enumerate(retrieved_docs, 1):
                        st.write(f"[{i}] {d.page_content}")
            else:
                st.caption("active_retriever가 None입니다 (문서 미로드).")
            
            try:
                llm = RemoteRunnable(st.session_state["llm_url"],
                                     headers={"ngrok-skip-browser-warning": "true"},)

                if active_retriever is not None:
                    prompt = ChatPromptTemplate.from_template(HYBRID_PROMPT_TEMPLATE)
                    chain = (
                        {
                            "context": active_retriever | format_docs,
                            "question": RunnablePassthrough(),
                            "chat_history": lambda _, h=history_snapshot: h,
                        }
                        | prompt
                        | llm
                        | StrOutputParser()
                    )
                    stream = chain.stream(user_input)
                else:
                    prompt = ChatPromptTemplate.from_template(GENERAL_PROMPT_TEMPLATE)
                    chain = (
                        {
                            "input": RunnablePassthrough(),
                            "chat_history": lambda _, h=history_snapshot: h,
                        }
                        | prompt
                        | llm
                        | StrOutputParser()
                    )
                    stream = chain.stream(user_input)

                for chunk in stream:
                    chunks.append(chunk)
                    cleaned = clean_model_output("".join(chunks))
                    chat_container.markdown(cleaned)

                final_answer = clean_model_output("".join(chunks))
                ai_msg = ChatMessage(role="ai", content=final_answer)
                st.session_state.messages.append(ai_msg)
                save_messages(st.session_state.messages)

            except Exception as e:
                error_msg = f"응답 처리 중 오류가 발생했습니다: {e}"
                chat_container.error(error_msg)
                logger.error(error_msg)


if __name__ == "__main__":
    main()