import streamlit as st
import os
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.schema import Document

# API Key
GROQ_API_KEY = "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"

st.set_page_config(page_title="RS InfoHub RAG", page_icon="🇬🇪")


# 1. ფაილების მომზადება (სამი სხვადასხვა დოკუმენტი)
def load_local_documents():
    # რეალურ პროექტში აქ შეგიძლიათ .txt ან .pdf ფაილები გქონდეთ
    docs = [
        Document(
            page_content="დამატებული ღირებულების გადასახადის (დღგ) განაკვეთი საქართველოში შეადგენს 18 პროცენტს. დღგ-ის გადამხდელად რეგისტრაცია სავალდებულოა, თუ ბრუნვა აღემატება 100,000 ლარს.",
            metadata={"source": "საგადასახადო_კოდექსი_მუხლი_157.txt"}),
        Document(
            page_content="მცირე ბიზნესის სტატუსი შეიძლება მიენიჭოს ფიზიკურ პირს, რომლის კალენდარული წლის განმავლობაში მიღებული ერთობლივი შემოსავალი არ აღემატება 500,000 ლარს.",
            metadata={"source": "მცირე_ბიზნესის_რეგულაციები.txt"}),
        Document(
            page_content="საქონლის დეკლარირება და საბაჟო პროცედურები ხორციელდება დეკლარაციის წარდგენით. საბაჟო გამშვები პუნქტები მუშაობენ 24-საათიან რეჟიმში.",
            metadata={"source": "საბაჟო_ადმინისტრირება.txt"})
    ]
    return docs


# 2. RAG სისტემის აწყობა
@st.cache_resource
def setup_rag():
    # ქართული ენის მხარდაჭერა (Multilingual Embeddings)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

    # დოკუმენტების დაყოფა Chunk-ებად
    raw_docs = load_local_documents()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)
    split_docs = text_splitter.split_documents(raw_docs)

    # ვექტორული ბაზა (FAISS)
    vectorstore = FAISS.from_documents(split_docs, embeddings)

    # LLM (Groq Llama 3)
    llm = ChatGroq(groq_api_key=GROQ_API_KEY, model_name="llama3-70b-8192", temperature=0)

    # პრომპტი ქართულად + წყაროს მითითება
    template = """შენ ხარ საგადასახადო/საბაჟო ასისტენტი. უპასუხე კითხვას მხოლოდ კონტექსტზე დაყრდნობით.

    კონტექსტი: {context}

    კითხვა: {question}

    პასუხი ჩამოაყალიბე გარკვევით. ბოლოში აუცილებლად მიუთითე:
    1. კონკრეტული ფაილი, საიდანაც არის ინფორმაცია (Source).
    2. სავალდებულო ტექსტი: "პასუხი მომზადებულია საინფორმაციო და მეთოდოლოგიური ჰაბზე განთავსებული დოკუმენტების მიხედვით (საგადასახადო და საბაჟო ადმინისტრირებასთან დაკავშირებული დოკუმენტები და ინფორმაცია ერთ სივრცეში) - https://infohub.rs.ge/ka"
    """

    prompt = PromptTemplate(template=template, input_variables=["context", "question"])

    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(),
        return_source_documents=True,  # ეს აუცილებელია წყაროს საჩვენებლად
        chain_type_kwargs={"prompt": prompt}
    )


# 3. ინტერფეისი
st.title("🇬🇪 RS InfoHub - RAG აგენტი")
st.info("აგენტი იყენებს 3 სხვადასხვა დოკუმენტს და ყოფს მათ Chunk-ებად.")

rag_chain = setup_rag()
user_query = st.text_input("დასვით კითხვა (მაგ: რა არის დღგ-ს განაკვეთი? ან მცირე ბიზნესის ბრუნვა?):")

if user_query:
    with st.spinner("პასუხი იძებნება..."):
        result = rag_chain.invoke(user_query)

        st.subheader("პასუხი:")
        st.write(result["result"])

        # წყაროების ჩვენება ცალკე
        with st.expander("იხილეთ გამოყენებული წყარო"):
            for doc in result["source_documents"]:
                st.write(f"📄 დოკუმენტი: **{doc.metadata['source']}**")
                st.write(f"🔍 ნაწყვეტი (Chunk): {doc.page_content}")