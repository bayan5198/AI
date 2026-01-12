import os
import re
import pdfplumber
import requests
import chromadb
from sentence_transformers import SentenceTransformer
import gradio as gr

# ---------------- إعدادات عامة ----------------

PDF_PATH = "Nizwa_pro.pdf"  # اسم ملف الـ PDF
EMBED_MODEL_NAME = "BAAI/bge-m3"  # نموذج الـ Embeddings
OLLAMA_URL = "http://localhost:11434"  # عنوان Ollama المحلي
OLLAMA_MODEL = "gemma:2b"
  #)

# ---------------- 1) استخراج النص من PDF ----------------

def extract_text_from_pdf(path: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"لم يتم العثور على الملف: {path}")
    text = ""
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text

# ---------------- 2) تنظيف النص العربي ----------------

def clean_arabic_text(text: str) -> str:
    # إبقاء الأحرف العربية وبعض علامات الترقيم والمسافات
    text = re.sub(r'[^\u0600-\u06FF\s.,!?؛:()\-]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# ---------------- 3) تقسيم النص إلى مقاطع (Chunks) ----------------

def chunk_text(text: str, max_words: int = 300):
    words = text.split()
    chunks = []
    for i in range(0, len(words), max_words):
        chunk = " ".join(words[i:i + max_words])
        if len(chunk.strip()) > 0:
            chunks.append(chunk)
    return chunks

# ---------------- 4) إعداد نموذج الـ Embeddings ----------------

print("Loading embedding model...")
embedder = SentenceTransformer(EMBED_MODEL_NAME)

def embed_texts(texts):
    """
    يستقبل قائمة من النصوص ويرجع قائمة من المتجهات.
    """
    if isinstance(texts, str):
        texts = [texts]
    embeddings = embedder.encode(texts).tolist()
    return embeddings

# ---------------- 5) إعداد ChromaDB وبناء الفهرس ----------------

client = chromadb.Client()
# لو شغلتي الكود أكثر من مرة، نحاول نحذف الكولكشن قبل إعادة إنشائه لتجنب الأخطاء
try:
    client.delete_collection("nizwa_rag")
except Exception:
    pass

collection = client.create_collection("nizwa_rag")

def build_or_refresh_index(pdf_path: str):
    print("Extracting PDF text...")
    raw_text = extract_text_from_pdf(pdf_path)

    print("Cleaning text...")
    clean_text = clean_arabic_text(raw_text)

    print("Chunking text...")
    chunks = chunk_text(clean_text, max_words=300)
    print(f"Total chunks: {len(chunks)}")

    print("Embedding and inserting into ChromaDB...")
    batch_size = 32
    for i in range(0, len(chunks), batch_size):
        batch_chunks = chunks[i:i + batch_size]
        embs = embed_texts(batch_chunks)
        ids = [f"chunk_{j}" for j in range(i, i + len(batch_chunks))]
        metadatas = [
            {"source": "Nizwa_pro.pdf", "index": j}
            for j in range(i, i + len(batch_chunks))
        ]
        collection.add(
            ids=ids,
            documents=batch_chunks,
            embeddings=embs,
            metadatas=metadatas
        )
    print("Index build completed.")

# نبني الفهرس مرة واحدة عند تشغيل التطبيق
build_or_refresh_index(PDF_PATH)

# ---------------- 6) الاسترجاع من قاعدة المتجهات ----------------

def retrieve_context(query: str, top_k: int = 4) -> str:
    query_emb = embed_texts(query)[0]
    results = collection.query(
        query_embeddings=[query_emb],
        n_results=top_k
    )
    docs = results.get("documents", [[]])
    if not docs or not docs[0]:
        return ""
    context = "\n\n".join(docs[0])
    return context

# ---------------- 7) دمج RAG مع Ollama ----------------

SYSTEM_INSTRUCTIONS = """
أنت مساعد سياحي متخصص فقط في مدينة نزوى في سلطنة عمان.
استخدم المعلومات الموجودة في السياق للإجابة عن أسئلة المستخدم.
إن لم تجد الإجابة في السياق، قل بوضوح أنك لا تملك معلومات كافية من المصدر المتاح.
أجب بالعربية الفصحى البسيطة مع لمسة محلية ودودة.
ركّز على السياحة في نزوى: المعالم، التاريخ، الأنشطة، الأجواء، المرافق، الفنادق، المطاعم، وخطط الزيارة.
تجنب الاختصار الشديد جداً ولكن لا تكثر الحشو.
"""

def ask_ollama(question: str, context: str) -> str:
    prompt = f"""{SYSTEM_INSTRUCTIONS}

السياق (مقتطفات من مرجع عن نزوى):
{context}

سؤال المستخدم:
{question}

الإجابة (بالعربية):
"""
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False
    }

    response = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json=payload
    )
    response.raise_for_status()
    data = response.json()

    # حسب نسخة Ollama، المفتاح عادة يكون "response"
    answer = data.get("response", "").strip()
    return answer

# ---------------- 8) واجهة Gradio ----------------

def chat_fn(message, history):
    """
    history: قائمة الرسائل السابقة (لن نستخدمها الآن، نعتمد على RAG)
    """

    if not message or not message.strip():
        return "من فضلك اكتب سؤالك عن نزوى."

    # 1) استرجاع السياق من RAG
    context = retrieve_context(message)

    if not context:
        return "لا أجد معلومات كافية في المرجع للإجابة على هذا السؤال عن نزوى."

    # 2) system prompt — هذا يمنع الهلوسة والكلام الغريب
    system_prompt = """
أنت مساعد سياحي ذكي متخصص في مدينة نزوى.
تجيب باللغة العربية الفصحى الواضحة.
تتجنب أي كلمات غير مفهومة أو نصوص مشوهة.
إذا لم تجد الإجابة في النصوص المسترجعة، قل: "لا توجد معلومات كافية".
لا تخمّن أبداً.
"""

    # 3) بناء الـ prompt النهائي
    full_prompt = (
        system_prompt
        + "\n\nالمعلومات المسترجعة:\n"
        + context
        + "\n\nالسؤال:\n"
        + message
    )

    # 4) إرسال الطلب إلى Ollama
    answer = ask_ollama(full_prompt, context=None)

    return answer
demo = gr.ChatInterface(
    fn=chat_fn,
    title="مرشد نزوى السياحي",
    description="شات بوت سياحي لنزوى يعتمد على ملف PDF محلي (Nizwa_pro.pdf) مع RAG وOllama.",
)

if __name__ == "__main__":
    demo.launch()