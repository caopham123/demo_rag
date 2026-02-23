import os, re, uuid
import gradio as gr
from dotenv import load_dotenv
from typing import List
import google.generativeai as genai
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
from pypdf import PdfReader

EMBEDDING_MODEL = "models/gemini-embedding-001"
GENERATION_MODEL = "gemini-flash-latest"
COLLECTION_NAME = "pdf_hsk1"
VECTOR_SIZE = 3072 # Dimension size for text-embedding-001

load_dotenv() # Load file .env
user_api_key = os.getenv("GEMINI_API_KEY")

if not user_api_key:
  raise ValueError("Vui lòng khai báo GEMINI_API_KEY trong file .env")
genai.configure(api_key=user_api_key)

class RAGEngine:
  def __init__(self):
    self.qdrant_client = QdrantClient(":memory:")
    # Create collection if not exist
    if not self.qdrant_client.collection_exists(COLLECTION_NAME):
      self.qdrant_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE)
      )
  
  
  def load_documents(self, file_path:str) -> str:
    """EXTRACT TEXT FROM PDF"""
    if file_path.endswith(".pdf"):
      pdf_reader = PdfReader(file_path)
    text = ""
    for page in pdf_reader.pages:
      text += page.extract_text() + "\n"
    len_docs = len(text)
    
    if len_docs <= 0:
      return None
    return text
    
  
  def chunk_docs(self, text:str, chunk_size:int=1000, chunk_overlap:int=200):
    """CHUNKING ALL OF TEXT INTO CHUNKS"""
    chunks = []
    start = 0
    docs_leng = len(text)
    while start < docs_leng:
      end = start + chunk_size
      chunk = text[start:end]
      chunks.append(chunk)
      start += chunk_size - chunk_overlap
    return chunks
  
  def chunk_text(self, text:str, chunk_size:int=1000, chunk_overlap:int=200):
    chunks=[]
    curr_chunk=[]
    curr_lenght=0
    sentences = re.split(r'(?<=[.!?\n]) +',text)    # Split the whole text
    
    for sentence in sentences:
      sen_lenght= len(sentence)
      if curr_lenght + sen_lenght <= chunk_size:
        curr_chunk.append(sentence)
        curr_lenght += sen_lenght
      else:
        full_chunk_text = " ".join(curr_chunk)
        chunks.append(" ".join(full_chunk_text))
        
        overlap_buffer=[]
        overlap_size=0
        for item in reversed(curr_chunk):
          if overlap_size < chunk_overlap:
            overlap_buffer.insert(0,item)
            overlap_size += len(item)
          else: break
          
      curr_chunk=overlap_buffer + [sentence]
      curr_lenght = overlap_size+sen_lenght
          
    if curr_chunk:
      chunks.append(" ".join(curr_chunk))
    return chunks

  def index_document(self, file_path:str):
    """Process docs, chunking, embedding and storing"""
    # --- STEP 1: LOAD DOCUMENTS ---
    raw_text = self.load_documents(file_path)
    if raw_text is None:
      raise "Empty raw text or cannot load"
    # --- STEP 2: CHUNK DOCUMENTS ---
    chunks = self.chunk_docs(text=raw_text)
    
    # --- STEP 3: Generate Embeddings ---
    points = []
    print(f"Embedding {len(chunks)} chunks...")
    
    # Simple batching loop to respect API limits
    batch_size = 20 
    for i in range(0, len(chunks), batch_size):
      batch_chunks = chunks[i : i + batch_size]
      
      # Call Gemini Embedding API
      result = genai.embed_content(
        model=EMBEDDING_MODEL,
        content=batch_chunks,
        task_type="retrieval_document",
        title="PDF Chunk"
      )
      embeddings = result['embedding']

      # Prepare points for Qdrant
      for chunk, vector in zip(batch_chunks, embeddings):
        points.append(PointStruct(
          id=str(uuid.uuid4()),
          vector=vector,
          payload={"text": chunk}
        ))

    # --- STEP 4. Upsert to Qdrant ---
    self.qdrant_client.upsert(
      collection_name=COLLECTION_NAME,
      points=points
    )
    return f"Indexed {len(chunks)} chunks successfully."
  
  def search(self, query: str, top_k: int = 3) -> List[str]:
    """Embeds query and retrieves similar text chunks."""
    query_embedding = genai.embed_content(
      model=EMBEDDING_MODEL,
      content=query,
      task_type="retrieval_query"
    )['embedding']

    search_result = self.qdrant_client.query_points(
      collection_name=COLLECTION_NAME,
      query=query_embedding,
      limit=top_k
    ).points

    return [hit.payload['text'] for hit in search_result]

  def answer_query(self, query: str) -> str:
    """Full RAG pipeline: Retrieve -> Augment -> Generate."""
    # 1. Retrieve Context
    retrieved_chunks = self.search(query)
    context = "\n\n".join(retrieved_chunks)
    if not context:
      return "I couldn't find any relevant information in the uploaded documents."

    # 2. Construct Prompt
    prompt = f"""
    You are a helpful assistant. Use the following context to answer the user's question.
    If the answer is not in the context, say you don't know.
    
    Context:
    {context}
    
    User Question: 
    {query}
    """

    # 3. Generate Answer with Gemini
    model = genai.GenerativeModel(GENERATION_MODEL)
    response = model.generate_content(prompt)
    return response.text

rag = RAGEngine()
def process_file(file):
  if not file:
    return "No file uploaded."
  
  try:
    status = rag.index_document(file.name)
    return status
  except Exception as e:
    return f"Error processing file: {str(e)}"

def chat_response(message, history):
  # 'history' contains the conversation history, 
  # but for simple RAG we focus on the current message.
  try:
    response = rag.answer_query(message)
    return response
  except Exception as e:
    return f"Error generating response: {str(e)}"


# --- BƯỚC 5: UI ---
with gr.Blocks(theme=gr.themes.Soft()) as demo:
  gr.Markdown("# 🧠 Gemini + Qdrant RAG (No LangChain)")
  
  with gr.Row():
    with gr.Column(scale=1):
      file_upload = gr.File(label="Upload PDF", file_types=[".pdf"])
      upload_status = gr.Textbox(label="Status", interactive=False)
      
      # Event: When file is uploaded, process it
      file_upload.change(
        fn=process_file, 
        inputs=file_upload, 
        outputs=upload_status
      )
        
    with gr.Column(scale=4):
      chatbot = gr.ChatInterface(
        fn=chat_response,
        examples=["Summarize the document", "What are the key points?"],
        title="Chat with your PDF"
      )

if __name__ == "__main__":
  demo.launch()
  
  # # 2. Call ListModels
  # print("----- Searching for Embedding models ------")
  # for model in genai.list_models():
    
  #   # 3. Filter for Embedding Models
  #   # We only care about models that support 'embedContent'
  #   if 'embedContent' in model.supported_generation_methods:
  #     print(f"Name: {model.name}")
  #     print(f" - Description: {model.description}")
  #     print(f" - Input Token Limit: {model.input_token_limit}")
  #     print("-" * 30)
  #     # Test the model
  #     model_name = model.name
  #     response = genai.embed_content(
  #         model=model_name,
  #         content="Hello world",
  #         task_type="retrieval_document"
  #     )

  #     # Print the length of the list
  #     print(f"Dimension size for {model_name}: {len(response['embedding'])}")
  # print("\n--- End of List ---")
  