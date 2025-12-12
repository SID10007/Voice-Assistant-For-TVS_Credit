"""
TVS Credit Voice Assistant
A multilingual voice assistant for answering customer queries about TVS Credit loan products.
"""

import os
import logging
import tempfile
import pandas as pd
import gradio as gr
from groq import Groq
from google.cloud import translate_v2 as translate
from google.cloud import texttospeech
import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema import StrOutputParser
from langchain.schema.runnable import RunnablePassthrough
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Google Application Credentials
os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = os.getenv('GOOGLE_APPLICATION_CREDENTIALS', 'translation.json')
text_to_speech_client = texttospeech.TextToSpeechClient()
translate_client = translate.Client()

# LangChain Configuration
os.environ['LANGCHAIN_TRACING_V2'] = os.getenv('LANGCHAIN_TRACING_V2', 'true')
os.environ['LANGCHAIN_ENDPOINT'] = os.getenv('LANGCHAIN_ENDPOINT', 'https://api.smith.langchain.com')
os.environ['LANGCHAIN_API_KEY'] = os.getenv('LANGCHAIN_API_KEY')

# Pinecone Configuration
PINECONE_API_KEY = os.getenv('PINECONE_API_KEY')
pinecone_index_name = os.getenv('PINECONE_INDEX_NAME', 'flipkart-products')
pc = Pinecone(api_key=PINECONE_API_KEY)

# Groq Configuration
GROQ_API_KEY = os.getenv('GROQ_API_KEY')
client = Groq(api_key=GROQ_API_KEY)

# Google API Configuration
GOOGLE_API_KEY = os.getenv('GOOGLE_API_KEY')
genai.configure(api_key=GOOGLE_API_KEY)
model = genai.GenerativeModel(model_name="gemini-2.5-pro")

llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro", google_api_key=GOOGLE_API_KEY)

embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=GOOGLE_API_KEY)

if pinecone_index_name not in pc.list_indexes().names():
    pc.create_index(
        name=pinecone_index_name,
        dimension=1536,
        metric='euclidean',
        spec=ServerlessSpec(
            cloud='aws',
            region='us-west-2'
        )
    )

index = pc.Index(pinecone_index_name)

# Load knowledge base CSV
csv_file = "TVS Credit Data - Sheet.csv"
if not os.path.exists(csv_file):
    raise FileNotFoundError(f"Knowledge base file '{csv_file}' not found. Please ensure the CSV file is in the project root directory.")

df = pd.read_csv(csv_file)
logging.info(f"Loaded {len(df)} Q&A pairs from knowledge base")

# Initialize DataFrame and create embeddings
df['id'] = df['id'].astype('object')
logging.info("Creating embeddings and uploading to Pinecone...")
for i in range(len(df)):
    string = df.iloc[i]['Questions']
    embeddings = genai.embed_content(
        model="models/text-embedding-004",
        content=string
    )
    index.upsert(
        vectors=[
            {"id": "prod" + str(i), "values": embeddings['embedding']}
        ]
    )
    df.at[i, 'id'] = "prod" + str(i)
logging.info("Embeddings uploaded successfully")


interrupt_flag = False
playback_thread = None
chat_history = []

def stop_playback():
    """Stop audio playback if currently playing."""
    global interrupt_flag, playback_thread
    if playback_thread and playback_thread.is_alive():
        interrupt_flag = True
        playback_thread.join()

def transcribe_audio(audio_file_path):
    """
    Transcribe audio file to text using Groq's Whisper model.
    
    Args:
        audio_file_path (str): Path to the audio file
        
    Returns:
        str: Transcribed text
    """
    with open(audio_file_path, "rb") as audio_file:
        transcription = client.audio.transcriptions.create(model="whisper-large-v3", file=audio_file)
    return transcription.text


def transcribe_audio_step(audio_file):
    """
    Process audio file and return transcription for the Gradio interface.
    
    Args:
        audio_file (str): Path to the audio file
        
    Returns:
        str: Transcribed text or error message
    """
    if audio_file is None:
        return "No audio file received."
    
    audio_file_path = audio_file  
    user_input = transcribe_audio(audio_file_path)
    return user_input
def translate_to_english(text):
    """
    Detect language and translate to English if needed.
    
    Args:
        text (str): Input text in any language
        
    Returns:
        tuple: (translated_text, original_language_code)
    """
    detection = translate_client.detect_language(text)
    detected_language = detection['language']

    if detected_language == "hi":  
        logging.info("Detected Hindi, translating to English...")
        translation = translate_client.translate(text, target_language="en")
        return translation['translatedText'], detected_language
    
    logging.info("Detected English, no translation needed.")
    return text, detected_language


def translate_to_original_language(text, target_language):
    """
    Translate text back to the original language.
    
    Args:
        text (str): Text to translate
        target_language (str): Target language code (e.g., 'hi' for Hindi)
        
    Returns:
        str: Translated text
    """
    translation = translate_client.translate(text, target_language=target_language)
    return translation['translatedText']

def query_pinecone(user_query):
    """
    Query Pinecone vector database to find the most relevant answer.
    
    Args:
        user_query (str): User's question
        
    Returns:
        str: Answer from the knowledge base or default message
    """
    embeddings = genai.embed_content(model="models/text-embedding-004", content=user_query)
    
    query_results = index.query(
        vector=embeddings['embedding'],
        top_k=5,
        include_values=True
    )
    
    best_match = None
    highest_score = -1
    
    for result in query_results['matches']:
        product_id = result['id']
        row = df[df['id'] == product_id]
        score = result['score']
        if not row.empty and score > highest_score:
            best_match = row
            highest_score = score

    if best_match is not None and 'Answers' in best_match.columns and not best_match['Answers'].empty:
        return best_match['Answers'].values[0]
    else:
        return "Sorry, I couldn't find the answer to that. Please contact your local branch or call at 910-888-2341 for assistance."

def generate_response(user_query, end_conversation=False):
    """
    Generate response to user query using the knowledge base.
    
    Args:
        user_query (str): User's question
        end_conversation (bool): Whether to end the conversation
        
    Returns:
        str: Generated response
    """
    global chat_history

    product_answer = query_pinecone(user_query)

    context_str = ""
    for entry in chat_history:
        context_str += f"Q: {entry['Question']}\nA: {entry['Answer']}\n"

    chat_history.append({"Question": user_query, "Answer": product_answer})

    if end_conversation:
        chat_history = []  
        return "Anything else you want to know?"  

    return product_answer

template = """You are an intelligent and professional assistant for TVS Credit, helping customers with their loan-related queries.  
Your primary role is to provide accurate, concise, and helpful information about TVS Credit loan products, policies, and procedures.

### Knowledge Base Information:
You have access to a database with common customer questions and their corresponding answers about TVS Credit loan products, including tractor loans, eligibility criteria, loan processing, payments, and general inquiries.

### Context:
This is the conversation history between you and the customer. Use this to maintain context and provide coherent responses:
{context}

### Instructions:
1. **Use the context first**: Refer to the previous conversation to provide responses that maintain continuity.
2. **Query Matching**: If the customer query matches a question in the database, provide the accurate answer from the knowledge base.
3. **Handle Out-of-Scope Questions**: If there's no close match in the database, politely inform the customer and suggest they contact customer service or provide general guidance based on TVS Credit policies.
4. **Professionalism and Clarity**: Always respond politely, professionally, clearly, and concisely. Use simple language that customers can easily understand.
5. **Accuracy**: Only provide information that you are certain about. If unsure, direct customers to contact TVS Credit customer service.
6. **Helpfulness**: Be proactive in helping customers understand their loan options, eligibility, and procedures.

### Answer the following:
Question: {Question}
"""

prompt = ChatPromptTemplate.from_template(template)

rag_chain = (
    {"context": RunnablePassthrough(), "Question": RunnablePassthrough(), "chat_history": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

def detect_end_of_conversation(user_query):
    """
    Detect if the user wants to end the conversation.
    
    Args:
        user_query (str): User's input text
        
    Returns:
        bool: True if conversation should end
    """
    end_phrases = ["thanks", "thank you", "bye", "goodbye"]
    s = user_query.lower()
    s1 = s.split()
    for i in s1:
        if i in end_phrases:
            return True
    return False


def text_to_speech(text, language_code="en-US"):
    """
    Convert text to speech audio file.
    
    Args:
        text (str): Text to convert to speech
        language_code (str): Language code ('en-US' or 'hi-IN')
        
    Returns:
        str: Path to generated audio file
    """
    synthesis_input = texttospeech.SynthesisInput(text=text)

    if language_code == "hi-IN":
        voice = texttospeech.VoiceSelectionParams(
            language_code="hi-IN",
            name="hi-IN-Wavenet-A",  
            ssml_gender=texttospeech.SsmlVoiceGender.MALE
        )
    else: 
        voice = texttospeech.VoiceSelectionParams(
            language_code="en-US",
            name="en-US-Wavenet-D",  
            ssml_gender=texttospeech.SsmlVoiceGender.NEUTRAL
        )

    audio_config = texttospeech.AudioConfig(
        audio_encoding=texttospeech.AudioEncoding.MP3
    )

    response = text_to_speech_client.synthesize_speech(
        input=synthesis_input,
        voice=voice,
        audio_config=audio_config
    )

    temp_audio_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    with open(temp_audio_file.name, "wb") as out:
        out.write(response.audio_content)

    return temp_audio_file.name


def process_transcription_step(transcription):
    """
    Process transcription: translate, generate response, and translate back.
    
    Args:
        transcription (str): Transcribed text
        
    Returns:
        str: Final response in original language
    """
    if transcription is None or transcription.strip() == "":
        return "No transcription available."

    translated_text, original_language = translate_to_english(transcription)
    response = generate_response(translated_text)
    final_response = translate_to_original_language(response, original_language)

    return final_response



def process_transcription_and_generate_audio(transcription):
    """
    Process transcription and generate audio response.
    
    Args:
        transcription (str): Transcribed text
        
    Returns:
        tuple: (text_response, audio_file_path)
    """
    text_response = process_transcription_step(transcription)
    translated_text, original_language = translate_to_english(transcription)
    language_code = "hi-IN" if original_language == "hi" else "en-US"
    audio_file_path = text_to_speech(text_response, language_code=language_code)

    return text_response, audio_file_path

def stop_audio():
    """Stop audio playback."""
    stop_playback()
    return "Playback stopped"



custom_css = """
<style>

    
    #submit_button {
        background-color: Black; 
        border: none;
        color: White; 
        padding: 15px 15px;
        text-align: center;
        font-size: 16px;
        margin: 4px 2px;
        cursor: pointer;
        border-radius: 8px;
        width: auto;
        display: inline-block;
    }

    
    #process_button {
        background-color: Black; 
        border: none;
        color: White; 
        padding: 15px 15px;
        text-align: center;
        font-size: 16px;
        margin: 4px 2px;
        cursor: pointer;
        border-radius: 8px;
        width: auto;
        display: inline-block;
    }

    
    #transcription_output, #response_output {
        font-size: 18px;
        color: #141414; 
        padding: 10px;
        border: 2px solid Black; 
        border-radius: 5px;
        background-color: #067e3c; 
        width: 100%;
    }

    
    #mic_input {
        border: 2px solid Black; 
        color: #141414;
        border-radius: 8px;
        width: 100%; 
        height: 200px; 
        background-color: #067e3c; 
        margin: 0 auto; 
        display: block;
        padding: 20px; 
    }

    
    #audio_output {
        border: 2px solid #ffcc00; 
        color: #141414;
        border-radius: 8px;
        width: 100%;
        height: 200px;
        background-color: #067e3c; 
    }

    
    #custom-container {
        background-color: #067e3c;
        border-radius: 10px;
        padding: 20px;
        color: #d6521c;
    }

    
    .container {
        max-width: 800px; 
        background-color: #0e3f70 ;
        color: #141414
        border-radius: 10px;
        margin: 0 auto; 
        padding: 20px; 
    }
</style>
"""


with gr.Blocks(theme=gr.themes.Default(primary_hue="red", secondary_hue="pink")) as app:
    
    gr.HTML(custom_css)
    with gr.Column(elem_classes="container"):
        gr.Markdown("<h1 style='color:black;'>Loan Query Voice Assistant</h1>")

        mic_input = gr.Audio(type="filepath", label="Record your query", elem_id="mic_input")

        with gr.Row():
            submit_button = gr.Button("Submit Audio", elem_id="submit_button")
            process_button = gr.Button("Process Transcription", elem_id="process_button")

        transcription_output = gr.Textbox(label="Transcription", elem_id="transcription_output")
        response_output = gr.Textbox(label="Response", elem_id="response_output")

        audio_output = gr.Audio(label="Response Audio", elem_id="audio_output")

        submit_button.click(transcribe_audio_step, inputs=[mic_input], outputs=transcription_output)

        process_button.click(process_transcription_and_generate_audio, inputs=[transcription_output], outputs=[response_output, audio_output])

if __name__ == "__main__":
    try:
        logging.info("Starting TVS Credit Voice Assistant...")
        app.launch(share=True, server_name="0.0.0.0", server_port=7860)
    except Exception as e:
        logging.error(f"Error starting application: {e}")
        raise