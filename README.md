# TVS Credit Voice Assistant

A multilingual voice assistant powered by AI that helps customers get answers to their loan-related queries for TVS Credit products. The assistant supports both English and Hindi languages, providing voice-based interactions for a seamless customer experience.

## Images

<img width="1919" height="1079" alt="image" src="https://github.com/user-attachments/assets/c6040f1f-baf9-43f5-a444-5291497364e2" />
<img width="1919" height="1079" alt="image" src="https://github.com/user-attachments/assets/2fa2d2c0-9507-4496-97c2-a5513c8fb483" />

## Features

- 🎤 **Voice Input**: Record and transcribe audio queries using Groq's Whisper model
- 🌐 **Multilingual Support**: Automatically detects and handles both English and Hindi
- 🔍 **Intelligent Q&A**: Uses Pinecone vector database with Google Gemini embeddings for accurate answer retrieval
- 🔊 **Voice Response**: Text-to-speech conversion in the original language using Google Cloud TTS
- 💬 **Conversation Context**: Maintains conversation history for context-aware responses
- 🎨 **Modern UI**: Clean and intuitive Gradio web interface

## Architecture

```
User Voice Input
    ↓
Audio Transcription (Groq Whisper)
    ↓
Language Detection & Translation (Google Cloud Translate)
    ↓
Query Embedding (Google Gemini)
    ↓
Vector Search (Pinecone)
    ↓
Answer Retrieval from Knowledge Base
    ↓
Response Translation to Original Language
    ↓
Text-to-Speech Conversion (Google Cloud TTS)
    ↓
Audio Output to User
```

## Technology Stack

- **UI Framework**: Gradio
- **Speech-to-Text**: Groq (Whisper-large-v3)
- **Translation**: Google Cloud Translate API
- **Text-to-Speech**: Google Cloud Text-to-Speech API
- **LLM & Embeddings**: Google Gemini 2.5 Pro
- **Vector Database**: Pinecone
- **Framework**: LangChain

## Prerequisites

- Python 3.8 or higher
- Google Cloud account with the following APIs enabled:
  - Cloud Translation API
  - Cloud Text-to-Speech API
  - Generative AI API
- Pinecone account and API key
- Groq API key
- Google Cloud service account JSON file

## Installation

1. **Clone the repository**
   ```bash
   git clone <your-repository-url>
   cd "Voice Assistant"
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   
   Create a `.env` file in the root directory and copy the contents from `env.example`:
   ```bash
   cp env.example .env
   ```
   
   Then edit `.env` and fill in your API keys:
   ```env
   GOOGLE_APPLICATION_CREDENTIALS=translation.json
   GOOGLE_API_KEY=your_google_api_key_here
   PINECONE_API_KEY=your_pinecone_api_key_here
   PINECONE_INDEX_NAME=tvs-credit-qa
   GROQ_API_KEY=your_groq_api_key_here
   ```

5. **Set up Google Cloud credentials**
   
   - Download your Google Cloud service account JSON file
   - Place it in the project root directory
   - Name it `translation.json` (or update `GOOGLE_APPLICATION_CREDENTIALS` in `.env`)

6. **Prepare your knowledge base**
   
   - Ensure `TVS Credit Data - Sheet.csv` is in the project root
   - The CSV should have columns: `Questions`, `Answers`, `id`
   - On first run, the application will automatically:
     - Create embeddings for all questions
     - Upload them to Pinecone vector database
     - Index them for fast retrieval

## Usage

1. **Run the application**
   ```bash
   python phaseone.py
   ```

2. **Access the web interface**
   - The application will launch a Gradio interface
   - You'll see a local URL (e.g., `http://127.0.0.1:7860`)
   - The app also provides a public shareable URL

3. **Using the voice assistant**
   - Click on the audio input area to record your query
   - Press "Submit Audio" to transcribe your voice input
   - The transcription will appear in the text box
   - Press "Process Transcription" to get the answer
   - The answer will be displayed as text and audio

## Project Structure

```
Voice Assistant/
│
├── phaseone.py                 # Main application file
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── env.example                 # Environment variables template
├── .gitignore                  # Git ignore rules
├── translation.json            # Google Cloud credentials (not in git)
├── .env                        # Environment variables (not in git)
└── TVS Credit Data - Sheet.csv # Knowledge base data
```

## Configuration

### Pinecone Index
- Default index name: `tvs-credit-qa`
- Vector dimension: 1536 (for Gemini embeddings)
- Metric: Euclidean distance
- Cloud: AWS (us-west-2)

### Supported Languages
- English (en-US)
- Hindi (hi-IN)

### Voice Settings
- English: `en-US-Wavenet-D` (Neutral gender)
- Hindi: `hi-IN-Wavenet-A` (Male voice)

## API Keys Setup

### 1. Google Cloud
- Enable APIs in Google Cloud Console
- Create a service account and download JSON key
- Get API key for Gemini from Google AI Studio

### 2. Pinecone
- Sign up at [pinecone.io](https://www.pinecone.io)
- Create a new index with dimension 1536
- Copy your API key

### 3. Groq
- Sign up at [groq.com](https://groq.com)
- Get your API key from the dashboard

## Troubleshooting

### Common Issues

1. **"No module named 'groq'" or similar**
   - Solution: Run `pip install -r requirements.txt`

2. **Google Cloud credentials error**
   - Ensure `translation.json` exists and path is correct in `.env`
   - Check that the service account has proper permissions

3. **Pinecone index not found**
   - The application will create the index automatically on first run
   - Ensure your Pinecone API key is correct

4. **CSV file not found**
   - Ensure `TVS Credit Data - Sheet.csv` is in the project root
   - Check the filename matches exactly (including spaces and capitalization)

## Development

### Adding New Questions
1. Update `TVS Credit Data - Sheet.csv` with new questions and answers
2. Ensure each row has an `id` column
3. The embeddings will be regenerated on the next run

### Customizing the Assistant
- Modify the prompt template in `phaseone.py` to change assistant behavior
- Adjust Pinecone `top_k` parameter to retrieve more/fewer matches
- Change voice settings in `text_to_speech()` function

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- TVS Credit for providing the use case
- Groq for fast Whisper transcription
- Google Cloud for translation and TTS services
- Pinecone for vector database infrastructure
- LangChain for LLM orchestration framework

## Contact

For questions or support, please contact your project maintainer or open an issue in the repository.

