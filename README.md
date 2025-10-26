# 📹 YouTube RAG App

A powerful Retrieval-Augmented Generation (RAG) application that allows you to ask questions about YouTube videos using AI. Built with Streamlit, LangChain, and Groq's lightning-fast LLM.

## 🚀 Features

- **YouTube Video Processing**: Extract transcripts from any YouTube video
- **Intelligent Q&A**: Ask questions about video content and get accurate answers
- **Vector Search**: Uses FAISS for efficient similarity search
- **Modern AI**: Powered by Groq's Llama 3.3 70B model
- **User-Friendly Interface**: Clean Streamlit web interface
- **Modular Architecture**: Well-organized codebase with separate modules

## 🛠️ Tech Stack

- **Frontend**: Streamlit
- **AI Framework**: LangChain
- **LLM**: Groq (Llama 3.3 70B)
- **Embeddings**: HuggingFace (sentence-transformers/all-MiniLM-L6-v2)
- **Vector Store**: FAISS
- **Video Processing**: YouTube Transcript API

## 📋 Prerequisites

- Python 3.8+
- Groq API Key (Get it from [Groq Console](https://console.groq.com/))

## 🚀 Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd Rag_YT
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv .venv
   
   # On Windows
   .venv\Scripts\activate
   
   # On macOS/Linux
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   Create a `.env` file in the root directory:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

## 🎯 Usage

1. **Start the application**
   ```bash
   streamlit run app.py
   ```

2. **Open your browser**
   Navigate to `http://localhost:8501`

3. **Use the application**
   - Enter a YouTube video URL
   - Ask your question about the video content
   - Click "Get Answer from Video 🚀"
   - View the AI-generated answer and source chunks

## 📁 Project Structure

```
Rag_YT/
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── .env                  # Environment variables (create this)
├── .gitignore           # Git ignore file
├── README.md            # This file
└── src/                 # Source code modules
    ├── __init__.py
    ├── models.py        # Model initialization (embeddings, LLM)
    ├── data_loader.py   # YouTube video processing and vector store creation
    ├── rag_chain.py     # RAG chain implementation
    └── exceptions.py    # Custom exception classes
```

## 🔧 Configuration

### Model Settings
- **LLM**: Llama 3.3 70B Versatile (Groq)
- **Embeddings**: sentence-transformers/all-MiniLM-L6-v2
- **Chunk Size**: 2000 characters
- **Chunk Overlap**: 100 characters
- **Similarity Search**: Top 4 most relevant chunks

### Customization
You can modify the following in `src/models.py`:
- Change the embedding model
- Adjust the LLM model or temperature
- Modify chunk size and overlap in `src/data_loader.py`

## 🐛 Troubleshooting

### Common Issues

1. **Import Errors**
   - Ensure all dependencies are installed: `pip install -r requirements.txt`
   - Check that you're using the correct Python environment

2. **API Key Issues**
   - Verify your Groq API key is correct
   - Ensure the `.env` file is in the root directory
   - Check that the API key has sufficient credits

3. **Video Processing Errors**
   - Ensure the YouTube video has English subtitles/transcript
   - Check that the video URL is valid and accessible
   - Some videos may not have transcripts available

4. **Memory Issues**
   - For very long videos, consider reducing chunk size
   - Close other applications to free up memory

## 📚 How It Works

1. **Video Processing**: The app extracts the transcript from the YouTube video
2. **Text Splitting**: The transcript is split into manageable chunks
3. **Embedding**: Each chunk is converted to vector embeddings
4. **Vector Store**: Chunks are stored in a FAISS vector database
5. **Query Processing**: Your question is converted to embeddings
6. **Similarity Search**: The most relevant chunks are retrieved
7. **Answer Generation**: The LLM generates an answer based on the retrieved context

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [LangChain](https://langchain.com/) for the RAG framework
- [Groq](https://groq.com/) for the fast LLM inference
- [Streamlit](https://streamlit.io/) for the web interface
- [HuggingFace](https://huggingface.co/) for the embedding models

## 📞 Support

If you encounter any issues or have questions:
1. Check the troubleshooting section above
2. Open an issue on GitHub
3. Review the LangChain and Groq documentation

---

**Happy Questioning! 🎉**
