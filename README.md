# Resume Q&A Bot

A Gradio-based chatbot that answers questions about uploaded resumes/documents using Hugging Face's free GPT models.

## Deploy on Render

1. Push this repo to GitHub
2. Create a new **Web Service** on [Render](https://render.com)
3. Set:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `python app.py`
4. Add environment variable:
   - **Key:** HF_TOKEN
   - **Value:** your Hugging Face API token
5. Deploy 🎉
