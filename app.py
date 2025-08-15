import os
import re
import traceback
from openai import OpenAI
from pypdf import PdfReader
import docx
import gradio as gr

# ========================================
# 1) Environment setup
# ========================================
HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    raise RuntimeError("HF_TOKEN is missing. Please set it in Render Settings → Environment.")

# Connect to Hugging Face Inference API (OpenAI client format)
client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=HF_TOKEN
)

# Global data
all_text = ""
conversation_entities = []


# ========================================
# 2) File text extraction
# ========================================
def extract_text(file_path):
    if file_path.endswith(".pdf"):
        reader = PdfReader(file_path)
        return "\n".join([page.extract_text() for page in reader.pages if page.extract_text()])
    elif file_path.endswith(".docx"):
        doc = docx.Document(file_path)
        return "\n".join([para.text for para in doc.paragraphs])
    elif file_path.endswith(".txt"):
        return open(file_path, "r", encoding="utf-8").read()
    return ""


# ========================================
# 3) Load files
# ========================================
def load_files(files):
    global all_text, conversation_entities
    all_text = ""
    conversation_entities = []
    try:
        for f in files:
            text = extract_text(f.name)
            all_text += text + "\n\n"
        return [("System", f"✅ Loaded {len(files)} documents into memory.")]
    except Exception as e:
        return [("System", f"❌ Error: {traceback.format_exc()}")]


# ========================================
# 4) Filtering helpers
# ========================================
def filter_by_location(location):
    results = []
    resumes = all_text.split("\n\n")
    for res in resumes:
        if location.lower() in res.lower():
            match = re.search(r"([A-Z][a-z]+ [A-Z][a-z]+)", res)
            if match:
                results.append(f"{match.group(1)} – {location}")
    return results

def filter_by_role(role):
    results = []
    resumes = all_text.split("\n\n")
    for res in resumes:
        if role.lower() in res.lower():
            match = re.search(r"([A-Z][a-z]+ [A-Z][a-z]+)", res)
            if match:
                results.append(f"{match.group(1)} – {role}")
    return results

def filter_by_experience(min_years):
    results = []
    resumes = all_text.split("\n\n")
    for res in resumes:
        exp = re.search(r"(\d+)\s+years", res.lower())
        if exp and int(exp.group(1)) >= min_years:
            match = re.search(r"([A-Z][a-z]+ [A-Z][a-z]+)", res)
            if match:
                results.append(f"{match.group(1)} – {exp.group(1)} years")
    return results


# ========================================
# 5) GPT call with auto-continue
# ========================================
def get_full_response(prompt, max_total_tokens=8000):
    final_answer = ""
    continue_prompt = prompt

    while True:
        response = client.chat.completions.create(
            model="openai/gpt-oss-120b:cerebras",
            messages=[{"role": "user", "content": continue_prompt}],
            max_tokens=1500
        )
        part = response.choices[0].message.content
        final_answer += part

        if len(final_answer.split()) > max_total_tokens or not part.strip().endswith("..."):
            break
        continue_prompt = "Continue where you left off."

    return final_answer


# ========================================
# 6) Main chatbot function
# ========================================
def ask_question(question, history):
    global all_text, conversation_entities

    if not all_text.strip():
        history.append(("System", "⚠️ Please upload documents first."))
        return "", history

    q_lower = question.lower()

    # Structured queries
    if "from india" in q_lower:
        results = filter_by_location("India")
        return "", history + [(question, "\n".join(results) or "No matches.")]

    if "devops" in q_lower:
        results = filter_by_role("DevOps Engineer")
        return "", history + [(question, "\n".join(results) or "No matches.")]

    if "more than" in q_lower and "years" in q_lower:
        try:
            years = int(re.search(r"more than (\d+)", q_lower).group(1))
            results = filter_by_experience(years)
            return "", history + [(question, "\n".join(results) or "No matches.")]
        except:
            pass

    # Use GPT for free-text Q&A
    prompt = f"Use only the following data to answer:\n{all_text}\n\nQuestion: {question}"
    answer = get_full_response(prompt)
    return "", history + [(question, answer)]


# ========================================
# 7) Gradio UI
# ========================================
with gr.Blocks() as demo:
    gr.Markdown("## 📄 Resume Q&A Chatbot")
    uploader = gr.File(file_types=[".pdf", ".docx", ".txt"], file_count="multiple")
    load_btn = gr.Button("📥 Load Documents")
    chatbot = gr.Chatbot(height=400)
    msg = gr.Textbox(placeholder="Ask something...")
    clear_btn = gr.Button("Clear Chat")

    load_btn.click(load_files, inputs=[uploader], outputs=[chatbot])
    msg.submit(ask_question, inputs=[msg, chatbot], outputs=[msg, chatbot])
    clear_btn.click(lambda: [], None, chatbot, queue=False)

# Render binding
PORT = int(os.getenv("PORT", "7860"))
demo.launch(server_name="0.0.0.0", server_port=PORT)
