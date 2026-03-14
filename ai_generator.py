import os
import time
import google.generativeai as genai
from google.api_core import exceptions
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model = genai.GenerativeModel("models/gemini-1.5-flash")

def generate_cuda_code(cpu_code, retries=3):
    prompt = f"Convert the following CPU code into optimized CUDA GPU code.\n\nCPU Code:\n{cpu_code}\n\nReturn only CUDA C++ code."
    
    for attempt in range(retries):
        try:
            response = model.generate_content(prompt)
            return response.text
        except exceptions.ResourceExhausted:
            if attempt < retries - 1:
                wait_time = (attempt + 1) * 5  # Wait 5s, then 10s
                print(f"Quota hit. Retrying in {wait_time} seconds...")
                time.sleep(wait_time)
            else:
                return "QUOTA_EXCEEDED"
        except Exception as e:
            return f"ERROR: {str(e)}"