from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from ai_generator import generate_cuda_code
from gpu_benchmark import run_gpu_test

app = FastAPI()

class CodeRequest(BaseModel):
    cpu_code: str

@app.post("/generate_cuda")
def convert_to_cuda(request: CodeRequest):
    cuda_code = generate_cuda_code(request.cpu_code)

    if cuda_code == "QUOTA_EXCEEDED":
        # Returns a clean 429 error to the client
        raise HTTPException(
            status_code=429, 
            detail="Gemini API quota exceeded. Please wait a moment before trying again."
        )
    
    if cuda_code.startswith("ERROR:"):
        raise HTTPException(status_code=500, detail=cuda_code)

    return {
        "cuda_code": cuda_code
    }

@app.get("/benchmark")
def benchmark():
    gpu_time = run_gpu_test()
    return {
        "gpu_execution_time": gpu_time
    }
