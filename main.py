from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import torch
from gtts import gTTS
import uuid
import os

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Loading AI model... (first time will take time)")

processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

print("Model loaded successfully!")

@app.post("/analyze/")
async def analyze(file: UploadFile = File(...)):

    image = Image.open(file.file).convert("RGB")

    inputs = processor(images=image, return_tensors="pt")
    output = model.generate(**inputs)

    caption = processor.decode(output[0], skip_special_tokens=True)

    filename = f"{uuid.uuid4()}.mp3"
    tts = gTTS(text=caption)
    tts.save(filename)

    return {
        "caption": caption,
        "audio_file": filename
    }