
import torch
from src.pipeline import InkoPipeline

print("Loading Inko model...")

pipe = InkoPipeline.from_pretrained(
    "kaupane/Inko",
    torch_dtype=torch.bfloat16
)

pipe = pipe.to("cuda")

print("Model loaded. Generating image...")

prompt = "A small cottage surrounded by wildflowers, an old wooden fence, rolling green hills, warm sunlight, traditional hand-painted illustration, visible brush strokes, rich artistic texture"

image = pipe(
    prompt,
    width=512,
    height=512,
    num_inference_steps=10,
    guidance_scale=4.5,
    generator=torch.Generator(device="cpu").manual_seed(42),
).images[0]

image.save("inko_output.png")

print("Image saved as inko_output.png")
