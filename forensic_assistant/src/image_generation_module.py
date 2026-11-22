from diffusers import StableDiffusionPipeline
import torch

class ImageGenerationModule:
    def __init__(self, model_path="runwayml/stable-diffusion-v1-5"):
        self.pipe = StableDiffusionPipeline.from_pretrained(model_path, torch_dtype=torch.float16)
        self.pipe.to("cuda") # Use GPU if available

    def generate_image(self, prompt, attributes=None):
        # Incorporate attributes into the prompt for conditional generation
        full_prompt = prompt
        if attributes:
            for key, value in attributes.items():
                if value:
                    full_prompt += f", {value} {key}"
        
        image = self.pipe(full_prompt).images[0]
        return image


