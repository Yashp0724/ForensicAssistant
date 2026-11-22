import os
import yaml

def load_config(config_path=\'config/settings.yaml\'):
    with open(config_path, \'r\') as f:
        config = yaml.safe_load(f)
    return config

def save_image(image, path, filename=\'generated_image.png\'):
    os.makedirs(path, exist_ok=True)
    full_path = os.path.join(path, filename)
    image.save(full_path)
    return full_path


