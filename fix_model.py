import json
import zipfile
from pathlib import Path


SOURCE = Path("saved_model/translation_model.keras")
OUTPUT = Path("saved_model/translation_model_compatible.keras")


def remove_quantization_config(value):
    if isinstance(value, dict):
        value.pop("quantization_config", None)

        for child in value.values():
            remove_quantization_config(child)

    elif isinstance(value, list):
        for child in value:
            remove_quantization_config(child)


if not SOURCE.exists():
    raise FileNotFoundError(f"Model not found: {SOURCE}")

with zipfile.ZipFile(SOURCE, "r") as source_zip:
    with zipfile.ZipFile(OUTPUT, "w") as output_zip:
        for item in source_zip.infolist():
            data = source_zip.read(item.filename)

            if item.filename == "config.json":
                config = json.loads(data.decode("utf-8"))
                remove_quantization_config(config)

                data = json.dumps(config).encode("utf-8")

            output_zip.writestr(item, data)

print(f"Compatible model created: {OUTPUT}")