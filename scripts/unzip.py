from pathlib import Path
import zipfile


zip_path = Path("dataset/test-2.zip")
output_dir = Path("dataset/test-2")

output_dir.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(zip_path, "r") as z:
    z.extractall(output_dir)

print(f"解压完成: {zip_path} -> {output_dir}")