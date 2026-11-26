import os

from dotenv import load_dotenv
from modelscope.hub.snapshot_download import snapshot_download

load_dotenv()

cache_dir=os.getenv("CACHE_DIR")
model_dir = snapshot_download('BAAI/bge-m3', cache_dir)
print(f"模型已下载到: {model_dir}")