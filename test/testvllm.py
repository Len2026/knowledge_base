import base64

from config.lm_config import lm_config
from utils.llm_utils import get_llm_client

# 图片
with open("abc.jpg", "rb") as image_file:
    base64_str = base64.b64encode(image_file.read()).decode("utf-8")
    print(base64_str)

# 提示词
messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": f"""这是图片，请用中文简要总结这张图片的内容"""
            },
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{base64_str}"
                }
            }
        ]
    }
]

# vlm模型
vlm = get_llm_client(lm_config.vl_model)

# 调用
response = vlm.invoke(messages)
print(response.content)