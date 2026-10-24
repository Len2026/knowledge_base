import os

import dotenv
from pymongo import MongoClient

dotenv.load_dotenv()
# 读取url
mongo_url = os.getenv("MONGO_URL")
# 创建客户端
mongo_client = MongoClient(mongo_url)

# 创建集合
db = mongo_client["classes"]
# collections = db.create_collection("students")
# print(collections)
result = db["students"].insert_one({"name": "zhang4", "age": 22, "gender": "male"})
print(result.inserted_id)
# results = db["students"].find()
# for result in results:
#     print(result)


