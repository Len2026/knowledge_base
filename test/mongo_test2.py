from utils.mongo_history_utils import get_history_mongo_tool

client = get_history_mongo_tool().client
results = client["classes"]["students"].find()
for result in results:
    print(result)
