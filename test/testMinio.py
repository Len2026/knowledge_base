from minio import Minio
from minio.deleteobjects import DeleteObject

from config.minio_config import minio_config

# 获得客户端
minio_client = Minio(
    endpoint=minio_config.endpoint,
    access_key=minio_config.access_key,
    secret_key=minio_config.secret_key,
    secure=False,
)

# 请求服务器
exists = minio_client.bucket_exists("kb01")
print(exists)
# objects = minio_client.list_objects("kb01", prefix="2026", recursive=True)
# for obj in objects:
#     # minio_client.remove_object("kb01", obj.object_name)
#     # minio_client.remove_objects("kb01", obj)
#     print(obj.object_name)
#
# minio_client.fput_object("kb01", "2026/abc.png", "D:\\book.png", "png")

# upload_dir = "hak180产品安全手册"
# objects_to_delete = minio_client.list_objects(minio_config.bucket_name, prefix=upload_dir, recursive=True)
# delete_list = [DeleteObject(obj.object_name) for obj in objects_to_delete]
# print(delete_list)
# if delete_list:
#     objects = minio_client.remove_objects(minio_config.bucket_name, delete_list)
#     for obj in objects:
#         print(obj.object_name)
