"""
图片 ！[图片摘要](图片路径)

一
    split() 是 Python 中的一个字符串方法，用于根据指定的分隔符将字符串拆分为列表。
    如果未指定分隔符，默认使用空格、换行符或制表符等空白字符。

    # 示例：使用空格分隔字符串
    sentence = "I love Python programming"
    words = sentence.split()
    print(words) # 输出: ['I', 'love', 'Python', 'programming']

    str.split(sep=None, maxsplit=-1)
    复制
    sep: 指定分隔符，默认为 None，表示使用所有空白字符。
    maxsplit: 指定最大拆分次数，默认为 -1，表示不限制拆分次数。

二
            file_ext = os.path.splitext(image_file)[1]
            if file_ext != ".jpg": #判断格式
            if file_ext == "jpg" or file_ext == "jpeg" or file_ext == "png":
            if file_ext not in ["jpg", "png", "jpeg"]:

"""
import base64
import logging
import os
import re
import time
from collections import deque
from pathlib import Path
from typing import Any, Tuple, Deque, List, Dict



from minio.deleteobjects import DeleteObject
from config.minio_config import minio_config
from utils.llm_utils import get_llm_client
from config.lm_config import lm_config
from processor.import_processor.base import BaseNode
from processor.import_processor.state import ImportGraphState
from utils.minio_utils import get_minio_client


class NodeMDImg(BaseNode):
    """
    MarkDown图片处理节点：多模态图片理解
    """

    name = "node_md_img"

    def process(self, state: ImportGraphState):
        print("node_md_img...图片处理节点")
        # 1 参数处理
        md_content,md_path_obj,images_dir = self._step_1_get_content(state)
        # print(f"md_content:",md_content)
        print("md_path_obj:",md_path_obj)
        print("images_dir:",images_dir)
        # 2 扫描图片,所有md图片位置信息,获得一个列表,md_content决定需要哪些有用图片(target_images)
        target_images = self._step_2_scan_images(md_content,images_dir)
        print("target_images:",target_images)

        # 3 模型理解,生成图片摘要(summaries)
        summaries = self._step_3_generate_summaries(md_path_obj.stem,target_images)
        # """
        # 图片摘要
        # 字典 dict[str,str]
        # 字典的key是图片的名字,字典的value是图片的摘要,图片的名字为文档的名字
        # """
        print("summaries:",summaries)

        # 4 上传minmo,上传图片,替换md内容
        new_md_content = self._step_4_upload_and_replace(md_path_obj.stem,target_images,summaries,md_content)
        print("new_md_content:",new_md_content)
        print("===============替换结果===============")

        # 5 备份更新state,原始文件md路径state["md_path"]备份原始文档内容,新md文件内容
        new_file_name = self._step_5_backup_new_md_file(state["md_path"],new_md_content)

        state["md_path"] = new_file_name
        state["md_content"] = new_md_content
        return state

    def _step_1_get_content(self, state) -> Tuple[str, Any, Any]:   # 返回类型三元组
        print("图片节点,_step_1_get_content...")
        # 1 校验参数
        md_path = state["md_path"]
        if not md_path:
            raise Exception("md_path参数不存在或错误")
        md_path_obj = Path(md_path)
        if not md_path_obj.exists():
            raise Exception("路径不存在...")

        md_content = state["md_content"]
        if not md_content:
            raise Exception("md_content参数不存在...")

        # 2 拼接images_dir,获取父目录 .parent
        images_dir = md_path_obj.parent / "images"

        return md_content,md_path_obj,images_dir

    def _step_2_scan_images(self, md_content, images_dir) -> List[Tuple[str, str, Tuple[str, str]]]:  #返回一堆图片名称 路径地址 上下文
        print("图片节点,_step_2_scan_images...")
        target_images = []  # 返回结果

        # 扫描 .listdir 查看这个文件夹下的所有内容以一个列表形式返回
        for image_file in os.listdir(images_dir):#扫描过程中判断图片是否有用，扫描结果放在target_images
            #获得image_file的后缀
            file_ext = os.path.splitext(image_file)[1].lower()  #file_ext =  image_file.split(".")[-1]   spilt指定 . 拆分成列表 -1 拿最后一段

            #判断图片是否支持
            if file_ext not in self.config.image_extensions:    # 父类BaseNode定义
                print(f"发现不支持的图片格式:{file_ext}")
                continue
            # 判断图片是否在md文档中被引用
            img_path = images_dir / image_file #当前图片完整路径    img_path = f"{images_dir}/{image_file}"
            context = self._find_image_in_md(md_content,image_file) #查找md文档中的图片是否存在,并带回上下文

            if not context: # 不仅判断not/true 还判断是否非空
                print("图片没在md文档中被引用")
                continue
            target_images.append((image_file,img_path,context))
        print(target_images)
        return target_images

    def _find_image_in_md(self, md_content,image_file,context_len: int = 100) ->Tuple[str,str] | None: #[上文,下文]
        # (1)在md文档中找到图片位置
        pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(image_file) + ".*?\)") #格式匹配 正则表达式  .*任意字符 ?非贪婪模式防止后面的 \ 被吞掉停止匹配  re.escape去掉特殊字符
        match = pattern.search(md_content)  #

        # (2)获得图片上下文
        if not match:   # 是否为空
            return None
        start,end = match.span()    # 返回图片开始位置和图片位置

        #字符串截取
        pre_text = md_content[max(0,start - context_len):start]
        post_text = md_content[end:min(len(md_content), (end + context_len))]
        return pre_text,post_text

    # 生成图片摘要信息
    def _step_3_generate_summaries(self, md_stem:str, target_images:List[Tuple[str,str,Tuple[str,str]]])->Dict[str,str]:   #   md_stem 文件夹名称     target_images (图片名称,图片路径,上下文)
        summaries = {}
        request_deque = deque() # 队列
        for image_file,image_path,context in target_images:   # 参数:图片,路径,上下文
            self._apply_api_rate_limit(request_deque,max_requests=10)
            # 调用vlm模型   滑动窗口限流(每分钟10次)

            summaries[image_file] = self._summarize_image(image_path,root_folder=md_stem,context=context)# key : value

        return summaries

    # 步骤3方法1滑动窗口
    # @staticmethod
    def _apply_api_rate_limit(self,
            request_times: Deque[float],
            max_requests: int,
            window_seconds: int = 60
    ) -> None:
        current_time = time.time()

        # 1. 清理滑动窗口外的过期请求时间戳，保证队列仅存窗口内的请求   当前时间减最早时间大于等于窗口时间
        while request_times and current_time - request_times[0] >= window_seconds:
            request_times.popleft()

        # 2. 窗口内请求数达上限，计算并阻塞等待剩余时间
        if len(request_times) >= max_requests:
            # 计算需要等待的时长（窗口总时长 - 最早请求已存在的时长）
            sleep_duration = window_seconds - (current_time - request_times[0])
            if sleep_duration > 0:
                logging.getLogger().info(
                    f"触发API速率限制，窗口{window_seconds}秒内最多{max_requests}次，需等待：{sleep_duration:.2f} 秒")
                time.sleep(sleep_duration)
                # 等待后更新当前时间，重新清理过期请求（避免等待期间有请求过期）
                current_time = time.time()
                while request_times and current_time - request_times[0] >= window_seconds:
                    request_times.popleft()

        # 3. 记录当前请求时间戳，加入滑动窗口队列
        request_times.append(current_time)
        logging.getLogger().info(f"API请求时间戳已记录，当前{window_seconds}秒窗口内请求数：{len(request_times)}")

    # 步骤3方法2视觉模型图片摘要
    # @staticmethod
    def _summarize_image(self,image_path, root_folder, context) -> str:

        # 图片
        with open(image_path, "rb") as image_file:
            base64_str = base64.b64encode(image_file.read()).decode("utf-8")
        # 提示词
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"""这是"{root_folder}"文件中的一张图片，图片上文部分为"{context[0]}"，下文部分为"{context[1]}"，请用中文简要总结这张图片的内容，用于 Markdown 图片标题。"""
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
        # 模型(vlm)
        vlm = get_llm_client(lm_config.vl_model)

        # 调用结果
        response = vlm.invoke(messages)
        return response.content.strip().replace("\n", "")   #返回内容摘要 去掉空格和多余字符.strip().replace("\n", "")


    def _step_4_upload_and_replace(
            self,
            doc_stem:str,
            target_images:List[Tuple[str,str,tuple[str,str]]],
            summaries:dict,md_content:str
    ):
        # (1)获取minio客户端
        minio_client = get_minio_client()
        minio_img_dir = minio_config.img_dir
        if minio_img_dir :  #= minio_config.img_dir
            upload_dir = f"{minio_img_dir}/{doc_stem}"
        else :
            upload_dir = doc_stem

       # (2)清楚可能重复目录
        self._clean_minio_diretory(minio_client,upload_dir)

        # (3)上传图片,返回urls 批量上传
        urls = self._upload_images_batch(minio_client,upload_dir,target_images)
        print("===============上传中===============")
        print("urls",urls)

        # 4 将urls和summaries合并
        image_info = self._merge_summary_and_url(summaries,urls)
        print("===============合并中===============")
        print("image_info",image_info)
        # 5 替换md中的图片信息
        new_md_content = self._process_md_file(md_content,image_info)

        return new_md_content

    # 步骤4 方法1 清理
    def _clean_minio_diretory(self, minio_client, upload_dir):
        print("正在删除重复文件")
        objects_to_delete = minio_client.list_objects(minio_config.bucket_name,prefix=upload_dir,recursive=True)    #递归子目录删除,返回要删除的图片的列表
        delete_list = [DeleteObject(obj.object_name) for obj in objects_to_delete]
        print("delete_list",delete_list)
        if delete_list:
            generator = minio_client.remove_objects(minio_config.bucket_name,delete_list)
            for obj in generator:
                print(f"{obj.object_name}已经被删除...")

    # 步骤4 方法2 上传图片返回urls
    def _upload_images_batch(self, minio_client, upload_dir:str, target_images:list[Tuple[str,str,Tuple[str,str]]]):
        urls = {}
        #{'obj04.jpg':'http://92.168.10.150:9000/knowledge//hak180产品安全手册/0bj04.jpg'}

        for image_file,image_path,_ in target_images:
            object_name = f"{upload_dir}/{image_file}"
            minio_client.fput_object(
                bucket_name=minio_config.bucket_name,
                object_name=object_name,
                file_path=image_path,
                content_type=f"image/{os.path.splitext(image_path)[1][1:]}")
            url = f"http://{minio_config.endpoint}/{minio_config.bucket_name}/{object_name}"
            urls[image_file] = url
        return urls

    #步骤4 方法3 合并
    def _merge_summary_and_url(self, summaries:Dict[str,str], urls:Dict[str,str])->Dict[str,Tuple[str,str]]:
        print("图片节点,步骤4合并摘要和url...")
        image_info = {}
        for image_file,summary in summaries.items():
            if url := urls.get(image_file): #海象
                image_info[image_file] = (summary,url)

        return image_info


    #步骤4 方法4 处理md文件替换 ！[图片摘要](图片路径)
    def _process_md_file(self, md_content:str, image_info:Dict[str,Tuple[str,str]]) -> str:
        for image_file,(summary,url) in image_info.items():
            pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(image_file) + ".*?\)")
            md_content = pattern.sub(lambda m:f"![{summary}]({url})",md_content)   #把md_content按照上面的正则内容进行替换

        return md_content

    #步骤5 备份新md文件
    def _step_5_backup_new_md_file(self, md_path, new_md_content: str):
        print("图片节点，备份新文档")
        new_md_file_name = os.path.splitext(md_path)[0] + "_new.md"
        with open(new_md_file_name, "w", encoding="utf-8") as f:    #new_md_file_name要写的文件路径
            f.write(new_md_content)
        return new_md_file_name




if __name__ == "__main__":
    # md_path = "E:\\output\\hak180产品安全手册\\hak180产品安全手册.md"
    # md_path_obj = Path(md_path)
    # print(type(md_path_obj.parent))
    # images_dir = md_path_obj.parent / "images"
    # print(type(images_dir))
    # print(images_dir)
    with open("E:\\output\\hak180产品安全手册\\hak180产品安全手册.md", "r", encoding="utf-8") as f:
    # with open("F:\\output\\hak180产品安全手册\\hak180产品安全手册.md", "r", encoding="utf-8") as f:
        md_content = f.read()
    init_state = {
        "md_path": "E:\\output\\hak180产品安全手册\\hak180产品安全手册.md",
        # "md_path": "F:\\output\\hak180产品安全手册\\hak180产品安全手册.md",
        "md_content": md_content
    }

    node = NodeMDImg()
    # response = node.process(init_state)
    response = node(init_state)
    print(response)