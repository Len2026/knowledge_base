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
from pathlib import Path
from typing import Any
import os
from processor.import_processor.base import BaseNode
from processor.import_processor.state import ImportGraphState


class NodeMDImg(BaseNode):
    """
    MarkDown图片处理节点：多模态图片理解
    """

    name = "node_md_img"

    def process(self, state: ImportGraphState):
        print("node_md_img...图片处理节点")
        # 1 参数处理
        md_content,md_path_obj,images_dir = self._step_1_get_content(state)
        print(md_content)
        print(md_path_obj)
        print(images_dir)
        # 2 扫描图片,所有md图片位置信息,获得一个列表,md_content决定需要哪些有用图片(target_images)
        target_images = self._step_2_scan_images(md_content,images_dir)
        #
        # # 3 模型理解,生成图片摘要(summaries)
        # summaries = self._step_3_generate_summaries(md_path_obj.stem,target_images)
        # """
        # 字典类型列表 list[str,any] 字典的key是图片的名字,
        # 字典的value是图片的摘要,图片的名字为文档的名字
        # """
        #
        # # 4 上传minmo,上传图片,替换md内容
        # new_md_content = self._step_4_upload_and_replace(md_path_obj.stem,target_images,summaries)
        #
        # # 5 备份更新state,原始文件md路径state["md_path"]备份原始文档内容,新md文件内容
        # new_file_name = self.step_5_backup_new_md_file(state["md_path"],new_md_content)

        return state

    def _step_1_get_content(self, state) -> tuple[str, Any, Any]:   # 返回类型三元组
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
    def _step_2_scan_images(self, md_content, images_dir) -> list[str]:  #返回一堆路径地址
        print("图片节点,_step_2_scan_images...")
        target_images = []  # 返回结果

        # 1 扫描 .listdir 查看这个文件夹下的所有内肉以一个列表形式返回
        for image_file in os.listdir(images_dir):#扫描过程中判断图片是否有用，扫描结果放在target_images
            #获得image_file的后缀
            file_ext =  image_file.split(".")[-1]   # spilt指定 . 拆分成列表 -1 拿最后一段

            #判断图片是否支持
            if file_ext not in self.config.image_extensions:    # 父类BaseNode定义
                print(f"发现不支持的图片格式:{file_ext}")
                continue
            # 判断图片是否在md文档中被引用
            img_path = images_dir / image_file # img_path = f"{images_dir}/{image_file}"
            # 图片路径

            if not :
                print("图片没有在md文档中被引用...")

        return target_images




    # def _step_3_generate_summaries(self, stem, target_images):
    #     pass
    #
    # def _step_4_upload_and_replace(self, stem, target_images, summaries):
    #     pass
    #
    # def step_5_backup_new_md_file(self, param, new_md_content):
    #     pass


if __name__ == "__main__":
    # md_path = "D:\\LLM-v1.0.0.pdf"
    # # md_path = "F:\output\hak180产品安全手册\hak180产品安全手册.md"
    # md_path_obj = Path(md_path)
    # print(type(md_path_obj.parent))
    # images_dir = md_path_obj.parent / "images"
    # print(type(images_dir))
    # print(images_dir)
    with open("D:\\LLM-v1.0.0.md", "r", encoding="utf-8") as f:
    # with open("F:\\output\\hak180产品安全手册\\hak180产品安全手册.md", "r", encoding="utf-8") as f:
        md_content = f.read()
    init_state = {
        "md_path": "D:\\LLM-v1.0.0.md",
        # "md_path": "F:\\output\\hak180产品安全手册\\hak180产品安全手册.md",
        "md_content": md_content
    }

    node = NodeMDImg()
    # response = node.process(init_state)
    response = node(init_state)
    print(response)