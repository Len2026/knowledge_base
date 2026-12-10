from pathlib import Path

from dotenv import load_dotenv

from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError, FileProcessingError, ValidationError
from processor.import_processor.state import ImportGraphState

import os

load_dotenv()

class NodeEntry(BaseNode):
    """
    入口节点：任务分发
    走完返回ImportGraphState
    """

    name = "node_entry"

    # 第一步：检查是否提供了路径
    def process(self, state: ImportGraphState):
        print("node_entry...校验和判断传入参数...，入口节点功能")
        #state["is_pdf_read_enabled"]=True#测试代码假数据
        import_file_path = state.get("import_file_path")

        if not import_file_path:
            raise StateFieldError(message=f"文件参数不存在: {import_file_path}")

        # 第二步：将路径字符串转换为路径对象
        import_file_path_obj = Path(import_file_path)#工具类Path，将字符串转化成路径对象
        # 第三步：检查路径是否存在 .exists()
        if not import_file_path_obj.exists():
            raise FileProcessingError (message="文件不存在")
        #防止用户传入文件夹
        # if not import_file_path_obj.is_file():
        #     raise FileProcessingError(message=f"路径不是普通文件{import_file_path}")

        # #判断文件格式并设置状态 
        # if import_file_path_obj.suffix == ".pdf":
        #     state["is_pdf_read_enabled"] = True
        #     state["pdf_path"] = import_file_path
        # elif import_file_path_obj.suffix == ".md":
        #     state["is_md_read_enabled"] = True
        #     state["md_path"] = import_file_path
        # else:
        #     raise ValidationError(message=f"该文件的后缀格式:{import_file_path_obj.suffix}不支持的文件格式")

        #判断文件格式并设置状态
        suffix = import_file_path_obj.suffix.lower()#把后缀都变为小写
        if suffix == ".pdf":
            state["is_pdf_read_enabled"] = True
            state["pdf_path"] = str(import_file_path_obj)
        elif suffix == ".md":
            state["is_md_read_enabled"] = True
            state["md_path"] = str(import_file_path_obj)
            with open(import_file_path_obj, 'r', encoding='utf-8') as f:
                md_content = f.read()
            state["md_content"] = md_content
        else:
            raise ValidationError(message=f"不支持的文件格式：{suffix}")

        #变量或表达式             数据类型    值
        #import_file_path       str     "E:/AI/test.md"
        #import_file_path_obj        Path    路径对象
        #str(import_file_path_obj)   str     "E:\\AI\\test.md"
        # p = Path("E:/AI/test.md")
        # p.name  # test.md  文件名+后缀
        # p.stem  # test     纯文件名，无后缀
        # p.suffix  # .md      文件后缀
        # p.parent  # E:\AI    所在目录

        state["file_title"] = import_file_path_obj.stem
        # state["file_dir"] = r"E:\output"
        state["file_dir"] = os.getenv("FILE_DIR") # 创建输出目录
        # 第六步：返回更新后的工作流状态
        return state

if __name__ == "__main__":
    # 1. 先把 logging 配好，必须在执行节点之前
    from processor.import_processor.base import setup_logging

    setup_logging()  # root 变 INFO + 加 StreamHandler

    # 2. state 用真字典，别塞进构造函数
    init_state = {"import_file_path": r"D:\尚硅谷\LLM-v1.0.0.pdf"}

    # 3. 只实例化一次，然后"调用"它 → 触发 __call__
    node = NodeEntry()
    result = node(init_state)  # __call__(state) → process(state)

    print(result)