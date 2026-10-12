from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError, FileProcessingError
from processor.import_processor.state import ImportGraphState
from pathlib import Path
from config.mineru_config import mineru_config


class NodePDFToMD(BaseNode):
    """
    PDF 转 Markdown 节点：PDF结构化解析
    """

    name = "node_pdf_to_md"

    def process(self, state: ImportGraphState):
        print("node_pdf_to_md...pdf文档转md文档")

        #1 检查路径参数是否非空，pdf_path,file_dir
        pdf_path_obj,output_dir_obj = self._step_1_validate_paths(state)

        #2 上传mineru，轮询结果（下载地址）
        zip_url = self._setp_2_upload_and_pull(pdf_path_obj)

        #3 下载和解压
        md_path = self._step_3_download_and_extract(zip_url,output_dir_obj,pdf_path_obj.stem)#.stem提取文件名

        #4 读取md文本内容
        with open(md_path,'r',encoding='utf-8') as f:
            md_content = f.read()

        #5更新state全局状态
        state["md_content"] = md_content
        state["md_path"] = md_path

        return state

    def _step_1_validate_paths(self, state: ImportGraphState):
        print("_step_1_vaildate_paths...")
        pdf_path = state.get("pdf_path")
        if not pdf_path:
            raise StateFieldError(message="pdf_path路径参数为空")

        file_dir = state.get("file_dir")
        if not file_dir:
            raise StateFieldError(message="file_dir路径参数为空")

        #Path()封装路径对象

        pdf_path_obj = Path(pdf_path)
        file_dir_obj = Path(file_dir)

        if not pdf_path_obj.exists():
            raise FileProcessingError(message="pdf文件不存在")

        if not file_dir_obj.exists():
            raise FileProcessingError(message="输出路径不存在")


        #默认返回一个元组
        #函数返回的变量名和接收变量名不需要一致，只要返回顺序一致即可。
        return pdf_path_obj,file_dir_obj

    #获取下载链接
    def _step_2_upload_and_pull(self,pdf_path_obj):
        print("_step_2_upload_and_pull...")
        #从config\mineru_config.py模块获取 api_token 和 baseurl
        api_token = mineru_config.api_token
        base_url = mineru_config.base_url
        url = f"{base_url}/file-urls/batch"#申请批量上传链接
        #mineru官方api文档获取模板
        header = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_token}"
        }
        data = {
            "files": [
                {"name": "demo.pdf", "data_id": "abcd"}
            ],
            "model_version": "vlm"
        }


    def _step_3_download_and_extract(self,zip_url,output_dir_obj,file_name):
        print("_step_3_download_and_extract...")