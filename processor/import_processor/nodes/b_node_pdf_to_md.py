"""
一：
    导入模块：
        Python 自带的工具箱：time、zipfile、pathlib

        第三方工具箱：requests

        你自己项目中的模块：mineru_config、BaseNode、ImportGraphState

    import time
        用来获取当前时间、计算耗时、暂停程序
        代码用它实现 MinerU 解析任务的轮询和超时控制
    import zipfile
        Python 自带的 ZIP 压缩包处理模块
        代码用它解压 MinerU 返回的 ZIP 文件
    import requests
        常用的 Python HTTP 请求库
        代码用它调用 MinerU 的 API，包括申请上传地址、上传文件、轮询解析结果和下载 ZIP

    mineru_config
        你自己项目中的配置对象，用来读取 API Token 和 API 基础地址
    BaseNode
        项目中自定义的节点基类。当前节点继承它，可能复用日志、调用入口等公共能力。
    ImportGraphState
        定义的工作流状态类型，用来描述 state 中可以存放哪些数据。

    三个自定义异常类
        用于区分状态参数错误、文件处理错误和 PDF 转换错误
二：
    响应示例（本地文件批量上传解析）
    {
      "code": 0,
      "data": {
        "batch_id": "2bb2f0ec-a336-4a0a-b61a-241afaf9cc87",
        "file_urls": ["https://***"]
      },
      "msg": "ok",
      "trace_id": "c876cd60b202f2396de1f9e39a1b0172"
    }
    python：dict字典       通用：JSON

    响应示例（批量获取任务结果）
    {
      "code": 0,
      "data": {
        "batch_id": "2bb2f0ec-a336-4a0a-b61a-241afaf9cc87",
        "extract_result": [
          {
            "file_name": "example.pdf",
            "state": "done",
            "err_msg": "",
            "full_zip_url": "https://cdn-mineru.openxlab.org.cn/pdf/018e53ad-d4f1-475d-b380-36bf24db9914.zip"
          },
          {
            "file_name": "demo.pdf",
            "state": "running",
            "err_msg": "",
            "extract_progress": {
              "extracted_pages": 1,
              "total_pages": 2,
              "start_time": "2025-01-20 11:43:20"
            }
          }
        ]
      },
      "msg": "ok",
      "trace_id": "c876cd60b202f2396de1f9e39a1b0172"
    }

三：
    必填键用 []：没有就是数据坏了，早点报错反而好查
    可选键用 .get()：没有也正常，比如 result.get("msg")

    if result["code"]!=0
        raise Exception("被服务器拒绝")
    这段 MinerU 代码，code 是接口保证会返回的必填字段，
    而且后面 result["data"]["batch_id"] 本来也是用的 []，
    所以原写的 result["code"] 是合适的，不用改。

    如果换成 .get("code") 也能跑，只是要注意一个小坑：code 缺失时它返回 None，
    None != 0 同样会进 raise Exception("被服务器拒绝")，不会崩，
    但报错原因其实是“返回结构坏了”，不是“被拒绝”，排查时容易被误导。

四：
    batch_id = result["data"]["batch_id"]
    file_urls = result["data"]["file_urls"]
    这两行就是从 result 这个嵌套字典里，把真正有用的两个值拆出来、起个简短的名字，方便后面用。
    因为 result 的结构是两层的：
    result = {
        "code": 0,
        "msg": "ok",
        "data": {   # <- 先要进这一层
            "batch_id": "e4488ea1-...",
            "file_urls": ["https://mineru.oss-.../api-upload/...?Signature=..."]
        }
    }
    所以要连写两个 []：
    batch_id = result["data"]["batch_id"]
    #          └ 先取 data 字典 ─┘└ 再取里面的 batch_id ─┘
    # 结果：str，比如 "e4488ea1-..."
    # 这是这一批任务的唯一编号，后面靠它去查解析结果：
    # GET /extract-results/batch/{batch_id}

    file_urls = result["data"]["file_urls"]
    # 结果：list[str]，上传地址的列表
    # 你这次只提交了 1 个文件名，所以列表里只有 1 个元素：file_urls[0]
    # 下一步就是把 PDF 用 PUT 传到 file_urls[0] 这个地址去
        简单说：batch_id 是回头查结果的凭证，file_urls 是马上上传文件的去处。
        前面的 code 检查只是确认服务器同意了，这两行才是把成果拿出来。

        和上一问呼应一下：这两个都是必填字段，真缺了就说明返回坏了，
        所以这里用 ["..."] 而不是 .get() 是对的，缺了直接 KeyError 报错。

五：
    拼接路径
    output_dir_obj / f"{pdf_stem}_result.zip"
    # ↓ 先看左边是什么类型：Path 对象
    # ↓ 于是去 Path 类里找 __truediv__，把右边的字符串喂给它
    output_dir_obj.__truediv__("LLM-v1.0.0_result.zip")
    # ↓ 它内部按当前系统补上分隔符、组成新路径，返回一个新的 Path 对象
    # → Path("E:\\output\\LLM-v1.0.0_result.zip")

    同一个 /，结果做什么完全由左边对象的类型决定：
    10 / 2                    # 左边是 int → 做除法，得到 5
    Path("E:\\output") / "a"  # 左边是 Path → 做拼接，得到 E:\\output\a
    "E:\\output" / "a"        # 左边是 str → str 没定义这个方法，直接 TypeError


六：
    with zipfile.ZipFile(zip_save_path, "r") as zip_file_obj:   #压缩包对象，"r"只读打开
        zip_file_obj.extractall(extract_target_dir)
        print("解压完成...")
    再全量解压：
        extractall(extract_target_dir) 才是真动手的一行：
        把清单里的文件全部解出来，按它们在包里记录的相对路径，原样重建到 extract_target_dir 下面。
        它的返回值是 None，所以代码没有拿变量去接

"""

import time
import zipfile

import requests

from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError, FileProcessingError, PdfConversionError
from processor.import_processor.state import ImportGraphState
from pathlib import Path
from config.mineru_config import mineru_config

#定义节点类 NodePDFToMD
class NodePDFToMD(BaseNode):
    """
    PDF 转 Markdown 节点：PDF结构化解析

    NodePDFToMD 继承 BaseNode
    """

    name = "node_pdf_to_md" # 类属性，节点的名称


    #预期 state 符合 ImportGraphState 所描述的数据结构

    def process(self, state: ImportGraphState):
        print("node_pdf_to_md...pdf文档转md文档...")

        #1 检查路径参数是否非空，pdf_path,file_dir
        pdf_path_obj,output_dir_obj = self._step_1_validate_paths(state)
        "根据step_1返回值按顺序赋值"

        #2 上传mineru，轮询结果（下载地址）
        zip_url = self._step_2_upload_and_pull(pdf_path_obj)
        # print(f"下载链接地址:{zip_url}")

        #3 下载和解压
        md_path = self._step_3_download_and_extract(zip_url,output_dir_obj,pdf_path_obj.stem)#.stem提取文件名
        #pdf_path_obj = Path(pdf_path)
        #pdf_path_obj.stem = Path(pdf_path).stem  stem是属性不是方法

        #4 读取md文本内容
        with open(md_path,'r',encoding='utf-8') as f:
            md_content = f.read()

        #5更新state全局状态
        state["md_content"] = md_content
        state["md_path"] = md_path

        return state

    @staticmethod
    def _step_1_validate_paths(state: ImportGraphState):
        print("_step_1_validate_paths...")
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
        request_upload_url = f"{base_url}/file-urls/batch"  # 申请批量上传链接
        #mineru官方api文档获取模板 url：https://mineru.net/api/v4/file-urls/batch
        header = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_token}"
        }
        data = {
            "files": [
                {"name": pdf_path_obj.name} #数组集合
            ],
            "model_version": "vlm"
        }

        #request   python原生库处理http请求
        response = requests.post(request_upload_url, headers=header, json=data)
        """
        └─ 1. 先运行右边：post() 真的发出请求，并原地等 MinerU 回复
        └─ 2. post() 返回一个 Response 对象
        └─ 3. 最后把这个对象赋值给左边的变量 response
        
        response  # Response 对象
        ├─ status_code = 200                      # int，HTTP 状态码
        ├─ reason = "OK"
        ├─ ok = True
        ├─ url = "https://mineru.net/api/v4/file-urls/batch"  # 你实际请求的地址，取决于 base_url
        ├─ headers = {"Content-Type": "application/json", ...}  # 类字典，服务器的响应头
        └─ text = '{"code": 0, "msg": "ok", "data": {...}}'    # str，响应正文的原始文本
        """
        # print(response.text,type(response))
        # <class 'requests.models.Response'>
        if response.status_code != 200 :#判断http是否连接服务器
            raise Exception(f"{request_upload_url}链接失败")
        result = response.json()    #使用JSON解response，result里装响应示例
        "response 是对象，response.json() 之后得到的 result 才是字典"
        if result.get("code")!= 0:  #result["code"]
        # result = {}  # 假如服务器返回了残缺的数据
        # result["code"]  # 直接报错 KeyError: 'code'，程序当场崩掉
        # result.get("code")  # 不报错，返回 None
        # result.get("code", -1)  # 不报错，返回你给的默认值 -1
            raise Exception("被服务器拒绝")
        batch_id = result["data"]["batch_id"]#将来取下载地址的id
        file_urls = result["data"]["file_urls"]#上传链接地址(列表)
        print(batch_id)#测试
        print(file_urls)#测试

        #上传文件
        with open(pdf_path_obj,"rb") as f:  # 二进制只读打开,赋值给f，用 with 是保证这段跑完（哪怕中间报错）文件自动关闭
            res_upload = requests.put(file_urls[0],data=f)
            if res_upload.status_code != 200:
                raise Exception(f"{file_urls[0]}链接失败")
            print("文件上传成功...")

        #轮询获取任务结果（下载链接）
        pull_url = f"{base_url}/extract-results/batch/{batch_id}"    # base_url = mineru_config.base_url
        start_time = time.time()  # 记录开始时间
        timeout_seconds = 600  # 最大超时时间
        pull_interval = 3  # 轮询间隔时间
        self.logger.info(f"【任务轮询】最大超时：{timeout_seconds}s，batch_id：{batch_id}")# BaseNode 给每个节点配的日志器，比 print 更正式的输出通道
        while True: # 条件写成真，开始无条件循环
            cost_time = time.time() - start_time
            if cost_time > timeout_seconds:
                raise Exception("请求超时")

            try:
                res_pull = requests.get(pull_url, headers=header, timeout=10)
            except Exception as e:  #把接住的那个异常对象顺手装进变量 e
                print(f"请求失败，重新尝试{e}")
                time.sleep(pull_interval)
                continue

            if res_pull.status_code != 200:
                raise Exception("链接失败...")

            # 查结果
            pull_data = res_pull.json() # 解析成JSON
            if pull_data.get("code") != 0:
                raise Exception("文档解析服务器异常...")

            extract_results = pull_data["data"]["extract_result"]
            extract_result = extract_results[0] #单
            extract_state = extract_result["state"]

            if extract_state == "done":
                print("任务完成，获得下载链接...")
                full_zip_url = extract_result["full_zip_url"]
                return full_zip_url
            elif extract_state == "failed":
                err_msg = extract_result.get("err_msg", "未知错误，无具体信息")
                raise PdfConversionError(f"【任务轮询】解析任务失败！batch_id：{batch_id}，错误信息：{err_msg}")
            else:
                self.logger.info(f"【任务轮询】处理中... 已耗时{int(cost_time)}s，状态：{extract_state}， batch_id：{batch_id}")
                time.sleep(pull_interval)


    def _step_3_download_and_extract(self,zip_url,output_dir_obj,pdf_stem):
        """下载文件地址，输出路径对象(file_dir_obj = Path(file_dir)，原始文件名"""
        print("_step_3_download_and_extract...")

        # 1 下载
        response = requests.get(zip_url)
        # response（Response 对象）
        # ├─ status_code = 200          # 这次下载成没成，下面那行 if 查的就是它
        # ├─ url         = zip_url      # 实际请求的地址
        # ├─ headers     = {...}        # 服务器附带的说明信息，如类型、大小
        # └─ content     = b'PK\x03\x04...'   # 正文：一整包 ZIP 的原始字节

        if response.status_code != 200:
            raise Exception("下载失败...")
        zip_save_path = output_dir_obj / f"{pdf_stem}_result.zip"
        with open(zip_save_path,"wb") as f: # 以二进制形式写   with open("路径","wb") as f
            f.write(response.content)

        # 2 创建输出目录
        extract_target_dir = output_dir_obj / f"{pdf_stem}"
        extract_target_dir.mkdir(parents=True, exist_ok=True)

        # 3 解压
        with zipfile.ZipFile(zip_save_path, "r") as zip_file_obj:   #压缩包对象，"r"只读打开
            zip_file_obj.extractall(extract_target_dir)
        print("解压完成...")

        # 4 重命名
        target_md_file = extract_target_dir / "full.md" # → E:\output\LLM-v1.0.0\full.md
        new_md_path = target_md_file.with_name(f"{pdf_stem}.md")    # → E:\output\LLM-v1.0.0\LLM-v1.0.0.md
        """with_name() 只换路径的最后一截,也就是文件名,目录不变.这一行只是算出一个新 Path 对象,磁盘上的文件还没动."""
        target_md_file.rename(new_md_path)  #target_md_file.replace(new_md_path)
        """
        操作系统层面把 full.md 改名为 LLM-v1.0.0.md。内容一个字节都不变，原来的 full.md 这个路径随之不存在了。
        它的返回值本来是一个新的 Path，但代码没用变量去接，因为要用的路径前面已经算好在 new_md_path 里了。
        """
        self.logger.info(f"【MD重命名】重命名成功,文件名：{pdf_stem}.md")

        return str(new_md_path.absolute())  # absolute() 把它补成绝对路径

# if __name__ == "__main__":
#     init_state = {
#         "pdf_path": "D:\\LLM-v1.0.0.pdf",
#         "file_dir": r"E:\\output"
#     }
#
#     node = NodePDFToMD()
#     # response = node.process(init_state)
#     response = node(init_state)
#     print(response)




