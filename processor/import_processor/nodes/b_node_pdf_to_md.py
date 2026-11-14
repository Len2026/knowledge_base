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
    # ↓ 它内部按当前系统补上分隔符、组成新路径,返回一个新的 Path 对象
    # → Path("E:\\output\\LLM-v1.0.0_result.zip")

    同一个 /，结果做什么完全由左边对象的类型决定：
    10 / 2                    # 左边是 int → 做除法,得到 5
    Path("E:\\output") / "a"  # 左边是 Path → 做拼接,得到 E:\\output\a
    "E:\\output" / "a"        # 左边是 str → str 没定义这个方法,直接 TypeError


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
        # "根据step_1返回值按顺序赋值"

        #2 上传mineru，轮询结果（下载地址）
        zip_url = self._step_2_upload_and_pull(pdf_path_obj)
        print(f"下载链接地址:{zip_url}")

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


    def _step_1_validate_paths(self,state: ImportGraphState):
        print("_step_1_validate_paths...")
        pdf_path = state.get("pdf_path")
        if not pdf_path:
            raise StateFieldError(message="pdf_path路径参数为空",node_name=self.name)

        file_dir = state.get("file_dir")
        if not file_dir:
            raise StateFieldError(message="file_dir路径参数为空",node_name=self.name)

        #Path()封装路径对象
        pdf_path_obj = Path(pdf_path)
        file_dir_obj = Path(file_dir)

        if not pdf_path_obj.exists():
            raise FileProcessingError(message="pdf文件不存在",node_name=self.name)

        if not file_dir_obj.exists():
            raise FileProcessingError(message="输出路径不存在",node_name=self.name)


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
        # └─ 1. 先运行右边：post() 真的发出请求，并原地等 MinerU 回复
        # └─ 2. post() 返回一个 Response 对象
        # └─ 3. 最后把这个对象赋值给左边的变量 response
        #
        # response  # Response 对象
        # ├─ status_code = 200
        # ├─ reason = "OK"
        # ├─ ok = True
        # ├─ url = "https://mineru.net/api/v4/file-urls/batch"  # 实际请求的地址，取决于 base_url
        # ├─ headers = {"Content-Type": "application/json", ...}  # 类字典，服务器的响应头
        # └─ text = '{"code": 0, "msg": "ok", "data": {...}}'    # str，响应正文的原始文本

        # print(response.text,type(response))
        # <class 'requests.models.Response'>
        if response.status_code != 200 :#判断http是否连接服务器
            raise Exception(f"{request_upload_url}链接失败")

        result = response.json()# "response 是对象，response.json() 之后得到的 result 才是字典"
        if result.get("code")!= 0:  #result["code"]
        # result = {}  # 假如服务器返回了残缺的数据
        # result["code"]  # 直接报错 KeyError: 'code',程序当场崩掉
        # result.get("code")  # 不报错，返回 None
        # result.get("code", -1)  # 不报错，返回你给的默认值 -1
            raise Exception("被服务器拒绝")
        batch_id = result["data"]["batch_id"]#将来取下载地址的id
        file_urls = result["data"]["file_urls"]#上传链接地址(列表)
        print("batch_id:",batch_id)
        print("file_urls:",file_urls)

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

if __name__ == "__main__":
    from processor.import_processor.base import setup_logging
    setup_logging()
    init_state = {
        "pdf_path": r"D:\尚硅谷\LLM-v1.0.0.pdf",
        "file_dir": r"E:\output"
    }

    node = NodePDFToMD()
    # response = node.process(init_state)
    response = node(init_state)
    print(response)

# E:\miniconda3\envs\klb\python.exe E:\AI\knowledge_base\processor\import_processor\nodes\b_node_pdf_to_md.py
# node_pdf_to_md...pdf文档转md文档...
# _step_1_validate_paths...
# _step_2_upload_and_pull...
# cc063f6e-d48e-49ea-9b90-7cdb9198b051
# ['https://mineru.oss-cn-shanghai.aliyuncs.com/api-upload/extract/2026-10-18/cc063f6e-d48e-49ea-9b90-7cdb9198b051/b176929e-5258-4e16-a1b5-4faf19dba36b.pdf?Expires=1792387139&OSSAccessKeyId=LTAI5t8fSGMgiRhQn4mpp926&Signature=svvWXln%2BFZzjoC0hV6bKa7ZphOE%3D']
# 文件上传成功...
# 任务完成，获得下载链接...
# _step_3_download_and_extract...
# 解压完成...
# {'pdf_path': 'E:\\掌柜智库课件0820\\2.资料\\04-设备手册汇总\\doc\\hak180产品安全手册.pdf',
# 'file_dir': 'E:\\\\output', 'md_content': '![](images/f93ddcd837fa399f0c165da43b0badb013c2961acc828a095c6d98f0a660dbca.jpg)  \nD01WD7001-00\n\nSCHN\n\n## HAK 180 烫金机\n\n产品安全手册（简体中文）\n\n感谢您购买 HAK 180 烫金机。\n\n在使用本设备之前，请先阅读本手册，包括所有预防措施。
# 阅读本手册后，请妥善保管。\n\n有关使用本设备的更多信息，请参阅使用说明书，
# 其可在兄弟 (中国)商业有限公司技术服务支持网站 http://www.95105369.com/Web/Manuals.aspx 上找到。建议您先通读使用说明书，再使用本设备。\n\n如需获得常见问题解答、故障排除和说明书，请访问\n\nhttp://www.95105369.com。\n\n对于本设备所有者不遵守本指南中规定的说明操作而导致的损害，Brother 不承担任何责任。\n\n•\t对于保养、调整或维修事宜，请联系 Brother 呼叫中心或您当地的Brother 经销商。\n\n•\t如果本设备工作不正常或发生任何错误，请关闭本设备，拔下所有电缆，然后联系 Brother 呼叫中心或您当地的 Brother 经销商。\n\n•\t本文档中提供的信息可能会随时更改，恕不另行通知。\n\n•\t严禁未经授权擅自复制或重制本文档的任何部分或全部内容。\n\n•\t请注意，对于使用通过本设备制作的产品造成的任何损坏或利润损失，或者故障、维修导致的数据消失或更改，或者第三方提出的任何索赔，我们不承担任何责任。\n\n## 警告\n\n不遵守说明和警告可能导致人员死亡或严重受伤。遵守这些指引以避免冒烟、发热、爆炸、火灾或人员受伤的风险。\n\n## 设备\n\n•\t请先阅读这本手册，再尝试操作本设备或尝试进行任何维护。不按照这些说明操作可能会提高发生人员受伤或财产损坏（包括火灾、触电、烧伤或窒息所致）的风险。对于本设备所有者不遵守本指南中规定的说明操作而导致的损害，Brother 不承担任何责任。\n\n•\t请勿在未去除所有包装材料的情况下使用本设备，包括本设备内部的任何附加的包装材料。否则可能会产生火灾的风险。\n\n•\t请勿拆解本设备。拆解本设备可能会导致火灾或触电。\n\n•\t请勿尝试自行维修本设备。打开或拆下盖子可能使您接触到危险电压点以及带来其他风险，并且可能使您的保修失效。对于所有维修事宜，请联系 Brother 呼叫中心或您当地的 Brother 经销商。\n\n•\t请在以下环境使用本设备：温度保持在 10 °C 和 32 °C 之间，湿度保持在 20% 和 80% 之间，无冷凝。\n\n•\t请勿使本设备受到阳光直射、过热、接触明火、腐蚀性气体、湿气或灰尘。否则可能产生触电、短路或火灾的风险，从而导致损坏设备和/ 或导致设备无法运行。\n\n•\t请勿将设备放在加热器、空调、电风扇或水附近。\n\n否则当水（包括加热/空调/通风设备所产生的冷凝水）接触本设备时可能产生短路或火灾的风险。\n\n•\t如果设备变得异常高温、冒烟、产生任何强烈味道，或者如果您意外在设备上倒入任何液体，请立即从电源插座拔掉设备的插头。请联系 Brother 呼叫中心或您当地的 Brother 经销商。\n\n•\t如果设备跌落或者已损坏，则有触电的可能性。请从电源插座中拔掉设备的插头，然后联系 Brother 呼叫中心或您当地的 Brother 经销商。\n\n•\t如果水、其他液体或金属物体进入设备内部，请立即从电源插座中拔掉设备的插头，然后联系 Brother 呼叫中心或您当地的 Brother经销商。\n\n•\t请勿在卡纸或有纸张散落在设备内部的情况下尝试使用本设备。纸张与定影单元长时间接触可能导致火灾。\n\n•\t请勿使用任何易燃物品、任何类型的喷雾剂包含酒精或氨水的有机溶剂/液体来清洁本设备的内部或外部。否则可能导致火灾。请改用无绒干抹布。有关如何清洁本设备的说明，请参阅使用说明书。\n\n•\t请勿将本设备放在化学品附近，或者将本设备放置在可能会泼溅到化学品的位置。万一化学品接触本设备，则存在火灾或触电的风险。特别是有机溶剂或液体（如苯、油漆稀释剂、抛光剂或除臭剂）可能导致塑料盖和/或电缆溶解或分解，从而产生火灾或触电的风险。这些化学品或其他化学品可能导致本设备故障或褪色。\n\n•\t本设备的包装中使用了塑料袋。塑料袋并不是玩具。为避免窒息的危险，请将这些塑料袋远离婴儿和儿童，并正确弃置这些塑料袋。\n\n•\t对于使用起搏器的用户：\n\n本设备可能会产生弱磁场。如果您在本设备附近感觉到起搏器工作不正常，请远离本设备，并立即咨询医生。\n\n•\t使用本设备之后短时间内，本设备的一些内部零件仍然处于极热状态。打开前盖时，请勿触摸以灰色标记的区域。存在烧伤的风险。先等待设备冷却下来，再触摸设备的内部零件。\n\n![](images/37eecd8ac02745dac415a628b51c26974067062c9b9747c069579fdaa99dbae9.jpg)  \n儎\u245fഴḽ䆜\u0a80ᛞ࠽व䀜\u1aae儎\u245fⲺ䇴༽䜞ԬȾ\n\n![](images/71f9e17a760882436455f7ddc3a5fd358ce821ceb6e598b76d013d93dc26c943.jpg)\n\n## 电源线\n\n•\t本设备通过 AC 220 V-240 V 50/60 Hz 电源供电。\n\n请勿将本设备连接到直流电源或逆变器（直流交流变换器）。存在火灾或触电的风险。\n\n•\t请勿用湿手触摸插头。这样可能导致触电。如果不确定您拥有哪种类型的电源，请联系合格的电工。\n\n•\t始终确保插头已完全插入。如果电源线磨损或损坏，请勿使用设备或用手触摸电源线。\n\n•\t设备内部有高压电极。\n\n先拔掉电源线，再清洁设备内部。拔出电源线时，不要拉电线，而是捏住插头往外拔。存在发生火灾、触电或设备故障的风险。\n\n•\t请勿将任何物体压在电源线上。\n\n•\t请勿将本设备放在人们可能踏过电源线的位置。\n\n•\t请勿将本设备放置在会使得拉伸或拉紧电源线的位置，否则电源线可能会磨损或损坏。\n\n•\t始终确保插头已完全插入。如果电源线磨损或损坏，请勿使用设备或用手触摸电源线。如果拔出设备的电源插头，请勿触摸损坏/ 磨损的部分。\n\n•\t请勿让设备压在电源线上。\n\n•\t请勿在雷暴天气期间使用本设备。存在闪电导致触电的潜在风险。\n\n•\t请勿使用任何非指定的电缆。否则可能导致火灾或人员受伤。必须按照使用说明书正确安装。\n\n•\t请勿让任何金属硬件或任何类型的液体落在设备的电源插头上。否则可能导致触电或火灾。\n\n•\tBrother 强烈建议您不要使用任何类型的延长线。\n\n•\t定期拔出电源插头进行清洁。使用干布清洁插头插脚根部以及插脚之间的位置。如果电源插头长时间插入在电源插座中，灰尘会堆积在插头插脚周围，这可能会导致短路，从而引起火灾。\n\n•\t本设备装有接地的插头。此插头只能插入接地的电源插座中。这是一项安全功能。如果您无法将插头插入到插座中，请让电工更换过时的插座。请勿试图破坏接地插头的作用。\n\n不遵守说明和警告可能导致人员中度或严重受伤。遵守这些指引以避免人员受伤。\n\n## 设备\n\n•\t将本设备放置在平整、水平且稳定的表面上（如桌面），避免震动和冲击。\n\n•\t将本设备放置在通风良好的环境中。\n\n•\t为了防止人员受伤，请谨慎操作，避免将手指放置在图中所示的区域中。\n\n![](images/944ad0b1ae642d4a65bc1b40c979beeb12bc30e6a409b9d9666ee013ff48cc60.jpg)\n\n![](images/3bf3b3639360a2c43c223a6ee46c44b27d54f4a79506a17a8b99e6ba4703df40.jpg)\n\n## 电源线\n\n•\t如果您长时间不会使用本设备，请从电源插座中拔掉电源线以确保安全。\n\n•\t本设备必须安装在可轻松使用电源插座的位置附近。如果发生意外情况，必须从电源插座中拔掉电源线以完全关闭电源。\n\n•\t请勿将手放在纸张边缘。纸张锋利的边缘可能导致受伤。\n\n## 为设备选择一个安全的位置\n\n•\t提起本设备时，请使用双手抓稳本设备的两侧。如果抓住的是进纸托板和出纸盒，它们可能会掉下来。必须通过将双手放在本设备下面来搬运本设备。\n\n![](images/0bc44b278a939f7ec6ff239a4423c46a74a6e07572150f9e912f5fa55e0f598d.jpg)  \n确保本设备的任何部位均未伸出设备所在的桌面或支架。特别是当本设备位于桌面、支架等边缘时，请勿让出纸盒打开。确保本设备位于平整、水平且稳定的表面上，避免震动。不遵守这些预防措施可能导致设备跌落，从而导致用户的人身伤害以及设备严重损坏。\n\n![](images/baa3590221a744dda3b19dfb126ddc6a3fd79b59cf19ff8d6793b51114c0d57b.jpg)\n\n“重要事项”表示可能导致财产损失或本设备功能丧失的潜在危险情况。\n\n## 设备\n\n如果遵守了操作说明进行操作，但是设备不能正确运行，请仅调整操作说明中涵盖的控制。错误调整其他控制可能导致损坏并且通常需要合格技术进行全面工作以将本设备恢复到正常操作。Brother不建议使用 Brother 正品烫金膜盒以外的其他品牌烫金膜盒。如果使用与本设备不兼容的耗材导致损坏本设备的任何零件，由此导致的任何维修可能不在保修范围内。\n\n## 电源线\n\n请勿将设备连接到受墙壁开关或自动计时器控制的电源插座，或者与大型设备或需要大量电力的其他设备连接到同一个电路中。否则可能会损坏电源。电源损坏还可能会从本设备的内存中删除信息，并且反复打开/关闭电源可能会损坏本设备。\n\n## 警告标签\n\n请勿撕下或损坏设备上的任何注意 /警告标签以及序列号标签。\n\n## 设备保修和责任\n\n本手册中的任何内容都将不会影响现有设备保修，也不应被视为授予任何其他设备保修。不遵循本手册中的安全说明可能导致本设备的保修失效。\n\n## 设备和电源线\n\n•\t请仅使用本设备随附的电源线。\n\n•\t不要在本设备周围放置任何物体。在紧急情况下，此类物体会阻碍接近电源插座。必须保证在需要时可以拔出设备的插头。\n\n•\t请遵守所有适用法规来处理本设备。\n\n## 产品中有害物质的名称及含量\n\n<table><tr><td>型号</td><td colspan="6">有害物质</td></tr><tr><td>HAK180</td><td>铅</td><td>汞</td><td>镉</td><td>六价铬</td><td>多溴联苯</td><td>多溴二苯醚</td></tr><tr><td>部件名称</td><td>(Pb)</td><td>(Hg)</td><td>(Cd)</td><td>(Cr(VI))</td><td>(PBB)</td><td>(PBDE)</td></tr><tr><td>框架L单元</td><td>×</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td></tr><tr><td>框架R单元</td><td>×</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td></tr><tr><td>中框架单元</td><td>×</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td></tr><tr><td>框架</td><td>×</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td></tr><tr><td>顶盖单元</td><td>×</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td></tr><tr><td>进纸器单元</td><td>×</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td></tr><tr><td>热熔器</td><td>×</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td></tr><tr><td>盖板</td><td>×</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td></tr><tr><td>标签</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td></tr><tr><td>金属薄片保持单元</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td></tr><tr><td>主电路板</td><td>×</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td></tr><tr><td>低压电源电路板</td><td>×</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td></tr><tr><td>选配件</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td></tr><tr><td>包装材料</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td><td>○</td></tr></table>\n\n本表格依据 SJ/T 11364 的规定编制。\n\n○：表示该有害物质在该部件所有均质材料中的含量均在GB/T26572 规定的限量要求以下。\n\n×：表示该有害物质至少在该部件的某一均质材料中的含量超出GB/T 26572 规定的限量要求。\n\n（由于技术的原因暂时无法实现替代或减量化）', 'md_path': 'E:\\output\\hak180产品安全手册\\hak180产品安全手册.md'}
#
# 进程已结束，退出代码为 0



