# ============================================================
# e 节点：NodeItemNameRecognition（主体名称识别节点）
# 注释版（按 d 节点的注释方式写）：只加注释，不改任何一行原逻辑
#   【定义】= 只是把类/函数定义出来，还没有运行
#   【运行第几步】= process() 真跑起来时，这一行在第几步被执行
#
# 这个节点在整条链里的位置：d 之后、f 之前
#   d 给它：state["file_title"]（整篇文档名）+ state["chunks"]（d 切好的切片列表）
#   它干的事：让大模型从切片内容里认出「这篇文档讲的是哪个商品/主体」，
#             把认出的名字 item_name 写回每一个 chunk，
#             再把 item_name 单独向量化，存进 Milvus 的 item_name 专用集合
#   它给后面留下的：state["item_name"]，且每个 chunk 里多了一个 "item_name" 键
#   注意：把 chunks 本身存进 Milvus 是后面 g 节点的事，不是这个节点
# ============================================================

import json  # 【定义】导入 json 模块；本文件只在最下面 __main__ 单测里用：把读到的 *_chunks.json 文本转回 Python 列表
from pathlib import Path  # 【定义】导入 Path；本文件目前只在 process() 里一段被注释掉的备份代码里出现，正文逻辑没有真正用到它
from typing import List, Dict

from langchain_core.messages import SystemMessage, HumanMessage  # 【定义】两种消息对象：SystemMessage=给模型定规则/角色的那条，HumanMessage=这一轮真正问模型的话；步骤3 组装消息时用
from pymilvus import DataType  # 【定义】Milvus 的字段类型枚举（如 VARCHAR、FLOAT_VECTOR）；步骤6 建表 schema 时用

from config.milvus_config import milvus_config  # 【定义】Milvus 配置对象；步骤6 从它身上取 milvus_url 和 item_name_collection（集合名）
from processor.import_processor.base import BaseNode  # 【定义】所有节点的父类；提供 __call__（包装 process）、self.logger、self.config，所以本类里能直接用 self.logger / self.config
from processor.import_processor.exceptions import StateFieldError  # 【定义】state 字段不合规时抛的专用异常；步骤1 校验 file_title / chunks 不过关时用
from processor.import_processor.prompt.item_name_recognition import ITEM_NAME_SYSTEM_PROMPT # 【定义】提示词模板，导入系统提示词 那个在步骤3 USER 模板导入使用会出错 用户提示词使用prompt
from processor.import_processor.state import ImportGraphState  # 【定义】整张图共用的 state 类型；只用作类型标注，运行时它就是一个普通 dict
from utils.embedding_utils import generate_embeddings  # 【定义】项目封装好的向量化入口（内部走 BGE-M3）；步骤5 用它把 item_name 变成稠密+稀疏向量，这也是 e 和 f 共用的同一个函数
from utils.llm_utils import get_llm_client  # 【定义】取大模型客户端；步骤3 用它拿到客户端后，再用 .invoke(消息列表) 调用模型
from utils.milvus_utils import get_milvus_client, escape_milvus_string  # 【定义】get_milvus_client=取 Milvus 客户端（单例）；escape_milvus_string=转义字符串，步骤6 拼删除的过滤表达式时用，防止名字里的引号把表达式弄坏


class NodeItemNameRecognition(BaseNode):
    # 【定义】e 节点类,继承 BaseNode,所以：
    #   1、在图里或单测里写 node(state),走的是父类 BaseNode.__call__,它再转调用下面的 process(state)
    #   2、self.config、self.logger 都是父类准备好的，这里不用自己建
    """
    主体识别节点：主体识别与标签提取
    """

    name = "node_item_name_recognition"  # 【定义】类属性:这个节点在图/任务映射里登记的名字,它不是文件名

    def process(self, state: ImportGraphState):
        # 【定义】节点主入口：只负责按顺序调度步骤1~6，自己不做具体活（和 d 的 process 一样，是总指挥）
        # 进来时 state 至少要有 file_title、chunks；出去时 state 多了 item_name，且每个 chunk 多了 item_name 键
        print("node_item_name_recognition...主体名称识别节点...")   # 【运行第1步】打印节点标记；单测时看到这行，才说明 process 真被调到了
        # 步骤1：提取并校验输入
        file_title, chunks = self._step_1_get_inputs(state)     # 【运行第2步】跳去 _step_1 取出并校验 file_title 和 chunks，返回的两个值拆开接住；注意接住的 chunks 和 state["chunks"] 是同一个列表对象，不是复制品，后面改它就等于改 state 里的

        # 步骤2：构建大模型识别的上下文
        context = self._step_2_build_context(chunks)    # 【运行第3步】跳去 _step_2：只取前 k 个 chunk 的「标题+内容」拼成一段有限长度的文本，给步骤3 的模型当识别依据
        # print(context)                                # 被注释掉的调试行：想看拼好的上下文长什么样时才取消注释，正式跑保持注释免得刷屏

        # 步骤3：调用大模型识别商品名称
        item_name = self._step_3_call_llm(file_title, context)    # 【运行第4步】跳去 _step_3：把 file_title + context 一起喂模型，拿回一个纯字符串 item_name；模型认不出时里面会兜底用 file_title 顶替，所以拿回来的 item_name 保证非空
        print(f"主体名称:" + item_name)                             # 【运行第5步】把认出的名字打出来核对；这里是 + 拼接字符串，写了 f 前缀但字符串里没有 {} 占位，所以这个 f 其实不起作用

        # 步骤4：回填商品名称到状态和切片
        self._step_4_update_chunks(state, chunks, item_name)  # 【运行第6步】跳去 _step_4：给每一个 chunk 字典原地加上 "item_name": item_name；因为 chunk 字典是同一个对象，state["chunks"] 里会同步看到，不需要再赋值回 state
        # chunks = state.get("chunks")  # 【运行第7步】再从 state 里取一次 chunks；和上面那个 chunks 是同一个列表，值没有变化，这行属于保险式重取，删掉也不影响结果
        for chunk in chunks:
            print(chunk)
        # 下面这一整段是被注释掉的调试备份：把回填后的 chunks 落盘成 *_new_chunks.json，方便肉眼检查
        # 和 d 不同：d 的 _step_6_backup 是正式步骤、真写文件；这里整段带 # 号，不取消注释就一行都不会跑
        # path = Path(state.get("md_path")).parent / f'{state.get("file_title")}_new_chunks.json'
        # with open(path, "w", encoding="utf-8") as f:
        #     json.dump(
        #         chunks,
        #         f,
        #         ensure_ascii=False,
        #         indent=2,
        #     )

        # 步骤5：为商品名称生成稠密/稀疏向量
        dense_vector, sparse_vector = self._step_5_generate_vectors(item_name)  # 【运行第8步】跳去 _step_5：只给 item_name 这一个字符串向量化（不是给 chunks 向量化，那是 f 节点的事）；返回两个值：dense_vector=稠密向量（1024 个浮点数的列表）、sparse_vector=稀疏向量（{词编号: 权重} 的字典）
        print("dense_vector的维度:",len(dense_vector))  # 【运行第9步】打印稠密向量长度核对维度；BGE-M3 正常应为 1024，若打印的不是 1024，说明模型路径/配置不对
        # dense_vector是浮点列表里面是向量

        # 步骤6：将数据存入Milvus向量数据库
        self._step_6_save_to_milvus(state, file_title, item_name, dense_vector, sparse_vector)  # 【运行第10步】跳去 _step_6：把 (file_title, item_name, 稠密向量, 稀疏向量) 这一条存进 item_name 专用集合；注意存的只有「名字这一条」，不是 chunks；它还会在末尾把 state["item_name"] 补上（靠 dict 原地修改生效，这个函数的返回值 process 并没有接）

        # 打印识别结果
        self.logger.info(f"--- 识别完成: {item_name} ---")  # 【运行第11步】用父类给的 logger 记一条日志；和 print 的区别：logger 按项目配置进日志系统，print 只出现在当前终端

        return state  # 【运行第12步】把改过的 state 交回给图：下一个节点拿到的 state 里已经有 item_name，且每个 chunk 都带着 item_name

    def _step_1_get_inputs(self, state):
        # 【定义】步骤1：从 state 里取 file_title 和 chunks 并逐项校验；任一项不过关就抛 StateFieldError，process 后面一步都不会再跑
        print("主体识别节点，_step_1_get_inputs...")  # 【运行】进入步骤1的标记行
        # 1、参数校验
        file_title = state.get("file_title")    # 用 .get() 取而不是 state["file_title"]：键不存在时 .get() 返回 None 不报错，把报错留给下面自己写的校验，报错信息更明确
        if not file_title:          # None 和 "" 都会进这里：说明上游没把文档名放进 state
            raise StateFieldError(field_name="file_title", message="文件标题不能为空", expected_type=str)  # 抛专用异常，并注明是哪个字段、期望什么类型；整张图会在这里停下

        chunks = state.get("chunks")            # 同理取切片列表；正常来自 d 写回的 state["chunks"]，单测时来自 __main__ 读入的 *_chunks.json
        if not chunks:              # None 或空列表 [] 都算没数据：没有切片就没有内容可识别，必须拦下（d 没把 sections 写回 chunks 时，就会断在这里）
            raise StateFieldError(field_name="chunks", message="chunks不能为空", expected_type=list)

        if not isinstance(chunks, list):        # 再查类型：有值但不是 list（比如误传了字符串或 dict）也要拦下，否则步骤2 的 chunks[:k] 会按错误的方式切
            raise StateFieldError(field_name="chunks", message="chunks数据类型不正确", expected_type=list)

        return file_title, chunks   # 校验全过，把两个值打包成元组返回给 process，process 那边用 file_title, chunks = ... 拆开接

    def _step_2_build_context(self, chunks):
        # 【定义】步骤2：把前几个 chunk 的「标题+内容」拼成一段长度受限的 context 文本
        # 为什么要限量：切片可能有很多，全喂给模型又慢又贵；认主体名通常只看开头几块就够了
        print("主体识别节点，_step_2_build_context...")  # 【运行】进入步骤2的标记行
        k = self.config.item_name_chunk_k               # 文本块限制：最多取前 k 个 chunk；self.config 来自父类，这个值在项目配置里定，不是写死在代码里的
        chunk_size = self.config.item_name_chunk_size   # 文本长度限制：context 总长度的上限（按字符数算）

        # 上下内容列表
        parts: List[str] = []   # 先把每个 chunk 拼成一个小字符串放进这个列表，最后再一次性 join 成整段，避免在循环里反复拼大字符串
        total_chars: int = 0    # 已经累计的字符数，边拼边记，用来判断什么时候该停
        for index, chunk in enumerate(chunks[:k], start=1):  # chunks[:k] 是切片，只取前 k 个，不够 k 个也不报错、有几个算几个；enumerate(..., start=1) 让 index 从 1 开始数，和人看的「切片1、切片2」对齐；每轮 chunk 是当前这一个切片字典，index 是它的序号
            # 上下文：title + content
            chunk_title = chunk.get("title", "").strip()  # 取本块标题：chunk 里没有 title 键时默认给 ""；strip() 去掉首尾的空白和换行
            chunk_content = chunk.get("content", "").strip()  # 取本块正文：同样是缺键给 ""、同样 strip()

            # 模型文本切片
            piece = f"切片{index}\n标题{chunk_title}\n内容{chunk_content}"  # 把一个 chunk 拼成带标签的三行文本：\n 是换行符；带上「切片N / 标题 / 内容」这些标签是给模型看的，帮它分清哪段是标题、哪段是正文
            parts.append(piece)  # 把拼好的这一块追加到 parts 列表末尾

            # 每片长度限制
            total_chars += len(piece)  # 把这一块的长度累加进去；注意顺序：是先 append 收进来、后计数，所以让总数突破上限的那一块已经被收进 parts 了
            if total_chars >= chunk_size:  # 累计长度达到或超过上限就停，不再取后面的 chunk
                break  # 跳出这个 for 循环，只是结束循环，不是退出函数，后面的 join 照常执行
        # 切片处理
        context = "\n\n".join(parts).strip()  # 把 parts 里的每块用一个空行（\n\n）连接成一整段文本；最后 strip() 去掉整段首尾的空白
        final_context = context[:chunk_size]  # 再硬截一刀兜底：保证最终长度绝不超过 chunk_size；因为上面是先收后判，拼好的 context 可能略微超长，这里把超出的尾巴切掉

        return final_context  # 把拼好并截好的 context 返回给 process，步骤3 就拿它当识别依据

    def _step_3_call_llm(self, file_title: str, context: str):
        # 【定义】步骤3：真正调用大模型的一步；进来的只有 file_title 和 context 两个普通字符串，这里不再直接碰 state
        print("主体识别节点,_step_3_call_llm...")  # 【运行】进入步骤3的标记行
        if not context:  # 兜底一：context 为空（步骤2 没拼出任何内容）就不调模型了，省掉一次调用
            return file_title  # 直接拿文件名顶替 item_name 返回，process 后面的步骤照常往下跑

        # ai
        llm_ai = get_llm_client()  # 取大模型客户端对象；用哪个模型、key 和地址都在 llm_utils 和配置里定，这里只管拿来用

        # 提示词
        # 下面 prompt 是一个 f 开头的多行字符串：里面的 {file_title} 和 {context} 两处，花括号会在运行时被真实值替换进去
        # 三引号里面的内容就是最终发给模型的原文，所以里面的文字和空行都不能当成注释去改，改了就等于改了提示词
        # 内容分三块：先给文件名，再给正文切片当依据，最后是 3 条要求（要带品牌型号的完整商品名、只返回名字本身不要解释、认不出就返回空字符串）
        prompt = f"""
        请从以下信息中识别出商品名称与型号：
        文件名：{file_title}

        正文切片（用于辅助识别）：
        {context}

        要求：
        1. 返回内容为字符串形式，最好是带品牌、型号和名称的完整商品名称。比如：苏伯尓5000W大功率电磁炉；
        2. 返回结果应该只包含商品名称，不要添加任何解释或其他内容；
        3. 如果无法识别商品名称,请返回空字符串。
        """
        message = [                                     # 把两条消息组装成一个列表发给模型，顺序不能反：先系统、后用户
            SystemMessage(ITEM_NAME_SYSTEM_PROMPT),     # 第一条是系统消息：项目里写好的系统提示词，给模型定识别的规则和角色，内容在 prompt/item_name_recognition.py 里
            HumanMessage(content=prompt)                # 第二条是用户消息：就是上面刚拼好的 prompt，也就是这一次具体要识别的材料
        ]
        response = llm_ai.invoke(message)               # 真正调用模型：把消息列表发出去，等模型返回一个 response 对象；这一步要走接口，是本节点最慢的一步
        item_name = getattr(response, "content", "").strip()    # 只取 response 的 content 属性当结果文本；用 getattr 而不是 response.content，是为了万一返回对象没有 content 属性时给 "" 而不报错；strip() 去掉结果首尾的空白和换行
        item_name = item_name.replace(" ", "").replace("\n", "").replace("\t", "").replace("\r", "")    # 再清一遍混在结果内部的杂质：空格、换行、制表符 \t、回车 \r 全部删掉，注意这是删掉、而不只是去首尾；一串 .replace().replace() 是从左到右一个接一个在前一个的结果上继续替换

        if not item_name:           # 兜底二：模型按要求返回了空字符串（认不出），或者清洗完之后变空了
            item_name = file_title  # 同样拿文件名顶替，保证交出去的 item_name 永远非空，步骤4、5、6 就不用再判空

        return item_name            # 把最终确定的主体名（一个纯字符串）返回给 process

    def _step_4_update_chunks(self, state: ImportGraphState, chunks: List[Dict[str, str]], item_name: str):
        # 【定义】步骤4：把认出的 item_name 回填到每一个 chunk 里
        # 注意参数标注 chunks: list[dict[str, str]] list[dict]，即「装着字典的列表」
        if (not chunks) or (not item_name):  # 两个里有一个为空就进这里；括号只是把两个条件分开写得清楚些，去掉括号结果一样
            item_name = state.get("file_title")  # 把局部变量 item_name 改成文件名顶替；注意它只改了这个函数里的局部变量，并没有改 process 手里的那个 item_name，process 后面步骤5、6 用的还是原来的值——不过在正常流程里 item_name 经过步骤3 的兜底已经保证非空、chunks 也被步骤1 保证非空，所以这个分支正常跑时根本不会进
        for chunk in chunks:  # 逐个遍历每一个切片字典；如果 chunks 是空列表，这一轮一次都不会进；如果 chunks 是 None，这里会直接报错，所以本函数默认它已经是步骤1 校验过的列表
            chunk["item_name"] = item_name  # 原地修改:给当前这个 chunk 字典新增（或覆盖）一个 "item_name" 键;因为 chunk 和 state["chunks"] 里的是同一个字典对象，所以不用赋值回 state，state 里会同步看到——这正是本步不用写 state["chunks"] = chunks 的原因
        return state  # 把 state 返回；但 process 那边并没有接这个返回值，本步真正生效靠的是上面对 chunk 字典的原地修改，不是这个 return chunk是step_1的chunks拿出来的,chunks来自state

    def _step_5_generate_vectors(self, item_name):
        # 【定义】步骤5：把 item_name 这一个字符串送进 BGE-M3，生成一对向量；本步只管向量，不管存储
        embeddings = generate_embeddings([item_name])  # 注意入参要包成列表 [item_name]：这个函数是按「一批文本」设计的，一次能传很多条，这里只传一条；返回的 embeddings 是一个 dict，里面有 "dense" 和 "sparse" 两个键，各自是一个列表，列表长度和传入的文本条数相同（这里就是 1）
        dense = embeddings["dense"][0]      # 取稠密向量的第 0 个，也就是唯一的那一条：一个长度 1024 的浮点数列表
        sparse = embeddings["sparse"][0]    # 取稀疏向量的第 0 个：一个 {词编号: 权重} 的字典，只有出现的词才有值，没出现的词默认是 0、所以不存
        return dense, sparse  # 打包成元组返回给 process，process 那边用 dense_vector, sparse_vector = ... 拆开接

    def _step_6_save_to_milvus(self, state, file_title: str, item_name: str, dense_vector, sparse_vector):
        # 【定义】步骤6：把 item_name 这一条记录存进 Milvus 的 item_name 专用集合，并顺手把 state["item_name"] 补上
        # 本步内部又分 6 小步：取客户端、声明 schema、声明索引、（没有集合时才）建表、先删同名旧记录再插入、把 item_name 写回 state
        print("主体名称识别节点,_step_6_save_to_milvus...")  # 【运行】进入步骤6的标记行
        milvus_url = milvus_config.milvus_url  # 从配置对象上取 Milvus 的连接地址
        item_name_collection = milvus_config.item_name_collection  # 从配置对象上取集合名；注意这是 item_name 专用集合的名字，不是 chunks 集合的

        if not milvus_url or not item_name_collection:  # 两个配置里有一个没配就直接停：地址或集合名缺失时后面全都无从谈起
            raise Exception("配置信息异常...")  # 这里抛的是通用 Exception，不是步骤1 用的 StateFieldError，报错时看到的异常类型会不一样

        # 1 milvus_client
        client = get_milvus_client()  # 取 Milvus 客户端（工具函数里是单例，整个进程共用一个连接，不要自己新建）

        # 2 声明字段schema
        # schema 是「这张表长什么样」的说明书：有哪些字段、每个字段什么类型；这里每次调用都会重新声明一遍，但只有下面第 4 小步真的建表时才会用上，集合已经存在时这份 schema 声明了也不会生效
        schema = client.create_schema(auto_id=True, enable_dynamic_field=True)  # 建一个空 schema：auto_id=True 是主键由 Milvus 自动生成；enable_dynamic_field=True 是允许插入时带 schema 里没声明的额外字段
        schema.add_field(field_name="pk", datatype=DataType.INT64, is_primary=True, auto_id=True)  # 主键字段 pk：64 位整数，is_primary=True 声明它是主键，auto_id=True 不用自己给值、插入时自动生成
        schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=100)  # 文件名字段：变长字符串，最长 100；注意超长会插入失败，文件名很长时要留意这一条
        schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=100)  # 主体名字段：同样最长 100；模型认出的名字若超过 100 个字符，插入这一步会失败
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024)  # 稠密向量字段：dim=1024 必须和 BGE-M3 输出的维度对齐，步骤5 那边 print 的 len(dense_vector) 就是用来核对它的
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)  # 稀疏向量字段：这种类型不用写 dim，因为它的长度由词表决定、且只存非零项

        # 3 声明索引index,两个字段：稠密和稀疏向量
        # 索引是「怎么快速检索」的说明书，和 schema 一样，只有建表时才真正用上；两个向量字段各建一个，检索时才能做混合检索
        index_params = client.prepare_index_params()  # 先建一个空的索引参数容器，下面两条 add_index 往里加
        index_params.add_index(
            field_name="dense_vector",  # 给稠密向量字段建索引
            index_name="dense_vector_index",  # 这个索引的名字
            index_type="IVF_FLAT",  # 检索算法:分组检索（先把向量分组、检索时只在相近的组里找，拿一点精度换速度）
            metric_type="COSINE",  # 相似度函数：余弦相似度（比方向像不像，值越接近 1 越像）
            params={"nlist": 128}  # nlist=128 是分组的个数，IVF_FLAT 的专属参数
        )
        index_params.add_index(
            field_name="sparse_vector",  # 给稀疏向量字段建索引
            index_name="sparse_vector_index",  # 这个索引的名字
            index_type="SPARSE_INVERTED_INDEX",  # 检索算法:倒排索引（按词找记录，和搜索引擎找文档的方式一样）
            metric_type="IP",  # 相似度函数：IP内积值（对应位置相乘再求和，越大越相关）
            params={
                "inverted_index_algo": "DAAT_MAXSCORE",  # 逐个检索取最大值
                "normalize": True,  # 归一化，让IP内积值和COSINE 的量纲可比，这样稠密和稀疏两路结果才能放在一起排序（做混合检索时才对得齐）
                "quantization": "none"  # 关闭精度压缩：不压数据，精度不打折，但占的空间和检索开销更大
            }
        )

        # 4 建表
        if not client.has_collection(item_name_collection):  # 先问一句集合在不在：在，就整步跳过（上面声明的 schema 和索引都不会再用）；不在，才用它们建
            client.create_collection(collection_name=item_name_collection, schema=schema, index_params=index_params)  # 真正建表：集合名 + 上面声明好的 schema + 索引，一次给齐，建完表结构就固定了，后面再跑也不会改

        # 5 插入
        safe_item_name = escape_milvus_string(item_name)  # 先把 item_name 转义出一个安全版本，专门用来拼下面那句过滤表达式，防止名字里带引号时把表达式拼坏或拼出别的含义
        filter_expr = f"item_name=='{safe_item_name}'"  # 拼出过滤条件字符串，长相就是 item_name=='某个名字'，意思是「item_name 字段等于这个名字的记录」；注意真正存进库的还是没转义的原名，转义只影响这一句表达式
        client.delete(collection_name=item_name_collection, filter=filter_expr)  # 幂等性删除：先把同名的旧记录删掉，这样同一个文档重复导入多少次，库里都只留一条，不会越插越多；「幂等」就是同一操作重复做、结果和做一次一样
        data = {"file_title": file_title, "item_name": item_name, "dense_vector": dense_vector,
                "sparse_vector": sparse_vector}  # 组装要插入的这一条记录：一个字典，键必须和 schema 里的字段名对上；pk 不用给，它是 auto_id 自动生成的
        insert_result = client.insert(item_name_collection, [data])  # 真正插入：第二个参数要包成列表 [data]，因为 insert 是按「一批记录」设计的，这里一批只有一条；返回值里带着自动生成的主键
        client.load_collection(item_name_collection)  # 将加入的数据加载到milvus数据库的缓冲区，提高检索速度：不 load 的话，刚插入的数据检索时可能查不到或很慢

        # 6 返回主键
        print(insert_result)  # 把插入结果打出来，里面能看到自动生成的主键 pk，方便核对到底插没插进去

        state["item_name"] = item_name  # 把主体名正式写进 state；本步真正对图生效的就是这一行，靠 dict 原地修改，process 不用接返回值也能在 return state 时带出去
        return state  # 把 state 返回；和步骤4 一样，process 那边没有接这个返回值


if __name__ == "__main__":
    # 【定义】单节点测试入口：只有直接运行这个文件时才进这一段，被图 import 调用时不会跑（和 b、c、d 的 __main__ 是同一个套路）
    # 它的作用：不跑整张图，单独验 e 这一个节点——喂它 d 落盘的 chunks 文件，看能不能认出 item_name 并存进 Milvus
    node = NodeItemNameRecognition()  # 【运行第1步】先把节点对象建出来；这一步会走父类 BaseNode 的 __init__，把 config、logger 等准备好
    with open(r"E:\output\hak180产品安全手册\hak180产品安全手册_chunks.json", "r", encoding="utf-8") as f:  # 【运行第2步】打开 d 第 6 步备份落盘的 chunks 文件：路径是 F 盘 output 下、hak180 文件夹里的 *_chunks.json；"r" 是只读，encoding="utf-8" 按 utf-8 读才不会中文乱码；with 的意思是这一段结束自动关文件
        chunks_content = f.read()  # 把文件内容一次性全读进来，此时它只是一个 JSON 格式的字符串，还不是 Python 的列表

    init_state = {  # 【运行第3步】手工组装一个假 state，只放 e 真正需要的和顺带要用的键，假装是 d 跑完交过来的
        "chunks": json.loads(chunks_content),  # json.loads 把上面的 JSON 字符串转回 Python 对象，得到装着 chunk 字典的列表，正好对上步骤1 要的 chunks
        "file_title": "hak180产品安全手册",  # 手工写死文档名，对上步骤1 要的 file_title
        "md_path": r"E:\output\hak180产品安全手册\hak180产品安全手册_new.md"  # e 的正文逻辑其实用不到 md_path，放它主要是和真实 state 的长相对齐（process 里那段被注释掉的备份代码会用它拼路径）
    }

    response = node(init_state)  # 【运行第4步】真正开跑：node(...) 走父类 __call__ 再转到 process(init_state)，步骤1~6 在这里面全部执行；返回的 state 接到 response 里。注意这一跑是真调模型、真连 Milvus 的：模型会产生调用、步骤6 会真的往 item_name 集合里插一条记录
    # 这里没有 print(response)：想看最终 state 里 item_name 和每个 chunk 的样子，运行时自己在终端后面加一行 print(response) 即可
