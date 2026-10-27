# ============================================================
# 检索端 c 节点：NodeSearchEmbeddingHyde
# （HyDE 假设性文档向量检索节点）


# 【定义】= 只是把类/函数定义出来，还没有运行

# 【运行第几步】= process() 真跑起来时，
# 这一行在第几步被执行。

# 位置：查询图 a 确认放行后并行三路中的
# 第二路（HyDE 检索），三路都汇到 e 融合。
# a 给它 item_names、rewritten_query。

# 它先让 LLM 写一段“假设性答案”，再把
# “改写问题 + 假设答案”拼成一段去向量化，
# 到 Milvus 的 chunks 集合里混合检索，

# 只查 item_name 属于确认名单的 chunk，取融合后前 5 条，
# 交给 e 融合（e 拿 entity、按 chunk_id 去重计分）。
# ============================================================

# 【定义】Milvus 配置对象；只用它读 chunks 集合名
# （milvus_config.chunks_collection），.env.example
# 里是 kb_chunks——和 a 步骤5 写死表名不同，c 读配置
from config.milvus_config import milvus_config
# 【定义】父类 NodeBase 在 base.py：提供 __call__——先打
# 「开始啦」日志、调 process、再打「完成啦」日志，
# 异常原样往上抛；和导入端 base.py 同款套路，别混
from processor.query_processor.base import NodeBase
# 【定义】步骤2 用的提示词常量，在
# prompt/search_embedding_hyde.py：让 LLM 生成一段
# 简洁的回答范文，带 {rewritten_query} 一个占位符
from processor.query_processor.prompt.search_embedding_hyde import HYDE_PROMPT
# 【定义】查询图共用的 state 类型（TypedDict）；本节点
# 用 item_names / rewritten_query（读）、
# hyde_embedding_chunks（写），只用作类型标注
from processor.query_processor.state import QueryGraphState
from tool.logger import logger  # 【定义】项目日志对象；本文件只在 process 开头打一行节点标记
# 【定义】向量化工具，和 f、a 步骤5、b 用的是同一个：
# 吃字符串列表，一次返回 {"dense": [...], "sparse": [...]}，
# 稠密 1024 维
from utils.embedding_utils import generate_embeddings
# 【定义】拿 LLM 客户端的入口；步骤2 用不带 json_mode
# 的默认调用（和 a 步骤4 开 json_mode 不同），因为
# 这里要的是自然语言答案、不是 JSON
from utils.llm_utils import get_llm_client
# 【定义】步骤3 的三件套：get_milvus_client 拿客户端
# （单例）、create_hybrid_search_requests 组装混合
# 检索请求、hybrid_search 真去 Milvus 里查
from utils.milvus_utils import create_hybrid_search_requests, hybrid_search, get_milvus_client


class NodeSearchEmbeddingHyde(NodeBase):  # 【定义】检索端 c 节点类，继承 NodeBase；类名直译就是“HyDE 向量检索节点”
    """
    节点功能：HyDE (Hypothetical Document Embedding)
    先让 LLM 生成假设性答案，再对答案进行向量检索，提高召回率。
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_search_embedding_hyde"  # 【定义】类属性：图里登记的名字，和 main_graph 里 add_node 的键、父类日志里打的 {self.name} 都是它

    # 【定义】节点主入口：调度 1→4 步，其中第 2、3 步各有
    # 自己的方法（_step_2、_step_3），第 1、4 步直接写在 process 里
    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        节点逻辑
        :param state: 工作流状态对象
        :return: 更新后的状态对象
        """
        # 【定义】docstring 里 :return 写的是“更新后的状态对象”，但实际返回的不是
        # 整个 state，而是一个只带 hyde_embedding_chunks 一个键的部分更新 dict
        # TODO
        logger.info(f"【{self.name}】节点逻辑")  # 【运行第1步】# TODO 是原代码留的待办标记；紧接着打一行节点标记日志

        # 1 参数校验
        # 【运行第2步】从 state 取确认后的商品名列表：原注释“标量过滤条件”的意思是，
        # 它不参与向量化、只当标量过滤条件用——第 3 步拼 expr 时靠它把检索范围收窄到这几个商品名下的 chunk
        item_names = state.get("item_names")  # 标量过滤条件
        # ⚠没有校验：若没这个键或 a 没确认，拿到 None，下面会拼成 item_name in None 而报错；
        # 若是空列表 []，拼出来是 item_name in []，一个都匹配不上
        print(item_names)  # 【运行第3步】调试打印：把确认后的商品名列表打出来，肉眼核对 a 到底确认了哪几个名字
        # 【运行第4步】从 state 取改写后的问题：它既是步骤2 生成 HyDE
        # 文档的输入，也是步骤3 拼向量化文本的前半段。同样没有校验：
        # rewritten_query 是 None 时，步骤3 拼 embedding_context 会报 TypeError
        rewritten_query = state.get("rewritten_query")  # 搜索相似信息

        # 2 大模型生成假设文档
        hyde_doc = self._step_2_create_embedding_hyde_doc(rewritten_query)  # 模型扩展结果
        # 【运行第5步】跳去 _step_2：把改写问题递过去，让 LLM 写一段假设性
        # 答案接进 hyde_doc（本节点相对 b 多出来的核心一步，也是唯一调模型的地方）
        # print(hyde_doc)

        # 3 用"重写问题+假设性文档"搜索chunks
        responses = self._step_3_search_embedding_hyde(
            rewritten_query=rewritten_query,
            hyde_doc=hyde_doc,
            item_names=item_names,
        )
        # 【运行第6步】跳去 _step_3：把改写问题、假设文档、商品名三个一起递过去，
        # 拼文本、向量化、查库，返回 Milvus 的原始响应列表接进 responses
        print(responses)  # 【运行第7步】调试打印：把 Milvus 的原始响应整个打出来看（命中 dict 的列表，带 entity / distance）
        # 4 结果解析
        # 【运行第8步】交卷：返回只带 hyde_embedding_chunks 一个键的 dict——LangGraph 的“部分更新”写法，图收到后会把它合并进 state。
        # responses 是“每路请求一组结果”的列表，这里只有一对请求，取 responses[0] 就是至多 5 条命中；if responses else [] 是兜底：hybrid_search 内部出错返回 None 时给空列表 []。
        return {"hyde_embedding_chunks": responses[0] if responses else []}

    # 步骤2生成假设文档
    # 【定义】步骤2：调 LLM 生成 HyDE 文档——核心思想是“以文搜文”：问题是口语短句，和手册里的大段
    # 说明文在向量空间里离得远；先让模型写一段像手册答案的文字再去查，查到的概率就高了
    def _step_2_create_embedding_hyde_doc(self, rewritten_query: str):
        print("假设性节点：_step_2_create_embedding_hyde_doc...")  # 【运行】进入步骤2 的标记打印
        # ai
        ai_client = get_llm_client()  # 【运行】拿 LLM 客户端：不带参数，json_mode 默认 False——要的是自然语言答案不是 JSON

        # 提示词
        # 【运行】把模板里的 {rewritten_query} 换成改写问题，得到最终 prompt；模板要求模型写简洁范文、
        # 专家口吻、不用不确定词、中文、不超过 300 字
        prompt_format = HYDE_PROMPT.format(rewritten_query=rewritten_query)

        # 调用模型
        # 【运行】真正调模型：ai_client.invoke 传的是一个字符串，LangChain 会把它当成一条 HumanMessage 处理，
        # 取返回的 .content 就是假设答案。⚠这一步真花钱、真耗时，也最可能卡住；返回空串或超长都原样放行。
        hyde_doc = ai_client.invoke(prompt_format).content

        # 返回结果
        return hyde_doc  # 【运行】把假设答案返回给 process

    # 【定义】步骤3：用“改写问题 + 假设文档”拼成的文本去向量化、查库；和 b 节点第 2、3 步
    # 同一件事，区别只在向量化的文本不同（b 只用改写问题，c 用两者拼接），以及
    # hybrid_search 的参数不同（见下面两处注释）
    def _step_3_search_embedding_hyde(self, rewritten_query: str, hyde_doc: str, item_names: list[str]):
        # 拼接问题
        embedding_context = rewritten_query + " " + hyde_doc  # 【运行】拼成一段向量化文本：中间夹一个半角空格，问题在前、假设答案在后；写偏了会把向量拉偏

        # 问题向量化
        embeddings = generate_embeddings([embedding_context])  # 【运行】向量化拼好的文本：只传一个元素的列表，返回 dense/sparse 各一条
        dense_vector = embeddings.get("dense")[0]  # 【运行】用 ["dense"] 取稠密向量列表、再 [0] 取里面唯一那一条
        sparse_vector = embeddings.get("sparse")[0]  # 【运行】同理取唯一那条稀疏向量：稠密管“语义像不像”、稀疏管“关键词对不对得上”，混合检索两个都要喂

        # 搜索
        milvus_client = get_milvus_client()  # 【运行】取 Milvus 客户端（单例）；只拿客户端，不建表——chunks 表是导入端 g 建好的
        collection_name = milvus_config.chunks_collection  # 【运行】把 chunks 集合名从配置读出来；下面 hybrid_search 用这个变量，不像 a 步骤5 写死字符串
        # 【运行】把这一对向量组装成混合检索请求接进 annRequests：只是组装、还没真查。
        # 变量名 annRequests 是驼峰写法（ANN = 近似最近邻搜索的缩写），和文件里其他 snake_case 风格不一致，只是名字、没有含义
        annRequests = create_hybrid_search_requests(
            dense_vector=dense_vector,  # 稠密向量：默认配 metric_type="COSINE"（余弦相似度，适配 BGE-M3 稠密向量）
            sparse_vector=sparse_vector,  # 稀疏向量：同理默认 metric_type="IP"（内积，适配稀疏向量）
            expr=f'item_name in {item_names}',  # 过滤表达式：只让 item_name 属于确认名单的 chunk 参选，名字不对的 chunk 再像也不进结果
        )
        # 【定义】上面这行 expr：f-string 把 item_names 按 repr 原样拼进字符串，例如 ["BrotherHAK180烫金机"] 拼出来
        # 就是 item_name in ['BrotherHAK180烫金机']。⚠和 b 节点同一个待验证点：官方示例是双引号列表，Milvus 认不认
        # 单引号写法，单跑时看 hybrid_search 返回结果还是返回 None 才能定；这是精确相等过滤，chunk 里的 item_name 必须和确认名一字不差；expr 同时塞进稠密和稀疏两路请求。
        responses = hybrid_search(  # 【运行】真正查 Milvus：把组装好的请求发过去，结果接进 responses
            client=milvus_client,  # 用哪个客户端，就是上面取的那个
            collection_name=collection_name,  # 查哪张表：上面从配置读出来的 kb_chunks（chunks 表）
            reqs=annRequests,  # 检索请求：上面刚组装的那份（一对稠密+稀疏请求）
            limit=5,  # 最终最多返回 5 条；和 b 没传 limit、靠默认值也是 5 是一样的结果
            output_fields=["chunk_id","content","item_name"]  # 查回来时每条命中带上这三个字段
        )
        # 【定义】和 b 的两处不同：①这里 limit=5 是显式写出来的（b 没传、靠默认值也是 5）；②这里没传 ranker_weights，hybrid_search 的默认值是 (0.5, 0.5)，稠密稀疏各占一半——而 b 传的是 (0.8, 0.2)，语义为主；c 路平权融合，b 路稠密主导。
        # ③和 b 一样没传 norm_score，默认 False，分数没先归一化就加权。output_fields 的三个字段：chunk_id 是 g 建表时的 auto_id 主键（e 融合靠它去重计分）、content 是切片正文、item_name 是这条 chunk 属于哪个商品。
        # 注意 title / parent_title / file_title 没要——下游 f、g 拿到的命中里就没有这三项。
        return responses  # 【运行】把 Milvus 的原始响应原样返回给 process：不拆、不加工；若 hybrid_search 内部出错，这里返回 None


if __name__ == "__main__":  # 【定义】单节点测试入口：只有直接运行这个文件时才进这一段，被查询图 import 调用时不会跑（和 a、b、导入端各节点同款套路）
    node_search_embedding_hyde = NodeSearchEmbeddingHyde()  # 【运行第1步】把节点对象建出来，走父类 NodeBase 的构造
    init_state = {  # 【运行第2步】手工组装假 state：只给两个键就够本节点用；session_id / original_query / answer 这些键 c 一个都不碰
        "item_names": ["BrotherHAK180烫金机"],  # 假装 a 已确认下来的标准商品名：单跑前先确认 chunks 表里真有 item_name 等于这个名字的行，不然过滤一步就筛光
        "rewritten_query": "兄弟请帮我查一下HAK180烫金机是什么?"  # 假装 a 步骤4 改写好的完整问题：没有代词，c 就是拿它去生成假设答案的
    }
    # 【运行第3步】真正开跑：注意这里是 node.process(...) 直调，不像 a/g 的 __main__ 用 node(state) 走父类 __call__——所以这次控制台不会出现 base.py 的「开始啦 / 完成啦」日志行，只有「节点逻辑」和步骤2 的打印。
    # 返回的 process 接到的就是只带 hyde_embedding_chunks 一个键的 dict，不是完整 state（在图里跑时 LangGraph 会帮它合并，单跑直调可没人帮你合并）。
    # ⚠变量名也叫 process，和类的方法名 process 同名——只是 __main__ 里的一个局部变量，盖住了本段里对方法名的引用，不影响节点本身。
    process = node_search_embedding_hyde.process(init_state)
    # 【运行第4步】注意：这一版 __main__ 到这里就结束了，没有 print、没有 json.dumps——跑完什么输出
    # 都不打，只能从 process 里的 print(item_names) 和 print(responses) 两行看结果；想看最终的
    # hyde_embedding_chunks，得自己加一行 print(process)，或把它转成 JSON 打印
