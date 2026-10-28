# ============================================================
# 检索端 b 节点：NodeSearchEmbedding（普通向量检索节点）
# 注释版（按导入端 d、e、f、g 和检索端 a 的注释方式写）：只加注释，不改任何一行原逻辑
#   【定义】= 只是把类/函数定义出来，还没有运行
#   【运行第几步】= process() 真跑起来时，这一行在第几步被执行
#
# 这个节点在整条链里的位置：查询图 a 节点确认放行后，并行三路中的第一路（普通向量检索）
#   （main_graph 里 a 的条件路由：answer 为空时并行走 b / c HyDE / d 网络搜索，三路都汇到 e 融合节点）
#   a 给它：state["item_names"]（步骤7 确认后的库内标准商品名）、state["rewritten_query"]（改写后的完整问题）
#   它干的事：只把改写后的问题向量化一次，拿稠密+稀疏两个向量去 Milvus 的 chunks 集合（导入端 g 建的那张表）
#             做混合检索，但只查 item_name 属于确认名单的那些 chunk（expr 过滤是硬门槛），取融合后前 5 条
#   它给后面留下的：state["embedding_chunks"]——一个命中列表，每条是 Milvus 返回的命中 dict，
#             里面 entity 带 chunk_id / content / item_name 三个字段；e 融合节点就是拿它的 entity、
#             按 chunk_id 去重计分，再和 c 路的结果一起融合
#   和 c 节点的分工区别：b 直接拿改写问题去查（原汁原味）；c 是先让 LLM 写一段“假设性答案”、
#             再拿“改写问题 + 假设答案”去查同一张表、同一套过滤，回来放 hyde_embedding_chunks；
#             两路查的表、过滤条件、权重都一样，区别只在“拿什么文本去向量化”
#   和 a 节点步骤5 的区别：a 是把每个商品名各向量化一次、去 kb_item_names 表查“名字像不像”；
#             b 是把问题向量化一次、去 kb_chunks 表查“内容像不像”，名字只用来过滤、不参与向量化
# ============================================================

import json  # 【定义】只在最下面 __main__ 单测里用：把返回的结果转成 JSON 文本打印出来看

from config.milvus_config import milvus_config  # 【定义】Milvus 配置对象；本文件只用它读 chunks 集合名（milvus_config.chunks_collection），.env.example 里是 kb_chunks——和 a 节点步骤5 写死 "kb_item_names" 不同，b 的表名是读配置的，改 .env 就能改
from processor.query_processor.base import NodeBase  # 【定义】本节点的父类 NodeBase 在 processor/query_processor/base.py：提供 __call__——先打「开始啦」日志、调 process、再打「完成啦」日志，异常原样往上抛；和导入端 base.py 是同款套路、两个不同的文件，别混。注意 __main__ 里是 .process(...) 直调，绕过了 __call__，所以单跑时看不到 base 那两行日志（见 __main__ 注释）
from processor.query_processor.state import QueryGraphState  # 【定义】查询图共用的 state 类型（TypedDict）；本节点用到的键是 item_names / rewritten_query（读）、embedding_chunks（写），只用作类型标注，运行时就是普通 dict
from tool.logger import logger  # 【定义】项目日志对象；本文件只在 process 开头打一行节点标记
from utils.embedding_utils import generate_embeddings  # 【定义】向量化工具，和导入端 f 节点、检索端 a 步骤5 用的是同一个：吃一个字符串列表，一次返回 {"dense": [...], "sparse": [...]}，稠密 1024 维
from utils.milvus_utils import get_milvus_client, create_hybrid_search_requests, hybrid_search  # 【定义】步骤2、3 的三件套：get_milvus_client 拿客户端（单例）、create_hybrid_search_requests 把稠密+稀疏两个向量组装成混合检索请求、hybrid_search 真去 Milvus 里查；这三个函数的具体默认参数（limit、metric_type、norm_score）都在 milvus_utils 里，注释时以那边为准


class NodeSearchEmbedding(NodeBase):  # 【定义】检索端 b 节点类，继承 NodeBase；类名直译就是“向量检索节点”
    """
   节点功能：基于已确认主体名+改写后的用户问题，执行Milvus向量数据库混合检索
   """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_search_embedding"  # 【定义】类属性：这个节点在图里登记的名字，和查询图 main_graph 里 add_node("node_search_embedding", ...) 的键、父类日志里打的 {self.name} 都是它

    def process(self, state: QueryGraphState) -> QueryGraphState:  # 【定义】节点主入口：只有 4 步，没有像 a 那样的 _step_2/_step_3 之类的方法，全部逻辑都写在 process 里
        """
        节点逻辑
        :param state: 工作流状态对象
        :return: 更新后的状态对象
        """
        # 【定义】这行 docstring 里 :param / :return 是文档写法：return 写的是“更新后的状态对象”，但实际返回的不是整个 state，而是一个只带 embedding_chunks 一个键的部分更新 dict（见最后一步注释）——LangGraph 会把这个部分更新合并进整图 state 里，别的键不会丢；但单从这行字面看容易误以为返回了完整 state，读的时候以最后一步代码为准

        # TODO
        logger.info(f"【{self.name}】节点逻辑")  # 【运行第1步】# TODO 是原代码留的待办标记（意思是这块还没完全定稿）；紧接着打一行节点标记日志。注意下面“1 参数校验”那段其实没有校验——只是两行 .get() 取值，缺了什么都不会在这里报错（见下一步注释）

        # 1 参数校验
        item_names = state.get("item_names")  # 标量过滤条件  # 【运行第2步】从 state 取确认后的商品名列表接进 item_names：原注释“标量过滤条件”的意思是，它在本节点不参与向量化、只当标量（scalar）过滤条件用——第 3 步拼 expr 时靠它把检索范围收窄到这几个商品名名下的 chunk。⚠这里没有校验：若 state 里没这个键或 a 节点没确认（比如直接单跑 b 又没给），拿到的是 None，下面拼出的表达式会变成 item_name in None，Milvus 那边直接报错、hybrid_search 内部接住异常返回 None；若拿到空列表 []，拼出来是 item_name in []，一个都匹配不上
        query = state.get("rewritten_query")  # 搜索相似信息  # 【运行第3步】从 state 取改写后的问题接进 query：这才是本节点真正要向量化的文本——不是 original_query 原话，因为原话里可能有“这个”“它”这种代词，改写问题是 a 步骤4 补全了商品名、能独立成句的那版，拿它去查才查得准。同样没有校验：rewritten_query 是 None 时，generate_embeddings([None]) 会在模型编码那一步报错

        # 2 milvus
        query__embeddings = generate_embeddings([query])  # 【运行第4步】把改写问题向量化：只传一个元素的列表 [query]（和 a 步骤5 传整个商品名列表、f 节点分批传 chunk 文本不同，这里整轮只查一个问题、所以只编一个向量）；返回值接进 query__embeddings——变量名里有两个下划线 __，只是名字本身这样写、没有任何特殊含义（不是私有属性、也不是 dunder），读的时候别被它吓到。返回的 dict 形如 {"dense": [一条 1024 维稠密向量], "sparse": [一条稀疏向量]}，两个子列表都只有 1 个元素
        dense_vector = query__embeddings["dense"][0]  # 【运行第5步】用 ["dense"] 取稠密向量列表、再 [0] 取里面唯一那一条：下标 0 对应 [query] 里唯一的那个问题，和 a 步骤5 靠循环下标 i 对位、f 节点靠 j 对位是同一个道理——只不过这里只有一个，[0] 是写死的
        sparse_vector = query__embeddings["sparse"][0]  # 【运行第6步】同理取唯一那条稀疏向量：稠密管“语义像不像”、稀疏管“关键词对不对得上”，混合检索两个都要喂；generate_embeddings 返回的 sparse 是 {词编号: 权重} 的 dict 形式（embedding_utils 里现拼的），和 f 节点喂给 g 的那种格式一致
        milvus_client = get_milvus_client()  # 【运行第7步】取 Milvus 客户端（项目封装的单例入口，和导入端 e/g、检索端 a 步骤5 用的是同一个）；只拿客户端，不在这里建表——chunks 表是导入端 g 建好的，这里只管查

        # 3 搜索
        kb_chunks = milvus_config.chunks_collection  # 【运行第8步】把 chunks 集合名从配置读出来接进 kb_chunks：.env.example 里是 kb_chunks，就是导入端 g 建的那张 chunks 表；读配置而不是写死字符串，所以这边的表名改 .env 就能改（和 a 步骤5 的反差见文件头注释）
        reqs = create_hybrid_search_requests(  # 【运行第9步】把这一对向量组装成混合检索请求接进 reqs：只是组装、还没真查
            dense_vector=dense_vector,  # 稠密向量：create_hybrid_search_requests 里会给它配默认参数 metric_type="COSINE"（余弦相似度，适配 BGE-M3 稠密向量）
            sparse_vector=sparse_vector,  # 稀疏向量：同理默认 metric_type="IP"（内积，适配稀疏向量）
            expr=f"item_name in {item_names}"  # 过滤表达式（expr）：这是本节点的灵魂——只让 item_name 属于确认名单的 chunk 参选，名字不对的 chunk 再像也不进结果。f-string 会把 item_names 这个 Python 列表按 repr 原样拼进字符串，例如 __main__ 的两个名字拼出来就是 item_name in ['华为擎云B530台式机', '华为擎云M272Q显示器']。⚠两个待验证的点：①官方示例写法是双引号列表 book_name in ["book_0", "book_1"]，这里拼出来的是单引号元素，Milvus 认不认单引号写法，单跑时看 hybrid_search 是返回结果还是返回 None（util 内部接住异常会返回 None）才能定；②这是精确相等过滤、不是相似度——chunk 里存的 item_name 必须和确认名一字不差才算过关，若 e 步骤4 写进 chunk 的名字和 a 确认的名差一个字，哪怕内容再相关也会被这行整个滤掉，0 条就是从这里来的。另注意 expr 是同时塞进稠密和稀疏两路请求的（create_hybrid_search_requests 里两路都传了同一个 expr），不是只滤一路
        )
        responses = hybrid_search(  # 【运行第10步】真正查 Milvus：把组装好的请求发过去，结果接进 responses
            client=milvus_client,  # 用哪个客户端，就是上面取的那个
            collection_name=kb_chunks,  # 查哪张表：上面从配置读出来的 kb_chunks（chunks 表）
            reqs=reqs,  # 检索请求：上面刚组装的那份（一对稠密+稀疏请求）
            ranker_weights=(0.8, 0.2),  # 两路打分的权重：稠密占 0.8、稀疏占 0.2——语义为主、关键词为辅，和 a 步骤5 一致；是个元组，两数加起来正好 1
            output_fields=["chunk_id", "content", "item_name"]  # 查回来时每条命中带上这三个字段：chunk_id 是 g 建表时的 auto_id 主键（e 融合节点靠它去重计分）、content 是切片正文（f 重排和 g 生成答案都要读它）、item_name 是这条 chunk 属于哪个商品（肉眼核对过滤有没有生效就靠它）。注意 title / parent_title / file_title 没要——下游 f、g 拿到的命中里就没有这三项，想按标题展示得另外想办法
        )
        # print(responses)
        # 4 处理结果
        return {"embedding_chunks": responses[0] if responses else []}  #节点增量数据 【运行第11步】本节点的交卷:返回一个只带 embedding_chunks 一个键的 dict——不是把整个 state 原样交回，而是 LangGraph 的"部分更新"写法,图收到后会把它合并进 state（别的键如 item_names、rewritten_query、answer 都原样保留）；e 融合节点下一步读的就是这个键。responses 是 hybrid_search 返回的“每路请求一组结果”的列表，这里只有一对请求、所以融合后的结果都在第 0 组，取 responses[0] 就是那至多 5 条命中（每路默认 limit=5，见下面补充）。if responses else [] 是兜底：hybrid_search 内部出错时会返回 None（util 里 try/except 接住并记了日志），那这里就给空列表 []，e 拿到空列表时只融合 c 路的结果、不会崩。补充两个没写出来的默认值：①这里没传 limit，create_hybrid_search_requests 和 hybrid_search 的默认值都是 5，所以 b 最终最多返回 5 条——和 a 步骤5 传 limit=3 不同；②这里没传 norm_score，hybrid_search 默认 False（a 步骤5 传的是 True）——稠密的余弦分数和稀疏的内积分数没先归一化到同一尺度就按 0.8/0.2 加权，哪边数值量级大、哪边就更容易主导排序，算是个留待单跑看效果的点；本节点没有像 a 步骤6 那样的 0.8/0.6 分数门槛，查回来的 5 条不管分数高低都往下传，筛低分的事交给 f 重排节点
        #data:[
        #
        # [{'chunk_id':...,'distance':...,'entity': {'chunk_id':...,'item_name':...,},{'chunk_id':...,'distance':...,'entity': {'chunk_id':...,'item_name':...,},....]
        #
        # ]

if __name__ == "__main__":  # 【定义】单节点测试入口：只有直接运行这个文件时才进这一段，被查询图 import 调用时不会跑（和 a、导入端各节点同款套路）
    searchNode = NodeSearchEmbedding()  # 【运行第1步】把节点对象建出来，走父类 NodeBase 的构造；变量名 searchNode 是驼峰写法，和文件里其他 snake_case 变量风格不一致，只是名字、没有含义
    init_state = {  # 【运行第2步】手工组装假 state：只给两个键就够本节点用——item_names 和 rewritten_query 都是 process 第 2、3 步直接 .get() 取的；session_id / original_query / answer 这些键 b 一个都不碰，不用给
        "item_names": ["华为擎云B530台式机", "华为擎云M272Q显示器"],  # 假装 a 节点已经确认下来的两个标准商品名：和 a 的 __main__ 那句“网桥”不同，这里一次给了两个、都是带完整型号的长名字，正好验 expr 里 in 列表能不能同时框住两个商品的 chunk；单跑前要先确认 chunks 表里真有 item_name 等于这两个名字的行（e 步骤4 写 chunk 时 item_name 是从 file_title / LLM 识别来的），不然过滤一步就筛光
        "rewritten_query": "华为擎云B530台式机和华为擎云M272Q显示器怎么才能点亮？"  # 假装 a 步骤4 改写好的完整问题：两个商品名都写全了、没有代词，b 就是拿这一整句去向量化的
    }
    responses = searchNode.process(init_state)  # 【运行第3步】真正开跑：注意这里是 node.process(...) 直调，不像 a/g 的 __main__ 用 node(state) 走父类 __call__——所以这次控制台不会出现 base.py 的「开始啦 / 完成啦」日志行，只有 process 里那行「节点逻辑」；返回的 responses 接到的就是上面那个只带 embedding_chunks 一个键的 dict，不是完整 state（在图里跑时 LangGraph 会帮它合并，单跑直调可没人帮你合并，别拿这个 responses 当完整 state 用）
    print("============================")  # 【运行第4步】打印一行等号当分隔线，纯粹为了肉眼好看
    print(json.dumps(responses, ensure_ascii=False, indent=4))  # 【运行第5步】把结果转成 JSON 文本打印：ensure_ascii=False 让中文原样显示而不是转义，indent=4 是缩进 4 格方便肉眼看。能正常打出这一行本身就是个验收点：它说明 responses[0] 里的命中是普通 dict（带 entity / distance 这些键），json.dumps 才能序列化；要是命中是 pymilvus 的 Hit 对象，dumps 会在这里 TypeError——单跑时若这行报错，先看命中类型、别怀疑 json 本身
    print("============================")  # 【运行第6步】再打印一行等号收尾
