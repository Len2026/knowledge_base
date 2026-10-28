"""
# 检索端 e 节点：NodeRrf（RRF 融合节点）注释版
# 把 b、c 两路召回结果按 RRF 公式融合成一份排序，交给 f 重排
# 注意：docstring 写“向量、HyDE、Web”三路，代码只融了 b、c 两路，d 的 web_search_docs 不进这里

一
enumerate()
    enumerate(列表) 会把列表变成一对一对的（下标，元素），
    for rank, entity in ... 这一行就把下标接进 rank、元素接进 entity。rank 在别处没定义过，就是在这行 for 里现生出来的。

    拿 b 路那 3 个举例,rrf_input 是 [chunk_5, chunk_2, chunk_3]：

    第 1 轮:rank=0，entity=chunk_5，得分 1 / (60+0)
    第 2 轮:rank=1，entity=chunk_2，得分 1 / (60+1)
    第 3 轮:rank=2，entity=chunk_3，得分 1 / (60+2)

二
setdefault()
    字典的一个方法，意思是"有就别动,没有就补一个"
    分两种情况:
        字典里还没有这个 chunk_id:就把 chunk_data[chunk_id] = entity 存进去
        字典里已经有了:什么都不做，原来的那份留着

    b 路第 1 个 chunk_5：chunk_data 是空的，没有 "chunk_5"，于是存进去，chunk_data = {"chunk_5": chunk_5 的字典}
    假如 c 路也有 chunk_5：这时键已经存在了，setdefault 就不动，留的还是 b 路那份
    所以它在这里的作用就是去重:同一个 chunk 在两路都出现时，只存第一份，不会被第二份覆盖

三
sorted()
    Python 内置的排序函数,返回一个新列表
    sorted(要排的东西, key=按什么比, reverse=要不要倒过来)
        要排的东西:唯一一个按位置传的参数,什么可迭代的都行（列表、元组、字典、集合……）
        key:一个函数，告诉它"按元素的哪一部分比",不传就直接比元素本身
        reverse：False 从小到大（默认）,True 从大到小

    1. 什么都不加,直接比元素本身
    sorted([3, 1, 2])                    # [1, 2, 3]
    sorted(["banana", "apple", "kiwi"])  # ['apple', 'banana', 'kiwi']，按字母

    2. key 传一个现成的函数
    sorted(["banana", "apple", "kiwi"], key=len)       # ['kiwi', 'apple', 'banana']，按长度
    sorted(["Banana", "apple"], key=str.lower)         # 不区分大小写比

    3. key 传 lambda,元素是字典或元组时最常用——e 节点就是这种
    sorted(unsorted_results, key=lambda x: x[1], reverse=True)
    # x 是 (chunk字典, 分数) 这样的元组,x[1] 是分数,按分数从大到小排

    换成字典也一样：
    students = [{"name": "a", "score": 80}, {"name": "b", "score": 95}]
    sorted(students, key=lambda s: s["score"], reverse=True)
    # [{'name': 'b', 'score': 95}, {'name': 'a', 'score': 80}]

    4. key 传自己写的有名函数（和 lambda 一个意思,只是换个写法）
    def by_score(item):
        return item[1]

    sorted(unsorted_results, key=by_score, reverse=True)

    5. 按两个条件排：key 返回一个元组,先比第 1 个、再比第 2 个
    sorted(data, key=lambda x: (x[0], x[1]))  # 先按 x[0],相同的再按 x[1]

    key 函数每个元素只会被调用一次（先算好每个元素的比较值再排，不是每比一次算一次）,所以不用担心它被反复调用
    sorted() 返回一个新列表，原列表不动；
    如果直接改原列表，用的是 列表.sort()（它原地排，返回 None）,参数和 sorted() 一模一样
"""
from typing import Tuple, List  # Tuple：元组类型标注，下面 rrf_inputs 是 (列表, 权重) 的元组列表

from processor.query_processor.base import NodeBase  # 父类:提供 __call__（打开始/完成日志再调 process）
from processor.query_processor.state import QueryGraphState  # 查询图 state 类型；本节点读 embedding_chunks / hyde_embedding_chunks，写 rrf_chunks
from tool.logger import logger  # 日志


class NodeRrf(NodeBase):  # 检索端 e 节点类
    """
    节点功能：Reciprocal Rank Fusion
    将多路召回的结果（向量、HyDE、Web）进行加权融合排序。
    """  # docstring 与代码不符：只融向量、HyDE 两路，没有 Web（见 process 第 1 步）

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_rrf"  # 节点名，和 main_graph 里登记的键一致

    def process(self, state: QueryGraphState) -> QueryGraphState:  # 主入口
        """
        融合节点逻辑
        """
        # TODO
        logger.info(f"【{self.name}】节点逻辑，将向量节点和假设性节点结果融合到一起...")  # 日志也只提“向量、假设性”两路，和代码一致

        # 1 参数融合
        embedding_chunks = state.get("embedding_chunks")  # b 路结果：hybrid_search 返回的列表，每项带 "entity"
        hyde_embedding_chunks = state.get("hyde_embedding_chunks")  # c 路结果，同上

        embedding_chunks_list = [doc.get("entity") for doc in embedding_chunks]  # 5个entity  # 只取每项的 entity（chunk 字典本身）；5 个是默认情况（b、c 各默认 5 条），不是写死的上限；任一为 None 时这里直接 TypeError，无校验
        hyde_embedding_chunks_list = [doc.get("entity") for doc in hyde_embedding_chunks]  # 5个entity
        # entity是字典,[{'chunk_id':...,'distance':...,'entity': {'chunk_id':...,'item_name':...,},{'chunk_id':...,'distance':...,'entity': {'chunk_id':...,'item_name':...,},....]

        # 2 构建inputs
        rrf_inputs = [  # 两路输入，每路一个 (列表, 权重) 元组
            (embedding_chunks_list, 1.0),  # b 路权重 1.0
            (hyde_embedding_chunks_list, 1.0)  # c 路权重 1.0：两路权重相等，谁在自家排得高谁得分高
        ]

        # 3 融合函数
        rrf_merge_results = self._rrf_merge(rrf_inputs)  # 调下面的融合函数，返回 [(entity, 分数), ...] 已排好序
        # for rrf_merge_result in rrf_merge_results:
        #     print(rrf_merge_result)

        # 4 提取rrf_chunks（丢弃分数）
        rrf_chunks = [entity for entity, _ in rrf_merge_results]  # 只要 entity,分数用完就扔；_ 是“不要这个值”的惯用写法

        # 5 更新返回state
        state["rrf_chunks"] = rrf_chunks  # 直接改 state 本身（和 b/c/d 返回部分更新 dict 的写法不同），再把整个 state 返回
        # print(state["rrf_chunks"])
        return state

    def _rrf_merge(self, rrf_inputs: List[Tuple], k: int = 60, max_results: int = 5):  # RRF 融合：k=60 是平滑常数（越大，各名次间分差越小），max_results=5 是最终只留 5 条
        print("融合节点，_rrf_merge...")
        # 声明俩个字典
        chunk_scores = {}  # 融合分{"chunk_id",0.0}  # chunk_id目前这条数据的得分 -> 累计 RRF 分
        chunk_data = {}  # 融合数据{"chunk_id",entity}  # chunk_id -> chunk 字典（去重后只留一份）

        # 循环参数列表
        for rrf_input, weight in rrf_inputs:  #循环两次 逐路处理：rrf_input 是一路的 entity 列表，weight 是该路权重
            for rank, entity in enumerate(rrf_input):  #循环5次 enumerate 同时给下标：rank 从 0 开始，第 1 名 rank=0
                chunk_id = entity.get("chunk_id")  # 按 chunk_id 认同一个 chunk（两路都有的 chunk 才能叠分）
                chunk_scores[chunk_id] = chunk_scores.get(chunk_id, 0.0) + weight / (k + rank)  #k是平滑参数 RRF 公式：本路贡献 = 权重 / (60 + 名次)。第 1 名得 1/60，第 2 名 1/61……名次越后越小；两路都有的 chunk 两份贡献相加，所以同时被两路排前面的 chunk 占优
                # chunk_scores.get(chunk_id, 0.0)处理重复性文档进行累加
                chunk_data.setdefault(chunk_id, entity)  #字典 只在第一次见这个 chunk_id 时存 entity，重复出现的不覆盖（两路的 entity 内容应相同，存哪份无所谓）
        # 未排序结果
        unsorted_results = [(chunk_data.get(c_id), score)   # 使用c_id取出对应的字典
                            for c_id, score in
                            chunk_scores.items()]   # 把分数字典拆成一对一对的（编号，分数）
        # 把 {chunk_id: 分数} 还原成 [(entity, 分数), ...]
        # unsorted_results = [
        #     ("chunk_5的字典", 0.01667), ("chunk_2的字典", 0.01639), ("chunk_3的字典", 0.01613),
        #     ("chunk_1的字典", 0.01667), ("chunk_4的字典", 0.01639), ("chunk_6的字典", 0.01613),
        # ]

        # 按照rrf融合分排序后的结果
        sorted_results = sorted(
            unsorted_results,
            key=lambda x: x[1],  # 按分数排
            reverse=True  # 从高到低；分数相同时保持原顺序（sorted 稳定，先进来的在前）
        )
        return sorted_results[:max_results] if max_results else sorted_results  # 只留前 5 条;max_results 为 0/None 时全留
        # max_results默认是5，是个真值（非0的数都算真）,所以走前半句:sorted_results[:5],切片取前5个,chunk_6被截掉

if __name__ == "__main__":  # 单节点测试入口：直接运行本文件时才进
    # 模拟两路检索结果
    mock_state = {  # 假 state：只给本节点要用的两个键，每路 3 条（不是 5 条，融合后最多 5 条，见下面验算）
        "embedding_chunks": [  # b 路假数据：每项只有 "entity"，和 b 实际返回的结构一致
            {"entity": {"chunk_id": "chunk_5", "content": "向量搜索结果#5"}},
            {"entity": {"chunk_id": "chunk_2", "content": "向量搜索结果#2"}},
            {"entity": {"chunk_id": "chunk_3", "content": "向量搜索结果#3"}},
        ],
        "hyde_embedding_chunks": [  # c 路假数据
            {"entity": {"chunk_id": "chunk_1", "content": "HyDE搜索结果#1"}},
            {"entity": {"chunk_id": "chunk_4", "content": "HyDE搜索结果#4"}},
            {"entity": {"chunk_id": "chunk_6", "content": "HyDE搜索结果#6"}},
        ]
    }  # 注意：两路 chunk_id 全不重叠（5、2、3 和 1、4、6），所以没有 chunk 能叠分——这份假数据只能验“按名次排序、截前 5 条”，验不了“两路重叠加分”这个 RRF 的核心

    node_rrf = NodeRrf()
    result = node_rrf(mock_state)  # 走 __call__ 再调 process；返回整个 state。末尾无 print，跑完只看到 _rrf_merge 里的 print，想看结果得自己加 print(result["rrf_chunks"])
    print(result["rrf_chunks"])