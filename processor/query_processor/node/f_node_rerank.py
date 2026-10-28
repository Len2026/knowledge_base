# ============================================================
# 检索端 f 节点：NodeRerank（重排序节点）注释版
# 干什么:e 融合后的本地 chunk（最多 5 条）+ d 的网页（3 条），先拼成统一格式,
#   再用 Cross-Encoder 重排模型逐对打分重排,最后按“断崖”截取 top-k 交给 g 生成答案
#
# typing.List / Dict / Any：类型标注。List[Dict[str, Any]] = “字典组成的列表，字典的键是 str、值是任意类型”，只给人看、不影响运行
# zip(a, b)：把两个列表按下标一一配对成 (a[0], b[0])、(a[1], b[1])……；两个不等长时以短的为准，多余的丢掉
# {**d, "score": s}：字典解包合并——把 d 原有的键值全抄进一个新字典，再加（或覆盖）一个 "score" 键；原字典 d 不变
# sorted(..., key=..., reverse=True)：内置排序。key 是“按元素的哪一部分比”的函数，reverse=True 从大到小；返回新列表，原列表不动
# min(a, b)：取较小的那个；range(n)：0 到 n-1 的整数序列；abs(x)：绝对值；print(x)：打印（本文件 _step_3 里留了一行调试 print）
# dashscope.TextReRank（外部库，百炼重排序 API）：本文件不直接调它，经 utils/reranker_http_utils.py 的 rerank_documents() 封装——
#   传 query 和一串 documents，返回一个与 documents 下标对齐的相关度分数列表。Cross-Encoder 的意思：与 b/c 的“双塔向量检索”
#   （问题和文档各编各的向量、再算相似度）不同，重排模型把“问题 + 文档”成对一起输进去，直接打一个相关分，所以更准、也更贵
# ============================================================

from typing import List, Dict, Any  # 类型标注用（见文件头知识点）；本文件只在第 1 步的变量标注和 _step_2 的参数标注里用到

from processor.query_processor.base import NodeBase  # 父类：提供 __call__（打开始/完成日志再调 process）
from processor.query_processor.state import QueryGraphState  # 查询图 state 类型；本节点读 rrf_chunks / web_search_docs / rewritten_query，写 reranked_docs
from tool.logger import logger  # 日志
from utils.reranker_http_utils import rerank_documents  # 重排工具函数：调百炼 TextReRank，给一串文档打相关分，返回与文档下标对齐的分数列表（见文件头知识点）


class NodeRerank(NodeBase):  # 检索端 f 节点类
    """
    节点功能：使用 Cross-Encoder 模型对 RRF 后的结果进行精确打分重排。
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_rerank"  # 节点名，和 main_graph 里登记的键一致

    def process(self, state: QueryGraphState) -> QueryGraphState:  # 主入口，共 4 步
        """
        节点逻辑：将两路向量结果和mcp网络结果重新定义结构和模型排序
        """
        # TODO
        logger.info(f"【{self.name}】节点逻辑,重排序...")  # 日志.docstring 说"两路向量结果",实际第 1 步合并的是 e 的 RRF 结果 + d 的网络结果
        # 1 参数重定义数据结构
        merged_multi_docs: List[Dict[str, Any]] = self._step_1_merge_multi_source_docs(state)  # 第 1 步：把两路不同形状的结果拼成统一的 5 键字典列表（content / title / chunk_id / url / source）
        for doc in merged_multi_docs:
            print(doc)

        # 2 调用重排序模型
        # reranked_docs = self._step_2_rerank_merged_docs(state, merged_multi_docs)  # 第 2 步:调重排模型打分、按分从高到低排好
        #
        # # 3 断崖测试保留top_k条数据
        # cutoff_docs = self._step_3_cliff_cutoff(reranked_docs)  # 第 3 步:按"断崖"截取——至少留 3 条、最多 10 条,分数出现断崖就提前截
        # for doc in cutoff_docs:
        #     print(doc)  # 调试打印：把截完留下的每条都打出来（单跑时能直接看到最终结果）
        #
        # # 4 更新state
        # state["reranked_docs"] = cutoff_docs  # 直接改 state 本身（和 e 同款写法），再把整个 state 返回；g 节点下一步读的就是这个键
        return state

    # 步骤1参数数据结构处理
    def _step_1_merge_multi_source_docs(self, state):
        final_docs = []  # content,title,chunk_id,url,source  # 结果箱:最后装的是统一格式的字典，每项固定 5 个键（见下面两段循环）
        rrf_chunks = state["rrf_chunks"]  # e 融合后的本地 chunk（最多 5 条）.注意是 state[...] 直接取键——e 没跑、或键不存在时会报 KeyError，不像 .get() 那样返回 None
        web_docs = state["web_search_docs"]  # d 搜回的网页（3 条）.同上,直接取键

        # 处理rrf_chunks结构
        for chunk in rrf_chunks:  # 本地 chunk 一条一条改格式
            format_rrf_doc = {
                "content": chunk.get("content"),  # 正文：chunk 原来的 content
                "title": chunk.get("item_name"),  # 标题:注意这里取的是 item_name（商品名,如 BrotherHAK180烫金机），不是 chunk 的标题字段——chunk 本身没有独立的 title 键
                "chunk_id": chunk.get("chunk_id"),  # chunk 编号:g 生成答案时靠它定位原文
                "url": None,  # 网址:本地 chunk 没有网址,填 None;和网页那路的 url 区分开
                "source": "local",  # 来源标记:本地
            }
            final_docs.append(format_rrf_doc)  # 改好一条、装进结果箱

        # 处理web_docs结构
        for web_doc in web_docs:  # 网页一条一条改格式，键名和上面完全一致（这就是“统一格式”的意思）
            format_web_doc = {
                "content": web_doc.get("snippet"),  # 正文:网页的摘要（d 只存了 snippet，没有整页正文，所以重排模型看到的“网页内容”只是摘要）
                "title": web_doc.get("title"),  # 标题:网页标题
                "chunk_id": None,  # chunk 编号:网页没有 chunk_id,填 None
                "url": web_doc.get("url"),  # 网址:网页的地址
                "source": "web",  # 来源标记:网页
            }
            final_docs.append(format_web_doc)  # 先装本地 chunk、后装网页——合并后的顺序是本地在前、网页在后（第 2 步重排时会重新排，这个先后不影响最终结果）
        return final_docs

    # 步骤2模型重排序
    # def _step_2_rerank_merged_docs(self, state: QueryGraphState, merged_multi_docs: List[Dict[str, Any]]):
    #     rewritten_query = state.get("rewritten_query")  # 改写后的问题:重排模型要拿它和每篇文档逐对比较相关度
    #     contents = [doc.get("content") for doc in merged_multi_docs]  # 只把每篇的 content 抽出来排成一个列表（重排模型只看正文，不看 title/url/source）。注意某篇 content 是 None 时，这里会混进一个 None，调模型时可能报错——无校验
    #     # 重排序模型得分
    #     rerank_scores = rerank_documents(rewritten_query, contents)  # 调百炼 TextReRank:返回一个分数列表,标和 contents 一一对应（第 i 个分数就是第 i 篇文档的）；工具内部非 200 会抛 RuntimeError，分数是按原下标填回的（见 utils/reranker_http_utils.py）
    #     # 结果合并
    #     scored_docs = [{**doc, "score": score} for doc, score in zip(merged_multi_docs, rerank_scores)]  # zip 把“文档列表”和“分数列表”按下标配对，{**doc, "score": score} 把分数塞进每篇字典的副本里（原字典不动）。下面注释掉的 for 循环是同一段逻辑的手写版，结果一样
    #     # for doc, score in zip(merged_multi_docs, rerank_scores):
    #     #     scored_docs.append({
    #     #         "content": doc.get("content"),
    #     #         "title": doc.get("title"),
    #     #         "chunk_id": doc.get("chunk_id"),
    #     #         "url": doc.get("url"),
    #     #         "source": doc.get("source"),
    #     #         "score": score
    #     #     })
    #
    #     # 结果按照匹配分数排序
    #     sorted_score_docs = sorted(scored_docs, key=lambda x: x["score"], reverse=True)  # 按 score 从高到低排；x 是 (文档字典, )——这里 x 就是一篇带 score 的字典，x["score"] 取它的分数。分数相同时保持原顺序（sorted 稳定）
    #
    #     return sorted_score_docs
    #
    # # 断崖测试，取值
    # def _step_3_cliff_cutoff(self, reranked_docs: list[Dict]):
    #     upper_bound = min(10, len(reranked_docs))  # 断崖结束  # 上限：最多留 10 条。文档不足 10 条时取实际条数（比如只有 8 条就最多留 8 条）
    #     lower_bound = min(3, len(reranked_docs))  # 断崖开始  # 下限：至少留 3 条。文档不足 3 条时取实际条数
    #
    #     cutoff_pos = upper_bound  # 默认截断位置 = 上限（没发现断崖就留满上限条）
    #     for index in range(lower_bound - 1, upper_bound - 1):  # 从第 3 条（下标 lower_bound-1 = 2）开始，逐对检查相邻两条的分数；到倒数第 2 条为止（最后一对是下标 upper_bound-2 和 upper_bound-1）。文档少于 3 条时这个 range 是空的，循环一次都不跑、直接留全部
    #         print(index)  # 调试打印：把正在检查的下标打出来（单跑时会看到 2、3、4……一串数字）
    #         current_score = reranked_docs[index].get("score")  # 前一条的分数
    #         next_score = reranked_docs[index + 1].get("score")  # 后一条的分数（第 2 步已排过序，所以 current_score >= next_score，分差不会是负数）
    #         # 分差
    #         abs_gap = current_score - next_score  # 绝对分差：前后两条差了多少分
    #         # 比率
    #         rel_gap = abs_gap / (abs(current_score) + 1e-6)  # 相对分差：分差占前一条分数的比例；+1e-6（0.000001）是防 current_score 为 0 时除零报错
    #         if abs_gap > 0.5 or rel_gap >= 0.25:  # 断崖判定：绝对分差超过 0.5，或者相对分差达到 25%，就认为这里出现“断崖”——后面的文档相关度断崖式下跌，不值得要了
    #             cutoff_pos = index + 1  # 截断位置 = 当前下标 + 1：留到当前这一条为止（比如 index=3 时发现断崖，就留前 4 条）
    #             break  # 只找第一个断崖，找到就停，不再往后看
    #     return reranked_docs[:cutoff_pos]  # 切片取前 cutoff_pos 条交给 g；没断崖时就是前 upper_bound 条（最多 10 条）


if __name__ == "__main__":
    mock_state = {
        "rewritten_query": "怎么测这块主板的短路问题？",
        "rrf_chunks": [
            {
                "chunk_id": "local_1",
                "item_name": "主板维修手册",
                "content": "主板短路通常表现为通电后风扇转一下就停，可以使用万用表的蜂鸣档测量。"
            },
            {
                "chunk_id": "local_2",
                "item_name": "闲聊",
                "content": "今天中午去吃猪脚饭吧，这块主板外观很漂亮。"
            },
            {
                "chunk_id": "local_1",
                "item_name": "主板维修手册",
                "content": "主板短路通常表现为通电后风扇转一下就停，可以使用万用表的蜂鸣档测量。"
            },
            {
                "chunk_id": "local_2",
                "item_name": "闲聊",
                "content": "今天中午去吃猪脚饭吧，这块主板外观很漂亮。"
            },
            {
                "chunk_id": "local_1",
                "item_name": "主板维修手册",
                "content": "主板短路通常表现为通电后风扇转一下就停，可以使用万用表的蜂鸣档测量。"
            },
            {
                "chunk_id": "local_2",
                "item_name": "闲聊",
                "content": "今天中午去吃猪脚饭吧，这块主板外观很漂亮。"
            },
        ],
        "web_search_docs": [
            {
                "url": "https://example.com/repair",
                "title": "短路查修指南",
                "snippet": "主板通电前先打各主供电电感对地阻值，阻值偏低就是短路。"
            },
            {
                "url": "https://example.com/news",
                "title": "科技新闻",
                "snippet": "苹果发布新款手机，A系列芯片性能提升20%。"
            },
            {
                "url": "https://example.com/repair",
                "title": "短路查修指南",
                "snippet": "主板通电前先打各主供电电感对地阻值，阻值偏低就是短路。"
            },
            {
                "url": "https://example.com/news",
                "title": "科技新闻",
                "snippet": "苹果发布新款手机，A系列芯片性能提升20%。"
            },
            {
                "url": "https://example.com/repair",
                "title": "短路查修指南",
                "snippet": "主板通电前先打各主供电电感对地阻值，阻值偏低就是短路。"
            },
            {
                "url": "https://example.com/news",
                "title": "科技新闻",
                "snippet": "苹果发布新款手机，A系列芯片性能提升20%。"
            },
        ],
    }

    node_rerank = NodeRerank()
    result = node_rerank(mock_state)
