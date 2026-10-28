# ============================================================
# 检索端 d 节点：NodeWebSearchMcp（网络搜索节点 / MCP 调用）
# 注释版（按 b 节点那种写法：长行尾注释，一行讲透一个点）
#   【定义】= 只是把类/函数定义出来，还没有运行
#   【运行第几步】= process() 真跑起来时，这一行在第几步被执行
#
#
# 这个节点在整条链里的位置：查询图 a 节点确认放行后，并行三路中的第三路（网络搜索）
#   （main_graph 里 a 的条件路由：answer 为空时并行走 b 普通检索 / c HyDE 检索 / d 网络搜索）
#   a 给它：state["rewritten_query"]（改写后的完整问题）——注意它只用这一个键，
#   item_names 它碰都不碰（不像 b/c 那样拿 item_names 当过滤条件，网上搜什么全靠改写问题里写了什么）
#   它干的事：不调 LLM、不向量化、不查 Milvus——通过 MCP（Model Context Protocol）协议，
#             去调百炼（DashScope）的 bailian_web_search 联网搜索工具，搜回 3 个网页，
#             再把每个网页只摘出 url / title / snippet（摘要）三个字段，装成一个列表
#   它给后面留下的：state["web_search_docs"]——一个 dict 列表，每项形如
#             {"url": 网页地址, "title": 网页标题, "snippet": 摘要正文}
#   和 e、f 的衔接（容易看错的一点）：e 融合节点（NodeRrf）的 docstring 虽然写着“将多路召回的
#             结果（向量、HyDE、Web）进行加权融合”，但它实际的代码只融合了 embedding_chunks 和
#             hyde_embedding_chunks 两路，web_search_docs 它根本没碰；d 的结果是绕过 e、
#             直接在 f 重排节点的 _step_1_merge_multi_source_docs 里才并进去的——f 把 RRF 后的 chunk
#             和 web_docs 各自改写成统一格式（content / title / chunk_id / url / source），
#             网页那路的 content 就是这里的 snippet、title 就是这里的 title、chunk_id 填 None、
#             url 填这里的 url、source 标成 "web"，再一起交给重排模型打分
# ============================================================

import asyncio  # 【定义】Python 的异步库；本文件只用它一处——process 里 asyncio.run(...)，把下面那个 async 的 _mcp_call 跑起来（见第 5 步注释）；没有它，async 函数调了也只会返回一个协程对象、不会真执行
import json  # 【定义】两个用处：process 第 3 步把 MCP 返回的 JSON 文本转回 dict（json.loads）；本文件 __main__ 里没用到它（不像 a/b 的 __main__ 那样拿它打印结果，见 __main__ 注释）

from agents.mcp import MCPServerStreamableHttp  # 【定义】MCP 客户端类，来自 agents 包（OpenAI Agents SDK 里的 MCP 支持）：MCPServerStreamableHttp 的意思就是“用 Streamable HTTP 这种传输方式连 MCP 服务器”——MCP 是模型调用外部工具的一种标准协议，这里的“外部工具”就是百炼的联网搜索；和 langchain 的工具、和直接调 requests 发 HTTP 请求都不是一回事

from config.bailian_mcp_config import mcp_config  # 【定义】百炼 MCP 的配置对象，在 config/bailian_mcp_config.py：一个 McpConfig 数据类，两个字段都是读 .env——mcp_base_url 读 MCP_DASHSCOPE_BASE_URL（百炼 MCP 服务的地址）、api_key 读 DASHSCOPE_API_KEY（调用百炼要用的密钥）；这个文件你之前给老师链接时就指向过它，两仓都有同一份
from processor.query_processor.base import NodeBase  # 【定义】本节点的父类 NodeBase 在 processor/query_processor/base.py：提供 __call__——先打「开始啦」日志、调 process、再打「完成啦」日志，异常原样往上抛；和导入端 base.py 是同款套路、两个不同的文件，别混。注意 __main__ 里是 node(init_state) 走 __call__（和 b/c 的 .process 直调不同，见 __main__ 注释）
from processor.query_processor.state import QueryGraphState  # 【定义】查询图共用的 state 类型（TypedDict）；本节点用到的键是 rewritten_query（读）、web_search_docs（写），只用作类型标注，运行时就是普通 dict
from tool.logger import logger  # 【定义】项目日志对象；本文件只在 process 开头打一行节点标记


class NodeWebSearchMcp(NodeBase):  # 【定义】检索端 d 节点类，继承 NodeBase；类名直译就是“用 MCP 做网络搜索的节点”
    """
    节点功能，调用外部搜索引擎补充信息
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_web_search_mcp"  # 【定义】类属性：这个节点在图里登记的名字，和查询图 main_graph 里 add_node("node_web_search_mcp", ...) 的键、父类日志里打的 {self.name} 都是它

    def process(self, state: QueryGraphState) -> QueryGraphState:  # 【定义】节点主入口：只有 3 步，没有像 a 那样的 _step_2/_step_3 之类的方法，调 MCP 的逻辑单独抽成了一个 async 方法 _mcp_call（process 是同步的、_mcp_call 是异步的，两者靠 asyncio.run 衔接，见第 5 步）
        """
        节点逻辑
        :param state: 工作流状态对象
        :return: 更新后的状态对象
        """
        # 【定义】这行 docstring 里 :param / :return 是文档写法：return 写的是“更新后的状态对象”，但实际返回的不是整个 state，而是一个只带 web_search_docs 一个键的部分更新 dict（见最后一步注释）——LangGraph 会把这个部分更新合并进整图 state 里，别的键不会丢；但单从这行字面看容易误以为返回了完整 state，读的时候以最后一步代码为准

        # TODO
        logger.info(f"【{self.name}】节点逻辑")  # 【运行第1步】# TODO 是原代码留的待办标记（意思是这块还没完全定稿）；紧接着打一行节点标记日志

        # 1 参数
        query = state.get("rewritten_query")  # 【运行第2步】从 state 取改写后的问题接进 query：这是本节点唯一要用的输入——不像 b/c 还要 item_names，这里搜什么全靠它；注意这里没有校验，rewritten_query 是 None 时也不会在这里报错，而是原样传进 _mcp_call、最后作为 MCP 工具的 query 参数发出去，百炼那边收到一个 null 查询会怎样、是返回空结果还是报错，得单跑看
        docs = []  # 解析结果  # 【运行第3步】先备一个空列表当「结果箱」：下面第 3 步解析出来的每个网页（只留 url / title / snippet 三样）逐个往里装；注意它是在调 MCP 之前就建好的——调 MCP 若中途抛错，这个空列表根本没机会被返回（异常直接往上抛、整个节点中断），它不是“失败时返回空列表”的兜底

        # 2 调用mcp服务
        result = asyncio.run(self._mcp_call(query))  # 【运行第4步】真正去调 MCP：self._mcp_call(query) 本身是个 async 函数，调它只会得到一个还没执行的协程对象，必须包一层 asyncio.run(...) 才能真跑起来——asyncio.run 的意思是“新建一个事件循环、把这个协程跑完、再关掉循环”，返回的是协程的返回值（这里就是 MCP 工具的调用结果）接进 result。⚠一个待验证的坑：asyncio.run 不能在一个已经跑着的事件循环里再调（会报 RuntimeError: asyncio.run() cannot be called from a running event loop）——图里同步 invoke() 走这条路没问题，但如果以后有人在 async 环境（比如异步版 LangGraph、FastAPI 的 async 接口）里调这个节点，这里就会炸；那时得改成 await 写法，而不是 asyncio.run
        # print(result)
        #MCP是异步服务

        # 3 结果解析
        json_text_str = result.content[0].text  # 【运行第5步】从 MCP 的调用结果里取回来的 JSON 文本：result 是 MCP 的 CallToolResult（调工具返回的结果对象），.content 是它带的内容块列表，[0] 取第一块，.text 是那块里的文本——百炼这个搜索工具就是把搜索结果包成一段 JSON 文本放在第一块里返回的。⚠这里没有任何防备：content 要是空列表，[0] 直接 IndexError；第一块要是没有 .text（比如返回的是图片块），直接 AttributeError；这些情况在代码里都没兜底，全靠百炼每次都按老规矩返回
        result_json_obj = json.loads(json_text_str)  # 【运行第6步】把 JSON 文本转回 Python dict 接进 result_json_obj：json.loads 是硬解——文本不是合法 JSON（比如百炼返回了一句报错提示）时这行直接抛错、节点中断；变量名里的 obj 就是 object（对象）的意思
        pages = result_json_obj.get("pages")  # 【运行第7步】用 .get("pages") 取搜索结果的页面列表接进 pages：.get 取不到键返回 None 而不是 KeyError——但下面第 8 步是直接 for page in pages 遍历，pages 要是 None（比如百炼换了字段名、或这一轮一个结果都没返回），遍历 None 会报 TypeError；“取不到不崩”和“取到了是 None 也能用”是两回事，这里只防了前者
        for page in pages:  # 【运行第8步】逐页过这个列表：page 是其中一个网页的 dict，至少带 snippet / url / title 三个键（下面三行就靠这三个键取值）
            snippet = (page.get("snippet") or "").strip()  # 【运行第9步】取这页的摘要：先 .get("snippet") 取值，or "" 是值是 None 或空字符串时换成空串（None.strip() 会报错，先换掉再 strip 才安全），最后 .strip() 去掉两头的空白（换行、空格这些）；和 a 步骤6 那里 (res.get(...) or "").strip() 是同款写法
            url = (page.get("url") or "").strip()  # 【运行第10步】取这页的网址：同款 or "" + .strip() 处理——url 两头一般没空白，这行更多是和 snippet、title 保持写法一致、顺手防一手
            title = (page.get("title") or "").strip()  # 【运行第11步】取这页的标题：同上；注意这里取的是网页的标题（比如文章名），不是 chunk 的 title——f 节点 _step_1 里就是拿这个 title 当合并后文档的 title 用的
            docs.append({  # 【运行第12步】把这一页摘成的 dict 装进结果箱：只留三样——全文不存、只存摘要，因为 f 节点重排时用的就是 snippet 当 content（见文件头衔接注释）
                "url": url,  # 网页地址：f 节点合并时会把它原样放进合并后文档的 url 字段（本地 chunk 那路的 url 是 None，靠这个字段区分来源）
                "title": title,  # 网页标题：f 节点合并时会把它放进合并后文档的 title 字段（本地 chunk 那路的 title 是 item_name，和这里不是同一个东西）
                "snippet": snippet,  # 摘要正文：f 节点合并时会把它放进合并后文档的 content 字段——也就是说重排模型看到的“网页内容”其实只是摘要，不是整页正文
            })
        # print(docs)
        return {"web_search_docs": docs}  # 【运行第13步】本节点的交卷：返回一个只带 web_search_docs 一个键的 dict——不是把整个 state 原样交回，而是 LangGraph 的“部分更新”写法，图收到后会把它合并进 state（别的键如 item_names、rewritten_query、answer 都原样保留）；f 节点下一步读的就是这个键。注意这里没有像 b/c 那样写 responses[0] if responses else [] 的兜底——docs 初始就是 []，pages 为空时循环一次都不跑、直接返回 {"web_search_docs": []}，f 拿到空列表时只重排本地 chunk、不会崩；但 pages 是 None 或前面哪步抛错时，这里根本到不了

    # mcp工具调用
    async def _mcp_call(self, query):  # 【定义】调 MCP 的方法：前面加了 async，说明它是个异步函数——函数体里带 await 的那几行只有在事件循环里才能跑；process 是同步函数、不能直接 await 它，所以 process 里用 asyncio.run 包了一层。参数 query 就是 process 传进来的改写问题，原样往下传
        # mcp服务工具
        search_mcp_tool = MCPServerStreamableHttp(  # MCP服务调用工具【运行第1步】新建一个 MCP 服务器连接对象接进 search_mcp_tool：注意这一步只是“把连接配好”，还没真正连上（真连是下面 connect() 那行）；变量名 search_mcp_tool 直译就是“搜索用的 MCP 工具连接”
            name="search_mcp",  # 给这个 MCP 连接起个名字叫 search_mcp：只是标识用，出了问题看日志时能认出是它
            params={  # 连接参数，一次性配齐下面四样：
                "url": mcp_config.mcp_base_url,  # MCP 服务器的地址：从配置读（.env 里的 MCP_DASHSCOPE_BASE_URL），就是百炼那个 MCP 服务的 HTTP 地址
                "headers": {  # 请求头：每次连 MCP 服务器时都要带上下面这个认证头
                    "Authorization": f"Bearer {mcp_config.api_key}"  # 认证头：格式是 Bearer + 空格 + 密钥，f-string 把配置里的 api_key（.env 里的 DASHSCOPE_API_KEY）拼进去；Bearer 是 HTTP 里“持票人凭证”的标准写法，意思是“拿着这个密钥来的就是合法调用方”
                },
                "timeout": 10  # 超时时间 10（秒）：连不上、或服务器 10 秒内没回音就放弃——注意这是整个 MCP 客户端的超时，不是单次工具调用的超时
            },
            cache_tools_list=True,  # 放进缓存调用方便,缓存工具列表：连上后先向服务器问一次“你都有哪些工具”，问到的列表缓存起来、不用每次调用都重新问一遍；本节点每次 _mcp_call 都新建一个连接对象，所以这个缓存其实只在同一次调用内有效（下次再调又会重新建连接、重新问）
            max_retry_attempts=3  # 最多重试 3 次：连接失败、或调用中途断了，最多再试 3 次——注意它管的是 MCP 客户端层面的重试，不是工具本身的重试；百炼工具自己返回“没搜到”不算失败、不会触发重试
        )

        # 链接服务
        await search_mcp_tool.connect()  # 【运行第2步】真正连上 MCP 服务器：await 是“等它连完再往下走”的意思（异步函数里才能用 await）；连上之后这个对象才能调工具，没连上就调会报错

        # 发送请求
        result = await search_mcp_tool.call_tool(  # 【运行第3步】调服务器上的搜索工具：await 等它搜完、把结果返回，接进 result
            tool_name="bailian_web_search",  # 工具名：百炼 MCP 服务上挂的那个联网搜索工具就叫这个名字——名字写死在这里，百炼那边改名、或这个 MCP 服务没挂这个工具，这里就会报“找不到工具”
            arguments={"query": query, "count": 3},  # 传给工具的参数：query 是改写问题（原样传过去搜什么就由它定），count 是 3（只要 3 个网页的结果）；注意这里没有把 item_names 传过去——网上搜不搜得到想要的商品，全看改写问题里有没有把商品名写清楚
        )
        await search_mcp_tool.cleanup()  # 【运行第4步】用完断开连接、收拾资源：cleanup 是“清理”的意思，调完工具就把连接关掉，不占着。⚠注意它写在 call_tool 之后、return 之前——如果 call_tool 那行抛了错，执行根本到不了这里，连接就没人关了（没有 try/finally 兜底）；单次调用泄漏一次连接问题不大，但反复失败时就一直在漏
        return result  # 【运行第5步】把 MCP 工具的调用结果原样返回给 process：不拆、不加工，拆 JSON、取 pages 的事留给 process 第 3 步

if __name__ == "__main__":  # 【定义】单节点测试入口：只有直接运行这个文件时才进这一段，被查询图 import 调用时不会跑（和 a、b、c、导入端各节点同款套路）
    nodeWebSearchMcp = NodeWebSearchMcp()  # 【运行第1步】把节点对象建出来，走父类 NodeBase 的构造；变量名 nodeWebSearchMcp 是驼峰写法，和文件里其他 snake_case 变量风格不一致，只是名字、没有含义（b 的 __main__ 里 searchNode、c 的 node_search_embedding_hyde 也各写各的）
    init_state = {  # 【运行第2步】手工组装假 state：只给一个键就够本节点用——rewritten_query 是 process 第 2 步直接 .get() 取的唯一输入；session_id / original_query / item_names / answer 这些键 d 一个都不碰，不用给
        "rewritten_query":"黑神话悟空通关攻略"  # 测试问题：问的是《黑神话：悟空》这款游戏的通关攻略——和 hak180 产品完全没关系，纯粹拿一个“网上一定有、本地知识库一定没有”的问题来验联网搜索这条路通不通；注意冒号后面没写空格（原代码就这么写的），不影响运行
    }
    response = nodeWebSearchMcp(init_state)  # 【运行第3步】真正开跑：注意这里是 node(state) 走父类 __call__ 再转 process（和 a/g 的 __main__ 同款，不像 b/c 的 .process(...) 直调）——所以这次控制台会出现 base.py 的「开始啦 / 完成啦」日志行；返回的 response 接到的是只带 web_search_docs 一个键的 dict，不是完整 state。⚠注意：这一版 __main__ 到这里就结束了，没有 print、没有 json.dumps——跑完什么输出都不打，控制台只能看到日志行和 process 里的打印（那两行 print 还被注释着），想看搜回来的 3 个网页，得自己加一行 print(response)，或把它转成 JSON 打印
