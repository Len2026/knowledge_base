# ============================================================
# 检索端 a 节点：NodeItemNameConfirm（商品名称确认节点）——完整版
# 这个节点在整条链里的位置：检索（查询）端的第一个节点，图入口
#   （查询图 main_graph.py 里 set_entry_point("node_item_name_confirm")，
#    它跑完后由 _route_after_name_confirm 看 state["answer"] 决定走向：
#    answer 有内容 → 直达 g 答案输出节点（把追问句/抱歉句直接给用户）；
#    answer 为空字符串 → 并行走 b 普通检索 / c HyDE 检索 / d 网络搜索，再经 e 融合、f 重排、g 生成）
#   前端给它：state["original_query"]（用户原话）、state["session_id"]（哪一轮会话）
#   它干的事：取回这个会话的历史消息、把用户这句话存进 MongoDB，再让 LLM 结合历史
#             从问题里提取商品名 item_names 并改写出一个独立完整的问题 rewritten_query，
#             然后拿每个商品名去 Milvus 的 item_name 集合（导入端 e 步骤6 建的那张表）做混合检索，
#             按分数对齐成确认名单/候选名单，最后由步骤7 三选一决定 answer 写什么、放不放行检索，
#             步骤8 再把结论回写进 MongoDB 的对话记录。
#   它给后面留下的：state["item_names"]（确认后的标准商品名，没确认时为空列表）、
#             state["rewritten_query"]（改写问题）、state["answer"]（路由的开关，见上）
# ============================================================
"""
一
    format
    用于字符串格式化,支持位置参数、关键字参数、对齐、填充、数值格式化及自定义对象格式化
    # 默认参数
    print("Hello {}, your balance is {}.".format("Adam", 230.2346))
    # 位置参数
    print("Hello {0}, your balance is {1}.".format("Adam", 230.2346))
    # 关键词参数
    print("Hello {name}, your balance is {blc}.".format(name="Adam", blc=230.2346))
    # 混合参数
    print("Hello {0}, your balance is {blc}.".format("Adam", blc=230.2346))

    Hello Adam, your balance is 230.2346.

    # 整数参数
    print("数字:{:d}".format(123))
        数字: 123
    # 浮点参数
    print("浮点数:{:f}".format(123.4567898))
        浮点数:123.456790
    # 八进制，二进制和十六进制格式
    print("bin: {0:b}, oct: {0:o}, hex: {0:x}".format(12))
        bin: 1100, oct: 14, hex: c

    占位符可以按顺序填充，也可以指定索引：
    "{1} {0}".format("Python", "Hello")  # 输出: Hello Python

    关键字参数
    可以使用关键字参数提高可读性：
    "Name: {name}, Age: {age}".format(name="Alice", age=30)  # 输出: Name: Alice, Age: 30
    位置参数与关键字参数可以混合使用，但位置参数必须在关键字参数之前

    列表、元组和字典解包
    列表或元组:
    data = ["Alice", 30]
    "Name: {}, Age: {}".format(*data)  # 输出: Name: Alice, Age: 30
    字典:
    info = {"name": "Alice", "age": 30}
    "Name: {name}, Age: {age}".format(**info)  # 输出: Name: Alice, Age: 30
    对齐与填充
    可以通过 : 指定对齐方式和填充字符：
    < 左对齐，> 右对齐，^ 居中
    默认填充为空格，也可指定单个字符填充

    "{:<10}".format("left")   # 左对齐
    "{:>10}".format("right")  # 右对齐
    "{:^10}".format("center") # 居中
    "{:*^10}".format("star")  # 居中并用 * 填充

    数值格式化
    支持二进制、八进制、十进制、十六进制及浮点数精度：

    "{:b}".format(10)   # 二进制: 1010
    "{:o}".format(10)   # 八进制: 12
    "{:x}".format(255)  # 十六进制: ff
    "{:.2f}".format(3.14159)  # 浮点数保留两位: 3.14
    "{:.0%}".format(0.85)     # 百分比: 85%

    自定义对象格式化
    通过在类中实现 __format__ 方法，可以自定义对象的格式化行为：

    class Temperature:
        def __init__(self, celsius):
            self.celsius = celsius
        def __format__(self, format_spec):
            if format_spec == 'f':
                return f"{self.celsius * 9/5 + 32:.1f}°F"
            return f"{self.celsius:.1f}°C"
    t = Temperature(25)
    "{:f}".format(t)  # 输出: 77.0°F
    "{:}".format(t)   # 输出: 25.0°C
"""
import json  # 【定义】两个用处：步骤4 把 LLM 返回的 JSON 字符串转回 dict（json.loads）；__main__ 里把结果 state 转成 JSON 文本（json.dumps）
from os.path import join  # 【定义】从 os.path 里导入 join（拼路径用的）——但本文件从头到尾没有任何一行用它，是个没用上的导入，留着不报错、删了也不影响，别去文件里找它的调用
from typing import Any, Dict, List  # 【定义】只是类型标注用：Dict / List 标在步骤5、6、7 的参数和变量上，Any 标在步骤4 的 history 标注里；运行时不做任何检查

from langchain_core.messages import SystemMessage, HumanMessage  # 【定义】步骤4 拼给 LLM 的消息对象：SystemMessage = 系统人设那一条，HumanMessage = 用户这一条（模板填好后的 prompt 文本装在它里面）

from config.milvus_config import milvus_config  # 【定义】Milvus 配置对象；本文件只在步骤5 用它读了一次 item_name 集合名（而且读完还没真用上，见步骤5 注释）
# 【定义】本节点的父类 NodeBase 在 processor/query_processor/base.py：提供 __call__——先打「开始啦」日志、调 process、再打「完成啦」日志，异常原样往上抛；和导入端 base.py 是同款套路、两个不同的文件，别混
from processor.query_processor.base import NodeBase
# 【定义】步骤4 的两个提示词常量，都在 prompt/item_name_confirm.py：TEMPLATE 是带 {history_text} / {query} 两个占位符的模板正文，SYSTEM_PROMPT 是系统人设那一句（“你是一个专业的客服助手……”）；下一行末尾的反斜杠是续行符，把这一条 import 接到下一行写，不是除法也不是路径
from processor.query_processor.prompt.item_name_confirm import ITEM_NAME_EXTRACT_TEMPLATE, \
    ITEM_NAME_EXTRACT_SYSTEM_PROMPT
from processor.query_processor.state import QueryGraphState  # 【定义】查询图共用的 state 类型（TypedDict）；字段有 original_query / rewritten_query / item_names / answer / session_id 等，只用作类型标注，运行时就是普通 dict
from tool.logger import logger  # 【定义】项目日志对象；本文件只在 process 开头打一行节点标记，__main__ 里那行 logger.info 还被注释着
from utils.embedding_utils import generate_embeddings  # 【定义】向量化工具，和导入端 f 节点用的是同一个：吃一个字符串列表，一次返回 {"dense": [...], "sparse": [...]}，稠密 1024 维
from utils.llm_utils import get_llm_client  # 【定义】拿 LLM 客户端的入口；步骤4 用 json_mode=True 调它，要求模型按 JSON 模式输出
from utils.milvus_utils import hybrid_search, create_hybrid_search_requests, get_milvus_client  # 【定义】步骤5 的三件套：get_milvus_client 拿客户端（单例）、create_hybrid_search_requests 把稠密+稀疏两个向量组装成混合检索请求、hybrid_search 真去 Milvus 里查
from utils.mongo_history_utils import get_recent_messages, save_chat_message, update_message_item_names  # 【定义】MongoDB 对话历史的三件套：get_recent_messages 按 session_id 取历史，save_chat_message 存/更新一条消息（不给 message_id 是新增、给 message_id 是更新那一条），update_message_item_names 是这一版新增导入的——步骤7 命中时批量给旧消息补写 item_names 就靠它


class NodeItemNameConfirm(NodeBase):  # 【定义】检索端 a 节点类，继承 NodeBase；类名直译就是“确认商品名节点”
    """
    节点功能：确认用户问题中的核心商品名称。
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_item_name_confirm"  # 【定义】类属性：这个节点在图里登记的名字，和查询图 main_graph 里 add_node("node_item_name_confirm", ...) 的键、父类日志里打的 {self.name} 都是它

    def process(self, state: QueryGraphState) -> QueryGraphState:  # 【定义】节点主入口：调度 1→8 步；注意它不被直接调——图里和 __main__ 里都是 node(state) 先走父类 __call__ 再转到这里
        """
        节点逻辑
        """
        logger.info(f"【{self.name}】节点逻辑")  # 【运行第1步】打一行节点标记日志；f"..." 是 f-string，{self.name} 会被替换成上面的 node_item_name_confirm

        # 1 参数校验
        session_id, original_query = self._step_1_validate_params(state)  # 【运行第2步】跳去 _step_1：从 state 里取并校验 session_id 和 original_query，一次返回两样，这里用逗号拆开接住

        # 2 获取历史消息
        history = get_recent_messages(session_id)  # 【运行第3步】⚠看代码别看原注释：这一行实际干的是「取历史」——按 session_id 取这个会话最近的历史消息，接进 history（一个列表，每项是一个 dict，至少带 role / text / _id 等键，步骤4 靠 role/text 拼上下文、步骤7 靠 _id 和 item_names 找要回填的旧消息）。原注释写的是“2 保存用户消息”、下一段写的是“3 获取历史消息”，两个注释和代码正好写反了位置，以代码为准。顺序本身和上一版相反：这一版先取历史、这时本句还没存进去，所以 history 里只有之前的对话、本句不会在步骤4 里重复出现
        #print(history)

        # 3 保存用户消息
        message_id = save_chat_message(session_id, "user", original_query)  # 【运行第4步】这一行实际干的才是「存本句」：三个位置参数依次是 会话id / 角色写死 "user" / 文本就是原问题；不带 message_id 参数＝新增一条记录，返回值是这条新记录的主键 id，接进 message_id——先只存一句原话、占个位置拿个 id，rewritten_query 和 item_names 要等步骤8 拿着这个 id 回来更新同一条记录（先登记、后补全，就是这个 id 串起来的）
        print(f"mongo的数据主键{message_id}")  # 【运行第5步】调试打印：把刚存进去那条记录的主键打出来，肉眼确认真存进去了

        # 4 llm识别item_names和rewritten_query
        extract_res = self._step_4_extract_info(original_query, history)  # 【运行第6步】跳去 _step_4：把原问题和历史递过去，让 LLM 提取商品名并改写问题，返回一个 dict 接进 extract_res（键 item_names / rewritten_query 在步骤4 里保证都有，见那边注释）
        item_names = extract_res["item_names"]  # 【运行第7步】用 [] 直接取键：商品名列表（LLM 觉得问里提到的，例如 __main__ 那句期望提出 ["网桥"]）；步骤4 保证了键一定存在，所以这里不会 KeyError，且这一版步骤4 的清洗已经赋值生效，取到的是去掉空白的名单
        rewritten_query = extract_res["rewritten_query"]  # 【运行第8步】改写后的问题：把代词、口语补全成包含商品名的独立完整问题，后面 b/c 节点检索用的应该是它而不是原话
        state["item_names"] = item_names  # 【运行第9步】先把提取出的商品名写回 state——注意这是「LLM 原始提取版」，还不是步骤6 对齐确认后的版本；步骤7 还会用确认结果覆盖一次它（命中时换成库内标准名、没命中时清空），别把这一行当最终结果
        state["rewritten_query"] = rewritten_query  # 【运行第10步】把改写问题写回 state，交给后面的检索节点用

        # 5 向量化检索(item_names)
        query_results = self._step_5_vectorize_and_query(item_names)  # 【运行第11步】跳去 _step_5：把每个商品名向量化，去 Milvus 的 item_name 集合里各查最像的 3 条，返回一个列表接进 query_results，每项形如 {"extracted_name": 提取名, "matches": [{"item_name": 库里名, "score": 分数}, ...]}
        # for item in query_results:
        #     print(item)

        # 6 检索结果对齐
        align_result = self._step_6_align_item_names(query_results)  # 【运行第12步】跳去 _step_6：纯本地按分数分档，不调模型也不查库——把 query_results 对齐成 {"confirmed_item_names": [≥0.8 确认的], "options": [0.6~0.8 候选的]} 接进 align_result
        print(align_result)  # 【运行第13步】这一版新打开的调试打印：把对齐结果打出来，单跑时先看这行就能知道走了步骤7 哪个分支——confirmed 非空走分支1、只有 options 走分支2、两个都空走分支3
        # 7 状态更新:answer有内容，answer没内容
        state = self._step_7_check_confirmation(state, align_result, history)  # 【运行第14步】跳去 _step_7：按 align_result 三选一更新 state 并 return 回来（这一版步骤7 每个分支都有 return，不再是上一版那个返回 None 的空壳）——有确认→item_names 换成确认名单、answer="" 放行检索；只有候选→answer 写追问句、路由直达 g 输出；全没命中→answer 写抱歉句
        print(state)  # 【运行第15步】调试打印：把步骤7 更新完的整个 state 打出来，重点核对 item_names 和 answer 是不是符合预期分支

        # 8 写入历史消息
        self._step_8_write_history(state, session_id=session_id, rewritten_query=rewritten_query, message_id=message_id)  # 【运行第16步】跳去 _step_8：把这一轮的结论落回 MongoDB——answer 非空时先存一条 assistant 消息，再拿第4步的 message_id 更新本句那条记录（补上 rewritten_query 和最终 item_names）；这步没有返回值要接，它靠的是写库这个副作用

        return state  # 【运行第17步】把 state 交回给图（经父类 __call__ 返回）；路由紧接着看 state["answer"] 决定下一站

    # 步骤1参数校验
    def _step_1_validate_params(self, state):  # 【定义】步骤1：从 state 取两个必填项,缺哪个就当场抛错，不让后面带着空值白跑 LLM 和向量检索
        session_id = state.get("session_id")  # 用 .get() 取键：没有这个键时返回 None 而不是 KeyError,好让下一行统一报错;session_id 是会话编号，前端传进来，取历史、存消息都靠它对上同一轮对话
        if not session_id:  # None、空字符串 "" 都会进这里（not 对两者都成立）
            raise Exception("session_id获取失败...")  # 抛通用 Exception 中断整个节点；注意它和下一项的 ValueError 不是同一个异常类型，纯粹是两行各写各的，没有分工含义
        original_query = state.get("original_query")  # 同样 .get() 取用户原问题；这一步只取不改，原话要原样存进 Mongo、原样喂给步骤4
        if not original_query:  # None 或空字符串都拦下：没问题可问，后面全是白跑
            raise ValueError("original_query参数不存在...")  # 抛 ValueError 中断；和上一项一个用 Exception、一个用 ValueError，不一致但都能中断，别当成有意区分

        return session_id, original_query  # 一次返回两样：会话id + 原问题，process 那边用逗号拆开接

    # 步骤4提取问题中的设备名称
    def _step_4_extract_info(self,original_query: str, history: List[Dict[str, Any]]):  # 【定义】步骤4：调 LLM，从原问题+历史里提取商品名并改写问题；注意编号从 4 起——步骤2、3 没有单独的方法，是在 process 里直接调的 mongo 工具函数，所以本文件的方法编号看着像跳号，其实和 process 的步号是对齐的。参数标注 list[str, Any] 写得不规范（list 只该带一个参数），但只是标注、不影响运行

        # ai模型
        ai_client = get_llm_client(json_mode=True)  # 拿 LLM 客户端并开 JSON 模式：要求模型输出必须是合法 JSON 字符串，因为下面要拿 json.loads 硬解它；不开这个模式模型容易在 JSON 前后多说几句话，loads 就直接报错

        # 上下文：根据history拼接
        history_text = ""  # 先备一个空字符串当「拼接容器」，下面循环里一条一条往后加
        for his in history:  # 逐条过历史消息：his 是其中一条的 dict
            role = his.get("role")  # 取这条的角色（"user" / "assistant"），取不到返回 None、拼出来会是 "None: ..."
            content = his.get("text")  # 取这条的正文；注意键名是 "text" 不是 "content"——Mongo 里存的字段就叫 text，写错键名会全取到 None
            history_text += f"{role}: {content}\n"  # 把这一条拼成「角色: 正文」一行追加到容器末尾，换行符让一条消息占一行；+= 是在原字符串后接着加（字符串不可变，实际是生成新串再赋回）

        # 提示词
        prompt = ITEM_NAME_EXTRACT_TEMPLATE.format(history_text=history_text, query=original_query)  # 把模板里的 {history_text} 换成刚拼好的历史文本、{query} 换成原问题，得到最终 prompt；.format 是按占位符名字对位填的，模板正文里给模型看的示例 JSON 那对大括号写成了双大括号，format 时会还原成单大括号，别去“修”它
        # print(prompt)
        messages = [  # 把两条消息组装成一个列表递给模型：顺序是系统在前、用户在后，和聊天接口的惯例一致
            SystemMessage(content=ITEM_NAME_EXTRACT_SYSTEM_PROMPT),  # 第一条：系统人设（“你是一个专业的客服助手，擅长理解用户意图和提取关键信息”）
            HumanMessage(content=prompt),  # 第二条：刚填好的模板全文（历史 + 当前问题 + 提取规则 + 要求的 JSON 格式）
        ]

        # 调用模型
        response = ai_client.invoke(messages)  # 真正调模型：把消息列表发过去，等它返回一个消息对象接进 response（这一步真花钱、真耗时，也是本节点最可能卡住/报错的一步）
        response_content = response.content  # 只取返回对象的 .content 属性＝模型输出的正文字符串（期望是一段 JSON 文本）；和 .text 不是一回事，这个对象上取正文就认 .content

        # 处理结果
        result = json.loads(response_content)  # 把 JSON 字符串转回 Python dict 接进 result；模型若没守 JSON 模式、多说了话，这行直接抛错、节点中断——前面开 json_mode=True 就是为了保这行
        if "item_names" not in result:  # 查键在不在（in 查的是键集合，不是值）：模型漏给了这个键就补一个空列表兜底，保证 process 里 extract_res["item_names"] 那行永远取得到
            result["item_names"] = []  # 建键并赋值：键原本没有，左边一写就新建（你在导入端 f/g 里问过的同款写法）
        if "rewritten_query" not in result:  # 同理：改写问题漏给了，也补一个兜底
            result["rewritten_query"] = original_query  # 兜底值就用原问题本身：没改写成，也好过给个空的，后面检索至少还能拿原话查
        if result["item_names"]:  # 列表非空才进（空列表是“假”值会跳过）：把每个商品名里的空白字符清洗掉再用
            result["item_names"] = [  # 这一版修好的地方：推导式左边写了 result["item_names"] = ，算出的新名单赋值回原键、覆盖旧名单，清洗这才真生效（上一版没写左边、算完就丢）；下面两行的读法和顺序看行尾注释
                name.replace(" ", "").replace("\n", "").replace("\t", "").replace("\r", "")  # 对单个名字的清洗：一串 .replace 连着调，从左往右依次执行——先删半角空格、再删换行、再删制表符、再删回车；每个 .replace 都返回一个新字符串喂给下一个，name 本身不变（字符串不可变）。为什么要洗：模型可能返回“华为 擎云 B530”这种带空格的名字，带着空格去向量检索和步骤6 做相等比较都会吃亏
                for name in result["item_names"]  # 推导式的循环部分：逐个取出（赋值前那份）名单里的名字，绑定到 name 上执行上一行；注意执行顺序是先跑这行循环、再对每个 name 跑上一行，和阅读的上下顺序相反（你在 d 节点列表推导式里追过的同款）
            ]

        return result  # 把 dict 返回给 process：{"item_names": [...], "rewritten_query": "..."}，两个键都已保证存在

    # 步骤5对item_name向量检索
    def _step_5_vectorize_and_query(self, item_names: list[str]) -> list[Dict]:  # 【定义】步骤5：把步骤4 提取的每个商品名拿去 Milvus 的 item_name 集合里查最像的库内标准名——因为用户嘴里的名字（“网桥玩意”）和库里的标准名未必一字不差，得靠向量相似度对上号；查的就是导入端 e 步骤6 建的那张 kb_item_names 表（一篇文档一条、存主体名和它的向量）
        results: list[Dict] = []  # 先备一个空列表当「结果箱」：一个提取名查出的一项往里装一项；提取名为空列表时循环一次都不跑，最后返回这个空列表，步骤6 拿到空列表就什么都对齐不出来

        # 1 向量化item_name
        embeddings = generate_embeddings(item_names)  # 一次把整个名单批量向量化（和 f 节点同款工具）：返回 {"dense": [每个名字一条 1024 维稠密向量], "sparse": [每个名字一条稀疏向量]}，两个子列表都和 item_names 按下标一一对应——第 i 个名字对应 dense[i] / sparse[i]，下面循环就靠这个 i 对位

        # 2 检索向量库
        milvus_client = get_milvus_client()  # 取 Milvus 客户端（项目封装的单例入口，和导入端 e/g 用的是同一个）
        collection_name = milvus_config.item_name_collection  # 把配置里的 item_name 集合名读出来接进 collection_name——⚠但下面 hybrid_search 那行并没用这个变量，集合名是写死的 "kb_item_names"；所以改 .env 里的配置改不动这步实际查的表，变量目前只是读了没用上，两边不一致时以写死那个为准（这一版也没改这点）
        for i in range(len(item_names)):  # 按下标循环：range(len(...)) 产出 0,1,2…，为什么不用 for name in item_names 直接遍历——因为要靠 i 去 embeddings 的两个子列表里取同号向量，名字本体反而是最后装箱时才用 item_names[i] 取
            dense_vector = embeddings.get("dense")[i]  # 先 .get("dense") 取出稠密向量列表，再 [i] 取第 i 个名字的那条；.get 取不到键返回 None、紧接着 [i] 就会报错，和直接 ["dense"][i] 在成功时没区别
            sparse_vector = embeddings.get("sparse")[i]  # 同理取第 i 条稀疏向量；稠密管“语义像不像”、稀疏管“关键词对不对得上”，混合检索两个都要喂

            reqs = create_hybrid_search_requests(dense_vector=dense_vector, sparse_vector=sparse_vector, limit=3)  # 把这一对向量组装成混合检索请求接进 reqs：limit=3 是每路最多取 3 条候选；只是组装请求、还没真查
            # 混合检索
            search_res = hybrid_search(  # 真正查 Milvus：把组装好的请求发过去，结果接进 search_res
                client=milvus_client,  # 用哪个客户端，就是上面取的那个
                collection_name="kb_item_names",  # 查哪张表：写死的字符串，就是 e 步骤6 建的 item_name 表；和上面 collection_name 变量读出的应该是同一个名字，但代码没用变量（见上面那行注释）
                reqs=reqs,  # 检索请求：上面刚组装的那份
                ranker_weights=(0.8, 0.2),  # 两路打分的权重：稠密占 0.8、稀疏占 0.2——语义为主、关键词为辅；是个元组，两数加起来正好 1
                norm_score=True,  # 把融合分数归一化：让分数落到可和 0.8 / 0.6 阈值直接比的尺度上，步骤6 的分档全靠它开着
                limit=3,  # 最终最多返回 3 条：所以每个提取名最多也就 3 个 matches，步骤6 里 mid_results[:3] 的切片上限其实和这里对齐
                output_fields=["item_name"]  # 查回来时每条带上 item_name 字段：步骤5 自己装箱和步骤6 对齐都只用名字+分数，不取别的字段，少取也少传
            )

            # 3 处理检索结果
            matches = []  # 给当前这个提取名备一个空的候选列表，下面逐条 hit 往里装；注意它在循环内侧、每轮重新建一个，各提取名的候选互不混
            if search_res and len(search_res) > 0:  # 两道关：search_res 本身不能是空/None，且长度要大于 0；混合检索返回的是“每路请求一组结果”的列表，这里只有一路请求，所以要用的就是第 0 组
                for hit in search_res[0]:  # 逐条过第 0 组里的每条命中：hit 是 Milvus 的命中对象，带 .entity（存的字段）和 .distance（分数）
                    matches.append({  # 把一条 hit 摘成一个只留两样的普通 dict 装进 matches：把 Milvus 对象转成后面步骤6 能直接 .get 的形状，就在这里转完
                        "item_name": hit.entity.get("item_name"),  # 库里的标准商品名：从 hit 的 entity 里按字段名取（output_fields 里声明要带的就是它）
                        "score": hit.get("distance"),  # 这条的相似度分数：从 hit 的 distance 改名成 score 存——步骤6 的 0.8 / 0.6 阈值比的就是它；注意取法和上一行不同，一个走 .entity.get、一个走 hit.get，是 Milvus 命中对象的固定用法
                    })

                results.append({  # 把当前提取名和它的候选打包成一项装进结果箱；⚠这行缩进在 if 里面：search_res 为空的那一轮，这个提取名连一项都不装、直接从 results 里消失——步骤6 靠 extracted_name 对照时就找不到它了，属于静默丢弃（和导入端 c 那个静默盲区同类）
                    "extracted_name": item_names[i],  # 提取名本体：靠下标 i 取回，和本轮用的向量是同一个名字；留着它是为了步骤6 在多个高分里挑“和提取名一字不差”的那个
                    "matches": matches,  # 刚装好的候选列表（可能一条都没有、是空列表，那种情况步骤6 会 continue 跳过）
                })
        return results  # 把结果箱返回给 process：一项对应一个提取名，每项带它的至多 3 个候选和分数

    # 步骤6结果对齐
    def _step_6_align_item_names(self, query_results: List[Dict]):  # 【定义】步骤6：纯规则对齐，不调模型不查库——把步骤5 的候选按分数分三档处理，给步骤7 备好“确认名单”和“候选名单”两个列表
        confirmed_item_names: List[str] = []  # 命中选项
        options: List[str] = []  # 可能选项

        # 循环结果，挑选命中项
        for res in query_results:  # 逐项过步骤5 的结果：一项 = 一个提取名 + 它的候选们；每个提取名独立走一遍下面的规则，互不影响
            extracted_name = (res.get("extracted_name", "") or "").strip()  # 取这项的提取名并收拾干净：.get 带默认 "" 防键缺失，or "" 防值是 None（None.strip() 会报错），最后 .strip() 去掉两头空白——它只用来和库内名做一字不差的相等比较，多一个空格都会比不上，所以先洗
            matches = res.get("matches", []) or []  # 取候选列表：键缺失给空列表、值是 None 也换成空列表，双保险后下面才能放心判空和遍历
            if not matches:  # 一个候选都没有（这个提取名在库里啥也没查到）：这一项直接放弃
                continue  # 跳过本项剩下的所有规则，去处理下一个提取名；注意是跳过本项、不是整个函数结束
            # 将matches中的不同分段的数据拿出来
            high_results = [m for m in matches if m.get("score", 0) >= 0.8]  # 0.8高分结果
            mid_results = [m for m in matches if 0.8 > m.get("score", 0) >= 0.6]  # 0.8高分结果

            # 规则A：有0.8以上的，就取0.8分
            if len(high_results) == 1:  # 规则A-1：高分恰好只有一个——没歧义，不用挑；上面两行推导式是筛高/中分区：逐个候选 m 看它的 score，≥0.8 进 high、0.6≤score<0.8 进 mid（链式比较 0.8 > score >= 0.6 等价于两个条件同时成立）；.get("score", 0) 是没分数时按 0 算，不会误入高分区；⚠mid 那行尾巴的原注释“0.8高分结果”是从上一行复制没改的笔误，以区间为准、它是中分不是高分
                confirmed_item_names.append(high_results[0].get("item_name"))  # 直接把这唯一高分的库内名认下来，装进确认名单（[0] 取列表第一项，这里列表正好只有它）
                continue  # 本项处理完，去下一项；不让它再掉进下面的中分规则重复处理
            if len(high_results) > 1:  # 规则A-2：高分有多个——名字都像，得再挑一个最准的
                picked = None  # 先备一个“挑中者”变量置 None，表示还没挑中；下面挑中了就换成那条候选 dict
                if extracted_name:  # 提取名非空才有得比对（空字符串和谁比都是假，直接跳到兜底）
                    for hr in high_results:  # 逐个过高分候选：hr 是其中一条 dict
                        if hr.get("item_name") == extracted_name:  # 库内名和提取名一字不差——这就是最准的那个（前面 extracted_name 特意 .strip() 过就是为了这行能比上）
                            picked = hr  # 记下这条当挑中者
                            break  # 找到了就停，不再往后过剩下的高分候选
                if not picked:  # 一圈下来没挑中（提取名为空、或没有一字不差的）：走兜底
                    picked = high_results[0]  # 拿高分里的第一条顶上：能进高分区的都 ≥0.8，第一条又是检索按分数排在最前的，用它兜底合理
                confirmed_item_names.append(picked.get("item_name"))  # 把挑中者的库内名（只取名字字符串、不要整条 dict）装进确认名单
                continue  # 同样：本项完事，去下一项，不掉进中分规则
            # 规则B：0.8分一下，0.6分以上
            if len(mid_results) > 0:  # 规则B：走到这里说明高分区是空的（有一个以上高分的两条路都已 continue 走掉）——只有中分候选时不敢认，只收集起来去问用户
                for mr in mid_results[:3]:  # 逐个过中分候选，但最多取前 3 个：[:3] 是切片取下标 0、1、2（取不到 3 个就有几个算几个）；候选太多拼进追问句里用户也看不过来
                    options.append(mr.get("item_name"))  # 把中分候选的库内名装进候选名单；注意不同提取名的中分候选都往同一个 options 里攒，最后是一锅烩给步骤7，步骤7 拼追问句时不再区分是哪个提取名的候选
        # 返回处理好的对齐结果
        return {  # 把两个名单打包成一个 dict 返回给 process；两条都可能是空列表（提取名全没查到时），步骤7 就靠这两个列表谁非空来三选一
            "confirmed_item_names": confirmed_item_names,  # 确认名单：步骤7 里它非空＝走分支1 直接放行检索
            "options": options,  # 候选名单：确认名单为空、它非空＝走分支2 拼一句话追问用户
        }

    # 更新state状态，确定输出结果（处理命中和options生成answer）
    def _step_7_check_confirmation(self, state: QueryGraphState, align_result: Dict, history: List[Dict]):  # 【定义】步骤7：本节点的裁决步——只看 align_result 的两个名单，三选一改写 state 的 item_names / answer 并 return state；它不调模型、不查向量库，唯一的外部动作是分支1 里回填 Mongo 旧消息的 item_names。路由下一步去哪，全看这步把 answer 写成什么：""＝放行检索，非空＝直达 g 把 answer 当回复给用户
        print("处理answer或者item_names")  # 【运行】标记打印：和上一版空壳里一模一样的一行，但这一版它后面跟着真逻辑了；单跑时看到这行，就知道进步骤7 了
        confirmed_item_names = align_result.get("confirmed_item_names")  # 取确认名单接进局部变量：用 .get() 取，步骤6 保证键一定有，取到的要么是非空列表（有命中）要么是空列表 []（没命中，if 判断时算“假”）
        options = align_result.get("options")  # 同理取候选名单：非空＝有中分候选，空列表＝没有

        # 1 有命中(confirmed)
        if confirmed_item_names:  # 分支1 的门：确认名单非空才进（空列表算假、跳过）——注意它排在 options 前面，也就是只要有任何一个名字被确认，哪怕另一个名字只有中分候选，options 也会被整个丢掉、不再追问（两个名单同时非空时分支1 赢，这是这步的优先级规则）
            ids_to_update = []  # 先备一个空列表当「待回填箱」：下面循环里挑出的旧消息 id 往里装，最后一次性批量更新
            for msg in history:  # 逐条过历史消息：msg 是一条消息的 dict。回填对象是“以前的对话”——用户可能前几轮就提过这个产品、当时没确认下来，那些旧消息的记录里 item_names 一直是空的，现在既然确认了，就顺手给它们补上，免得历史数据一直缺着
                if not msg.get("item_names"):  # 只挑还没标过商品名的：.get 取不到键、值是 None、值是空列表，三种都算“没标过”会进；已经有 item_names 的旧消息不重复动
                    msgid = msg.get("_id")  # 取这条消息在 Mongo 里的主键（下划线 id，是 Mongo 文档的固定主键名）；取不到返回 None
                    if msgid:  # id 得是真有值才装箱：None 或空值装进去，批量更新时会去更新一条不存在的记录
                        ids_to_update.append(msgid)  # 需要更新的会话消息的id列表
            if ids_to_update:  # 箱子非空才真调更新：一次都没有就跳过，不拿空列表去调函数（调了也是白跑一趟库）
                update_message_item_names(ids_to_update, confirmed_item_names)  # 批量回填：把这一串旧消息的 item_names 字段统一更新成确认名单；注意它在函数里是“更新 Mongo 记录”、和下面改 state 是两个地方，别混——一个改的是库里的历史，一个改的是内存里往下传的 state
            state["item_names"] = confirmed_item_names  # 把 state 的商品名正式敲定为确认名单：覆盖第9步写进去的 LLM 原始提取版——从这里起，下游 b/c 节点拿到的都是库内标准名，不是用户嘴里的叫法
            state["answer"] = ""  # 裁决的关键一行：answer 写成空字符串——不是不写、不是写 None，是明确给个空串；路由 _route_after_name_confirm 就靠 if state.get("answer") 判空/非空，空串算“假”→放行去并行检索。写错成一个空格都会被判成有内容、直接去 g 输出一个空回复，盯紧这行
            return state  # 分支1 交卷：把改好的 state 返回给 process；return 在这里也意味着函数到此结束、下面分支2/3 不会再跑（三个分支靠先后顺序+return 实现三选一，和步骤6 里 continue 的用法对照着看）

        # 2 有可能选项(options)
        if options:  # 分支2 的门：走到这里说明确认名单是空的（非空的话分支1 已经 return 了），再看候选名单非不非空——非空就进这里：有像的、但不敢认，要回去问用户一句
            state["item_names"] = []  # 先把商品名清空：没确认就是没确认，第9步写进去的原始提取名不能留着往下传，否则下游会拿没确认的名字当真的去检索；写空列表而不是删键，是让下游 .get / 直接取键都还能拿到一个“空名单”
            options_str = "、".join(options) if options else ""  # 把候选名单拼成一句里的一串：join 是用顿号把列表里的字符串连成一个长串（如 ["网桥A", "网桥B"] → "网桥A、网桥B"）；后半截 if options else "" 是三元写法，意思是 options 非空才 join、为空就给空串——但这行本来就在 if options 的门里、options 必非空，这个 else 其实走不到，是个防御性的冗余写法，不是 bug
            state["answer"] = f"您是要询问关于以下的产品信息吗:{options_str}"  # 把追问句写进 answer：f-string 里 {options_str} 换成刚拼好的候选串；注意“吗”后面是半角冒号 : 不是中文冒号（原代码就这么写的，照抄别改）。answer 一旦是非空字符串，路由就会直达 g 输出节点把这句当回复发给用户、本轮不再检索——用户回答“是哪个”会作为新一轮问题重新进 a 节点，靠 history 再走一遍提取确认
            return state  # 分支2 交卷：同理，return 后分支3 不再跑

        # 3 没有任何命中
        state["answer"] = "抱歉，未找到相关产品，请提供准确型号以便我为您查询。"  # 分支3（兜底）：能走到这里说明两个名单都是空的——提取名在库里一个像样的候选都没查到（或者 LLM 压根没提出名字）；answer 直接写死这句抱歉话，路由同样会把它经 g 发给用户，让用户报准确型号重来
        state["item_names"] = []  # 同分支2：商品名清空，没找到就老老实实给空名单
        return state  # 分支3 交卷：三个分支全都有 return，这步无论走哪条路都保证把一个 dict 交回 process——和上一版空壳返回 None 正好相反，这也是这一版能跑通的关键差别

    def _step_8_write_history(self, state, session_id: str, rewritten_query: str, message_id: str):  # 【定义】步骤8：收尾落库——把步骤7 的裁决结果写回 MongoDB 的对话记录；两个动作：有 answer 就新增一条 assistant 消息，再拿 message_id 更新本句那条用户消息。它没有 return（返回 None 也没人接），全靠写库的副作用干活；参数里没有 original_query，它要用时从 state 里取（见下面第二处）

        # 如有answer，插入一条ai消息message
        if state["answer"]:  # 门：answer 非空才进——也就是只有分支2（追问句）和分支3（抱歉句）会进，分支1 的 answer 是空串、跳过：确认命中时本轮根本没有要回复用户的话，自然不用存 assistant 消息，那句话要等 g 生成完答案才有。用 [] 直接取键：步骤7 三个分支都保证写了 answer，所以在本流程里取得到；但谁要是绕过步骤7 单独调 _step_8 喂一个没 answer 的 state，这行会 KeyError，它俩是配套的、不能拆开单用
            save_chat_message(  # 新增一条消息记录（这次调用没给 message_id 参数＝新增，不是更新，和下面那次对照看）；返回值是新记录 id，这里没人接——assistant 消息后面不需要再更新它，id 用完即弃
                session_id=session_id,  # 还是同一个会话：这条 assistant 消息和用户那句挂在同一个 session_id 下，下轮取历史时能一起取回来
                role="assistant",  # 角色写 assistant：和用户消息的 "user" 正好成对，步骤4 拼 history_text 时打出来的就是 “assistant: ……” 那一行
                text=state["answer"],  # 正文就是步骤7 写的那句追问/抱歉话，原样存
                rewritten_query="",  # assistant 消息没有“改写问题”这一说，给空串占位（函数的这个参数本来也有默认空串，这里是显式写明）
                item_names=state.get("item_names", [])  # 带上最终商品名：走到这里时它在分支2/3 里都是空列表，所以这条 assistant 记录的 item_names 实际存的是 []；用 .get 带默认是为了取不到键也不崩
            )

        # 更新用户消息，将新生成的内容更新的用户消息中
        save_chat_message(  # 第二次调用：同一个函数、靠最后一个参数 message_id 有没有值来区分新增/更新——这次给了，就是更新第4步刚存的那条用户记录，不会多出一条新消息
            session_id=session_id,  # 同一个会话（更新时主要靠 message_id 定位，这项更多是保持字段完整）
            role="user",  # 角色还是 user：更新的本来就是用户那条
            text=state["original_query"],  # 正文仍是用户原话：从 state 里取（_step_8 的参数表里没有 original_query 这个变量，只能走 state 取，这也是它把 state 整个接进来的原因之一）；内容和第4步存的那份相同，等于原样再写一遍
            rewritten_query=rewritten_query, # 更新重写后的问题  # 这才是这次更新真正补的东西之一：把步骤4 改写好的问题补进这条记录——第4步刚存时只存了原话、还没有改写结果，现在补全，这条用户记录才算完整
            item_names=state.get("item_names", []),  # 补的东西之二：步骤7 敲定的最终商品名（命中时是确认名单、没命中是空列表）
            message_id=message_id  # 定位键：第4步 save 返回的那个主键 id——save_chat_message 看到它有值就走更新分支、按它找到那条记录改字段。串起来看：第4步先占位拿 id → 步骤8 拿 id 回来补全，message_id 就是这条记录的“回执单号”
        )


if __name__ == "__main__":
    # 初始化图状态
    init_state = {  # 【运行第1步】手工组装假 state：只给两个键就够本节点开头用——session_id 让步骤1 不报错、取历史/存消息能对上 Mongo 里的会话，original_query 是要处理的问题本体；item_names / answer 这些键不用预给，节点自己会往里写
        "original_query": "那个，兄弟，这个网桥玩意怎么才能鼓捣亮了呀？",  # 测试问题只剩一个含糊的“网桥”（上一版那个还带“华为擎云B530”的句子被换掉了）：正好验最难的一条路——具体型号容易高分确认，这种口语叫法到底是落到分支1 确认、分支2 追问还是分支3 没找到，全看 kb_item_names 表里网桥相关的主体名和分数。单跑前先想清楚：这一跑是真调 LLM、真查 Milvus、真写 Mongo（session 123 里会多出记录），不是演习
        "session_id": "123"  # 前端传递
    }

    # 创建节点对象
    node_item_name_confirm = NodeItemNameConfirm()  # 【运行第2步】把节点对象建出来，走父类 NodeBase 的构造（父类没写 __init__，就是 object 的默认构造）
    # 执行节点的单元测试
    result = node_item_name_confirm(init_state)  # 【运行第3步】真正开跑：注意是 node(state) 走父类 __call__（它会打「开始啦 / 完成啦」日志、异常往上抛）再转 process，不是 .process(...) 直调；这一版步骤7 有 return 了，result 接到的会是一个正经 state dict（上一版这里接到的是 None）
    # 将返回的图状态进行json序列化
    json_state = json.dumps(result, ensure_ascii=False, indent=4)  # 【运行第4步】把 result 转成 JSON 文本：ensure_ascii=False 让中文原样显示而不是转义，indent=4 是缩进 4 格方便肉眼看；转好后接进 json_state——但下一行打印它的 logger.info 被注释着，所以这个 json_state 算出来后其实没被输出，单跑时你能看到的输出来自 process 里面的 print(align_result) 和 print(state)，别等这行
    # 输出
    # logger.info(json_state)
