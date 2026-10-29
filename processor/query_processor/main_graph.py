# ============================================================
# 查询图 main_graph.py
#
# 这个文件本身不做任何检索、向量化、生成，只是把 a–g 七个节点
#   “连成一张图”——哪个节点先跑、跑完往哪走、哪几路并行、哪几路汇合，全在这里定。
#   真正干活的逻辑都在 node/ 下七个节点文件里；这里只负责"接线"
#   入口在 web/api/query_service.py 的 run_query_graph：KBQueryWorkflow() 建图，
#   再 workflow.run(init_state, stream=is_stream) 开跑
#
# 图的两条路（由 _route_after_name_confirm 按 state["answer"] 分流）：
#   路 1（a 没确认到商品名）：a → g（短路直达，g 的 _step_1 看到 answer 已有内容就直接输出）
#   路 2（a 确认通过）：a → b / c / d 三路并行 → 都汇到 e → f → g → END
#
# 2026-10-28 修过的三处（对比老师仓 b177199，错全在这里）：
#   ① _setup_routes 里 add_conditional_edges 第二参原来写成 self._route_after_name_confirm()，
#      多了一对括号——加括号就是“现在立刻调它”，没传 state 就报 missing 'state'；
#      不加括号是“把函数本身交给 LangGraph”，由它在 a 跑完、拿到 state 后再调。已改成不带括号。
#   ② 原来写 node_rrf → node_rank → node_answer_output，但图里登记的节点叫 node_rerank，
#      根本没有 node_rank，编译时报 ValueError: Found edge starting at unknown node 'node_rank'；
#      两处都已改成 node_rerank。
#   ③ 方法和属性同名 _compile_app：__init__ 里 self._compile_app = None 这个实例属性会盖住
#      类里同名的 def _compile_app 方法，run() 里 self._compile_app() 就等于调 None；
#      已按老师拆开名字——属性仍叫 _compile_app，方法改回 def _compile，run() 里调 self._compile()。
# ============================================================

from langgraph.constants import END  # 【定义】END 是 LangGraph 内置的“终点”标记：边连到 END 就表示图在这里结束，后面没有下一个节点了
from langgraph.graph import StateGraph  # 【定义】建图用的类：先 StateGraph(状态类型) 声明一张空图，再 add_node / add_edge 往里填节点和边，最后 .compile() 编译成能跑的 app

from processor.query_processor.node.a_node_item_name_confirm import NodeItemNameConfirm  # 【定义】a 节点类：商品名确认，图入口；注意目录是单数 node（老师仓是复数 nodes），import 路径要跟你自己的目录名对上
from processor.query_processor.node.b_node_search_embedding import NodeSearchEmbedding  # 【定义】b 节点类：普通向量检索
from processor.query_processor.node.c_node_search_embedding_hyde import NodeSearchEmbeddingHyde  # 【定义】c 节点类：HyDE 假设答案检索
from processor.query_processor.node.d_node_web_search_mcp import NodeWebSearchMcp  # 【定义】d 节点类：联网搜索（走百炼 MCP）
from processor.query_processor.node.e_node_rrf import NodeRrf  # 【定义】e 节点类：RRF 融合，把 b、c 两路结果融成一份
from processor.query_processor.node.f_node_rerank import NodeRerank  # 【定义】f 节点类：重排，用 Cross-Encoder 给文档打分再截取
from processor.query_processor.node.g_node_answer_output import NodeAnswerOutput  # 【定义】g 节点类：答案输出，调 LLM 生成答案、提图片、写历史
from processor.query_processor.state import QueryGraphState  # 【定义】全图共用的 state 类型（TypedDict，在 state.py 里）：七个节点读写的都是这个 dict 的键，节点返回的 dict 会被 LangGraph 合并进 state


class KBQueryWorkflow:  # 【定义】查询工作流类：只做三件事——建图、连线、开跑；不含任何一个节点的业务逻辑
    def __init__(self):  # 【定义】构造方法：query_service 里 KBQueryWorkflow() 一调就跑完它；注意它只“搭好图”，不编译、也不跑任何节点
        print("KBQueryWorkflow,init...")  # 【运行第 1 步】打一行标记，日志里看到它就说明开始建图了
        # 声明图
        self.workflow = StateGraph(QueryGraphState)  # 【运行第 2 步】声明一张空图，并告诉它：流转的 state 是 QueryGraphState 这个类型

        # 声明节点
        self.__init_nodes()  # 【运行第 3 步】去建七个节点对象；双下划线开头的方法名会被改编成 _KBQueryWorkflow__init_nodes，定义和调用都在同一个类里所以对得上，能跑

        # 注册节点
        self._regist_nodes()  # 【运行第 4 步】把七个节点对象登记进图里，登记时给的名字就是下面连线用的节点 ID

        # 注册边
        self._setup_routes()  # 【运行第 5 步】连线：定入口、定条件边、定普通边；三处 bug 里有两处都在这一步里

        # 编译图
        self._compile_app=None  # 【运行第 6 步】先把“编译好的 app”占个位，记成 None 表示还没编译；编译是懒加载的，第一次调 run() 时才真编译（见 _compile）；注意它是个属性，名字 _compile_app，和下面方法 _compile 不一样，分开才不会互相盖住

    def run(self,initial_state: QueryGraphState,stream:bool=False)->QueryGraphState:  # 【定义】开跑的入口：query_service 调的就是它；initial_state 是初始 state（至少带 session_id / original_query / is_stream），stream=True 走流式、False 走一次性返回
        print("KBQueryWorkflow,run...")  # 【运行第 1 步】打标记；日志里“KBQueryWorkflow,run...”出现就说明构造已过、开始跑了
        if not self._compile_app:  # 【运行第 2 步】判一下编译好的 app 在不在：None 就是还没编译过
            self._compile()  # 【运行第 3 步】没编译过就去编译；方法名是 _compile（不是 _compile_app），调的是类里的方法
        if stream:  # 【运行第 4 步】看是不是流式：query_service 里 is_stream=True 时走这里
            return self._compile_app.stream(initial_state)  # 流式：返回一个迭代器，每跑完一个节点就吐出一个事件 dict；query_service 用 for 循环一个一个接
        else:
            return self._compile_app.invoke(initial_state)  # 一次性：等整张图跑完才返回最终的 state dict

    def __init_nodes(self):  # 【定义】建节点的方法：把七个节点类各建一个对象，存在 self.××× 上；这里只建对象，不跑任何逻辑
        print("查询模块，初始化节点")  # 【运行第 1 步】打标记
        self.node_item_confirm = NodeItemNameConfirm()  # 【运行第 2 步】建 a 节点；属性名 node_item_confirm 和下面登记的图节点 ID 是一套，但注意 a 节点自己的 .name 是 "node_item_name_confirm"，名字对不上只影响日志里打的名字，不影响连线
        self.node_search_embedding = NodeSearchEmbedding()  # 【运行第 3 步】建 b 节点：普通向量检索
        self.node_search_embedding_hyde = NodeSearchEmbeddingHyde()  # 【运行第 4 步】建 c 节点：HyDE 检索
        self.node_web_search_mcp = NodeWebSearchMcp()  # 【运行第 5 步】建 d 节点：联网搜索
        self.node_rrf = NodeRrf()  # 【运行第 6 步】建 e 节点：RRF 融合
        self.node_rerank = NodeRerank()  # 【运行第 7 步】建 f 节点：重排；注意登记名是 node_rerank，下面连线也要写 node_rerank，写成 node_rank 就会在编译时报错（修过的第 2 处）
        self.node_answer_output = NodeAnswerOutput()  # 【运行第 8 步】建 g 节点：答案输出

    def _regist_nodes(self):  # 【定义】登记节点：add_node("图节点 ID", 节点对象)；双引号里的字符串就是这张图里这个节点的身份证，下面所有边都靠这个字符串认节点，拼错一个字母就连不上
        self.workflow.add_node("node_item_confirm",self.node_item_confirm)  # 【运行第 1 步】登记 a：图节点 ID 叫 node_item_confirm
        self.workflow.add_node("node_search_embedding", self.node_search_embedding)  # 【运行第 2 步】登记 b
        self.workflow.add_node("node_search_embedding_hyde", self.node_search_embedding_hyde)  # 【运行第 3 步】登记 c
        self.workflow.add_node("node_web_search_mcp", self.node_web_search_mcp)  # 【运行第 4 步】登记 d
        self.workflow.add_node("node_rrf", self.node_rrf)  # 【运行第 5 步】登记 e
        self.workflow.add_node("node_rerank", self.node_rerank)  # 【运行第 6 步】登记 f：ID 是 node_rerank——下面那两条边原来写成 node_rank，就是因为图里没有 node_rank 这个 ID，编译直接报错
        self.workflow.add_node("node_answer_output", self.node_answer_output)  # 【运行第 7 步】登记 g

    def _setup_routes(self):  # 【定义】连线：定入口、定条件边、定普通边；边定的是“跑完这个节点后去哪”，不跑任何节点逻辑
        self.workflow.set_entry_point("node_item_confirm")  # 【运行第 1 步】定入口：图从 a 节点开始跑
        # 条件边
        self.workflow.add_conditional_edges("node_item_confirm",  # 【运行第 2 步】给 a 加条件边：第一个参数是“从哪个节点出发”（a），第二个是“路由函数”，第三个是“路由返回值 → 目标节点”的对照表
                                            self._route_after_name_confirm,  # 路由函数本身，不带括号——带括号就是现在立刻调它（还没 state 会报错）；不带括号是把函数交给 LangGraph，由它在 a 跑完、拿到 state 后再调（修过的第 1 处）
                                            {  # 对照表：路由函数返回什么字符串，就跳到哪个节点；返回列表时，列表里每个名字都要在表里找得到
                                                "node_search_embedding":"node_search_embedding",  # 路由返回这个名字 → 去 b
                                                "node_search_embedding_hyde":"node_search_embedding_hyde",  # 路由返回这个名字 → 去 c
                                                "node_web_search_mcp":"node_web_search_mcp",  # 路由返回这个名字 → 去 d
                                                "node_answer_output":"node_answer_output"  # 路由返回这个名字 → 去 g（短路直达）
                                            })
        self.workflow.add_edge("node_search_embedding","node_rrf")  # 【运行第 3 步】b 跑完 → e；三路并行汇合的第一条
        self.workflow.add_edge("node_search_embedding_hyde","node_rrf")  # 【运行第 4 步】c 跑完 → e
        self.workflow.add_edge("node_web_search_mcp","node_rrf")  # 【运行第 5 步】d 跑完 → e；三路都汇到 e 才往下走
        self.workflow.add_edge("node_rrf","node_rerank")  # 【运行第 6 步】e 跑完 → f；原来这里写的是 node_rank，图里没这个节点，编译报错，已改成 node_rerank（修过的第 2 处）
        self.workflow.add_edge("node_rerank","node_answer_output")  # 【运行第 7 步】f 跑完 → g；原来这里也写着 node_rank，同样已改成 node_rerank
        self.workflow.add_edge("node_answer_output",END)  # 【运行第 8 步】g 跑完 → END，整张图结束


    def _route_after_name_confirm(self,state:QueryGraphState):  # 【定义】路由函数：只读 state、只返回下一个节点的名字，不改 state（LangGraph 会丢弃路由里对 state 的改动，所以计数器之类的东西不能写在这里）
        print("查询工作流条件路由,route_after_name_confirm...")  # 打标记；日志里这行一出现，就说明 a 跑完了、正在决定往哪走
        if state.get("answer"):  # 看 a 留下的 answer：非空 = a 写了追问句或抱歉句（没确认到商品名）
            return "node_answer_output"  # 有内容 → 直达 g，让 g 把这句话直接输出给用户，不走检索
        else:  # answer 是空串 = a 确认到了商品名，放行检索
            return ["node_search_embedding","node_search_embedding_hyde","node_web_search_mcp"]  # 返回一个列表 = 三路并行：b、c、d 同时跑，跑完都汇到 e

    def _compile(self):  # 【定义】编译方法：把搭好的图编译成能跑的 app；名字是 _compile，和属性 _compile_app 不一样——原来方法也叫 _compile_app 时，__init__ 里那个 None 属性会把它盖住，run() 里一调就报 ‘NoneType’ object is not callable（修过的第 3 处）
        print("编译查询工作流的图...")  # 打标记
        if not self._compile_app:  # 判一下：None 就是还没编译过
            self._compile_app = self.workflow.compile()  # 还没编译就编译一次，编译好的 app 存在属性里，下次直接用
        return self._compile_app  # 注意 return 在 if 外面：不管这次编没编译，都把 app 返回来；原来它缩进在 if 里面时，第二次调这个方法会返回 None

if __name__ == "__main__":  # 【定义】只有直接跑这个文件时才执行下面这几行；被 query_service import 时不执行
    # 调用图
    workflow = KBQueryWorkflow()  # 【运行第 1 步】建图：走 __init__，搭好节点和线（不编译）
    response = workflow.run({"original_query": "哥们儿，华为擎云B530计算机这个东东咋鼓捣上啊？", "session_id": "123"},  # 【运行第 2 步】开跑：初始 state 只给两个键就够了——original_query 是用户原话，session_id 是会话号；stream=True 走流式
                            stream=True)  # stream=True：走流式，返回一个迭代器
    # print("response")  # 注释掉的调试打印
    for res in response:  # 【运行第 3 步】流式返回的是迭代器，每跑完一个节点就吐一个事件 dict，这里一个一个接
        print(f"流式输出:{res}")  # 把每个节点的输出事件打出来看

    # 画图
    # print(workflow.compile().get_graph().draw_ascii())  # 注释掉的画图：注意这行照抄是跑不起来的——workflow 是 KBQueryWorkflow 对象，它没有 .compile() 方法；真想画图要调 workflow._compile_app.get_graph().draw_ascii()，而且要在 run() 之后（那时 _compile_app 才不是 None）
