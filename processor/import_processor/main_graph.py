from langgraph.graph import StateGraph
from langgraph.constants import END

from processor.import_processor.nodes.a_node_entry import NodeEntry
from processor.import_processor.nodes.b_node_pdf_to_md import NodePDFToMD
from processor.import_processor.nodes.c_node_md_img import NodeMDImg
from processor.import_processor.nodes.d_node_document_split import NodeDocumentSplit
from processor.import_processor.nodes.e_node_item_name_recognition import NodeItemNameRecognition
from processor.import_processor.nodes.f_node_bge_embedding import NodeBGEEmbedding
from processor.import_processor.nodes.g_node_import_milvus import NodeImportMilvus
from processor.import_processor.state import ImportGraphState


#定义主图，知识库导入工作流
class KBImportWorkflow:
    #定义init方法传入参数，参数名config
    def __init__(self,config=None):
        # 定义一个实例，里边什么都没写，也没有图编译，只是起了个名字
        self._compiled_graph = None

    #定义一个方法，用来启动这个图的,实例对象作为参数，state: ImportGraphState图的全局数据
    def run(self,state: ImportGraphState,stream:bool = False):
        """运行图，stream非流式输出"""
        print(f"运行图...输出方式:{stream}...")
        if stream:

            return self.graph.stream(state, stream_mode="updates")

            # TODO web/api/import_service.py:103-105
            #"""流式模式：返回迭代器，外部for循环读取每一步输出"""
            #return self.graph.stream(state,stream_mode="values")
            #
            # .graph调用的是属性实际运行的是方法,.stream调用langgraph的stream方法
            # values,返回图的全量数据,每一个执行后,流式输出完整的状态
            # stream():LangGraph 编译图自带的实例方法,不是 Python 内置函数
            # 调用:编译后的图对象.stream(状态, stream_mode="values")
            # stream()作用,"values"、"updates"、"custom"、"messages"、"debug"
            # 作用:流式迭代输出图每一步执行后的状态，返回生成器
            # stream_mode="values":每跑完一个节点，就把当前完整 state 状态返回出来。
            # 适合前端实时输出、打字机效果（问答一句一句往外蹦文字）。
        else:
            #"""非流式：同步执行整张图，全部跑完，一次性返回最终状态,返回state字典"""
            return self.graph.invoke(state)
            """完整跑完整个图所有节点，等全部执行结束之后，一次性返回最终的 state"""

    @property
    def graph(self):
        """伪装成属性的方法，计算属性"""
        print("计算属性graph...")
        if self._compiled_graph is None:
            #"""创建graph，设置节点、边，编译graph，返回编译好的结果"""
            self._compiled_graph = self.build_graph()

        return self._compiled_graph

    @staticmethod
    #定义路由方法，路由方法为工具不依赖类也可以不依赖实例，所以写成静态方法
    def route_after_entry(state:ImportGraphState):# ->Literal["b_node_pdf_to_md","c_node_md_img",END]
        print("入口节点的路由")
        #"""路由：决定去b或c或END"""
        if state.get("is_md_read_enabled"):
            return "c_node_md_img"
        elif state.get("is_pdf_read_enabled"):
            return "b_node_pdf_to_md"
        else:
            return END
    # @classmethod
    def build_graph(self):
        """实例方法，加@classmethod为类方法"""
        print("创建图...")

        #注册节点
        graph = StateGraph(ImportGraphState)#图中的全局状态类型ImportGraphState
        graph.add_node("a_node_entry",NodeEntry())#NodeEntry()创建类实例，类实例当做节点方法使用，调用类实例自动启动call方法
        #"""graph.add_state(别名,具体实现)"""
        graph.add_node("b_node_pdf_to_md", NodePDFToMD())
        graph.add_node("c_node_md_img", NodeMDImg())
        graph.add_node("d_node_document_split", NodeDocumentSplit())
        graph.add_node("e_node_item_name_recognition", NodeItemNameRecognition())
        graph.add_node("f_node_bge_embedding", NodeBGEEmbedding())
        graph.add_node("g_node_import_milvus", NodeImportMilvus())

        #设置边
        #graph.add_edge(START,"a_node_entry")
        graph.set_entry_point("a_node_entry",)
        #graph.add_conditional_edges路由边，self.方法别名
        graph.add_conditional_edges("a_node_entry",
                                    self.route_after_entry,
                                    {"b_node_pdf_to_md":"b_node_pdf_to_md","c_node_md_img":"c_node_md_img",
                                     END:END})
        #"""a节点执行结束后，调路由方法，根据路由方法的执行结果来选择去b或c或END"""
        graph.add_edge("b_node_pdf_to_md", "c_node_md_img")
        graph.add_edge("c_node_md_img", "d_node_document_split")
        graph.add_edge("d_node_document_split", "e_node_item_name_recognition")
        graph.add_edge("e_node_item_name_recognition", "f_node_bge_embedding")
        graph.add_edge("f_node_bge_embedding", "g_node_import_milvus")


        graph_compile = graph.compile()
        return graph_compile


if __name__ == "__main__":
    """初始化state"""
    import_state = {"import_file_path":r"E:\掌柜智库课件0820\2.资料\04-设备手册汇总\doc\hak180产品安全手册.pdf"}
    import_graph = KBImportWorkflow()

    #流式输出，返回生成器，需要循环迭代生成器拿结果
    response = import_graph.run(import_state, stream=True)
    print(response)
    for item in response:
        print(f"结果是:{item}")

    #非流式输出
    # response = import_graph.run(import_state, stream=False)
    # print(response)