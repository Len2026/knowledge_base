# ============================================================
# f 节点：NodeBGEEmbedding（混合向量化节点）
# 注释版（按 d、e 的注释方式写）：只加注释，不改任何一行原逻辑
#   【定义】= 只是把类/函数定义出来，还没有运行
#   【运行第几步】= process() 真跑起来时，这一行在第几步被执行
#
# 这个节点在整条链里的位置：e 之后、g 之前
#   e 给它：state["chunks"]，且每个 chunk 里已经被 e 步骤4 加上了 "item_name" 键
#   它干的事：把每个 chunk 拼成「item_name + 换行 + content」送进 BGE-M3，
#             分批生成稠密+稀疏向量，再回填到每个 chunk 里
#   它给后面留下的：state["chunks"] 换成一份新列表，每个 chunk 多了两个键：
#             "dense_vector"（1024 个浮点数的列表）和 "sparse_vector"（{词编号: 权重} 的字典）
#   注意：它只生成向量、不存数据库；把带向量的 chunks 存进 Milvus 是 g 的事
#   还有一个和 e 的关键区别：e 步骤4 是原地改 chunk 字典，所以不用回写 state；
#   f 这里是复制出新字典、装进新列表，原来的 chunks 没被动过，所以必须回写（见 process 第 3 步）
# ============================================================

import json  # 【定义】导入 json 模块；本文件只在最下面 __main__ 单测里用：把读到的 *_new_chunks.json 文本转回 Python 列表
from pathlib import Path
from typing import List, Dict

from processor.import_processor.base import BaseNode  # 【定义】所有节点的父类；提供 __call__（包装 process）、self.logger、self.config——不过本节点正文里这两样都没用上，步骤比 e 少、写法也更朴素
from processor.import_processor.state import ImportGraphState  # 【定义】整张图共用的 state 类型；只用作类型标注，运行时就是普通 dict
from utils.embedding_utils import generate_embeddings  # 【定义】项目封装好的向量化入口（内部走 BGE-M3）；和 e 步骤5 用的是同一个函数——区别是 e 只传 1 条文本（item_name 本身），f 传的是一批 chunk 文本


class NodeBGEEmbedding(BaseNode):
    # 【定义】f 节点类，继承 BaseNode；在图里写 node(state) 走的是父类 __call__ 再转 process
    # 但注意最下面 __main__ 单测里写的是 node.process(init_state)，直接调 process、绕过了 __call__（见 __main__ 的注释）
    """
    混合向量化节点：使用 BGE-M3 模型将文本转换为向量
    """

    name = "node_bge_embedding"  # 【定义】类属性：这个节点在图/任务映射里登记的名字

    def process(self, state: ImportGraphState):
        # 【定义】节点主入口：调度就 3 步——校验、向量化、回写 state，比 e 的 6 步短得多
        print("node_bge_embedding...向量化节点...")  # 【运行第1步】打印节点标记；单测时看到这行才说明 process 真被调到了

        # 1 参数校验
        chunks = self._step_1_validate_paths(state)  # 【运行第2步】跳去 _step_1 把 chunks 从 state 里取出并做两个检查，接住返回值；接住的还是 state 里那个原列表（没复制）

        # 2 向量化chunk数据
        output_data = self._step_2_generate_embeddings(chunks)  # 【运行第3步】跳去 _step_2 分批向量化；返回的 output_data 是一个新列表，长度和 chunks 一样、顺序也一样，每个元素是「原 chunk 的复制品 + 两个向量键」
        # 下面这一整段是被注释掉的调试备份：把带向量的 chunks 落盘成 *_new_new_chunks.json 方便肉眼检查
        # 名字里的 new_new 是接在 e 那个 *_new_chunks.json 后面的：d 落 *_chunks.json、e 阶段叫 *_new_chunks.json、f 阶段就成了 *_new_new_chunks.json，一代多一个 new
        # 不取消注释就一行都不会跑；真取消了才会用到上面导入的 Path 和这里的 md_path、file_title
        # path = Path(state.get("md_path")).parent / f'{state.get("file_title")}_new_new_chunks.json'
        # with open(path, "w", encoding="utf-8") as f:
        #     json.dump(
        #         output_data,
        #         f,
        #         ensure_ascii=False,
        #         indent=2,
        #     )

        # 3 更新state
        state["chunks"] = output_data  # 【运行第4步】把 state 里的 chunks 整个换成新列表;这行不能省——output_data 是新造的列表，不写回的话图里下一个节点（g）拿到的还是没向量的旧 chunks（和 e 步骤4 靠原地改字典生效正好相反）
        return state  # 【运行第5步】把换好 chunks 的 state 交回给图

    # 步骤1参数校验
    def _step_1_validate_paths(self, state: ImportGraphState):
        # 【定义】步骤1：取 chunks 并校验；函数名叫 validate_paths（校验路径），但函数体里一个路径都没查、只查了 chunks——名字是从别的节点模板沿用下来的，看代码时以函数体为准、别被名字带偏
        print("向量化节点,_step_1_validate_paths...")  # 【运行】进入步骤1的标记行
        chunks = state.get("chunks")  # 用 .get() 取：键不存在时返回 None 不报错，把报错留给下面自己的检查（和 e 步骤1 同款写法）

        if not chunks:  # None 或空列表 [] 都会进这里：没有切片就没有东西可向量化
            raise Exception(f"参数错误：{chunks}")  # 抛的是通用 Exception，不是 e 步骤1 用的 StateFieldError；f-string 把 chunks 的值嵌进报错信息里——为 None 时就显示「参数错误：None」，要是误传了别的大对象，这行报错会把整个值都打出来

        if not isinstance(chunks, list):  # 再查类型:有值但不是 list 也要拦下,否则步骤2 的 len() 和切片会按错误方式跑
            raise Exception("chunks参数类型错误")  # 同样是通用 Exception,信息只有一句固定文字
        return chunks  # 校验全过，把 chunks 返回给 process（返回的就是原列表本身,没有复制）

    # 步骤2生成向量数据
    def _step_2_generate_embeddings(self, chunks: List[Dict[str, str]]):
        # 【定义】步骤2：本节点的核心——分批把 chunk 文本送进 BGE-M3,再把向量回填进复制出的新字典
        # 参数标注 chunks: list[str, str] 和 e 步骤4 那处一样写得不规范（list 只该带一个元素类型），标注不参与运行；按实际数据它应该是 list[dict]
        print("向量化节点,_step_2_generate_embeddings...")  # 【运行】进入步骤2的标记行

        output_data = []  # 先备一个空列表当「出货箱」：处理完的 chunk 复制品逐个往里装，最后整个返回；原 chunks 列表不会被往里装、也不会被改
        batch_size = 5  # 一批处理几条：写死在代码里的 5，不是从配置读的（改批大小只能改这一行）；为什么分批：一次把全部 chunk 丢给模型，显存和单次调用压力都大，5 条一批稳妥
        for i in range(0, len(chunks), batch_size):  # 外层循环按批走：range(起点0, 终点=len(chunks), 步长5)，i 是每批的起始下标；以 hak180 的 7 个 chunk 为例，i 依次是 0、5——第一批下标 0~4 共 5 条，第二批下标 5~6 共 2 条.一共调 2 次模型
            five_ready_embed_texts = []  # 5条准备向量化的数据：本批的「待向量化文本」列表，每批进来都重新建一个空的；变量名里的 five 是按 batch_size=5 起的，第二批只有 2 条时它也还是这个名字，别被 five 误导
            five_texts = chunks[i:i + batch_size]  # 用切片从 chunks 里切出本批的 chunk 字典：[i : i+5]，切到末尾不够 5 条也不报错、有几条算几条（第二批就是 2 条）；注意切出来的是新列表，但里面的 chunk 字典还是原来那些对象
            for five_text in five_texts:  # 内层循环：逐个把本批的 chunk 字典拼成一条待向量化文本；five_text 是当前这一个 chunk 字典
                item_name = five_text["item_name"]  # 取主体名：用的是 [] 直接取键，不是 .get()——chunk 里没有 item_name 键时这里直接 KeyError 报错。这就是 e→f 的硬衔接：f 必须接在 e 后面跑（或者喂 e 阶段产出的 *_new_chunks.json），要是喂 d 的 *_chunks.json（没有 item_name 键），会在第一个 chunk 这里就断
                content = five_text["content"]  # 取正文，同样是 [] 直接取键，没有 content 键同样 KeyError
                five_ready_embed_text = f"{item_name}\n{content}" if item_name else content  # 拼本条真正送去向量化的文本：一行条件表达式——item_name 非空时用左边的 f-string 值（主体名 + 换行 \n + 正文，每个 chunk 都顶着同一个主体名当头），为空时用右边的 content 本身；注意这里拼的是「主体名+正文」，chunk 自己的 title 并没有被拼进去，f 全程不用 title
                five_ready_embed_texts.append(five_ready_embed_text)  # 把拼好的文本追加进本批的待向量化列表，顺序和 five_texts 的顺序保持一致——这个顺序很重要，下一步回填靠下标对位
            # 向量化(content)
            embeddings = generate_embeddings(five_ready_embed_texts)  # 真正调模型：把本批文本列表（5 条或 2 条）一次送进 BGE-M3；返回的 embeddings 是个 dict，"dense" 和 "sparse" 两个键各是一个列表，长度 = 本批条数，第 j 个正好对应本批第 j 条文本（这一步会加载/调用本地模型，是本节点最慢的一步）
            print(f"embeddings:{embeddings}")  # 调试打印：把整个返回 dict 打出来——里面是每条 1024 个浮点数加一本稀疏字典，一批就是一大屏，单测时刷屏是正常现象，不是报错
            # 结果回填
            for j, doc in enumerate(five_texts):  # 再遍历本批的 chunk 字典：j 是批内序号（从 0 开始），doc 是当前 chunk 字典；j 就是靠它去 embeddings 的两个列表里取本条的向量——文本、chunk、向量三者靠同一个下标 j 对位,所以前面两个列表的顺序不能乱
                item = doc.copy()  # 先复制一份当前 chunk 字典当新条目：复制品改起来不伤原件，原 chunks 里的字典不会被加上向量键（浅复制：值是字符串等不可变对象时没区别，这里的 chunk 值基本都是字符串/数字，放心用）
                dense = embeddings["dense"][j]  # 取本条的稠密向量：第 j 个，一个长度 1024 的浮点数列表
                item["dense_vector"] = dense  # 把稠密向量装进复制品，键名 dense_vector 要和 e 步骤6 建表、g 入库时用的字段名对齐,写错一个字后面就找不到
                sparse = embeddings["sparse"][j]  # 取本条的稀疏向量：第 j 个，一个 {词编号: 权重} 的字典
                item["sparse_vector"] = sparse  # 同样装进复制品，键名 sparse_vector
                output_data.append(item)  # 把装好向量的复制品追加进出货箱;因为外层按批、内层按顺序 append，出货箱里的顺序和原 chunks 完全一致

        return output_data  # 全部批次处理完，把新列表返回给 process，process 第 3 步再把它写回 state["chunks"]


if __name__ == "__main__":
    # 【定义】单节点测试入口：只有直接运行这个文件时才进这一段，被图 import 调用时不会跑（和 b、c、d、e 同款套路）
    # 它的作用：不跑整张图，单独验 f——喂它 e 阶段的 *_new_chunks.json，看每个 chunk 能不能带上两个向量键
    chunks_url = r"E:\output\hak180产品安全手册\hak180产品安全手册_new_chunks.json"  # 【运行第1步】输入文件路径先存进变量：注意是 *_new_chunks.json（e 阶段的产物、每个 chunk 带 item_name），不是 d 的 *_chunks.json——喂错成 d 那个文件，步骤2 第一行取 item_name 就 KeyError
    with open(chunks_url, "r", encoding="utf-8") as f:  # 【运行第2步】打开这个文件："r" 只读，encoding="utf-8" 防中文乱码；with 段结束自动关文件；这里的 f 是文件对象变量，和节点类没关系、只是同名
        chunks_content = f.read()  # 把文件内容一次性全读进来，此时只是一个 JSON 格式的字符串，还不是 Python 列表

    init_state = {  # 【运行第3步】手工组装一个假 state，假装是 e 跑完交过来的
        "chunks": json.loads(chunks_content),  # json.loads 把 JSON 字符串转回 Python 对象：装着 chunk 字典的列表，每个字典里应已有 item_name
        "md_path": r"E:\output\hak180产品安全手册\hak180产品安全手册_new.md",  # f 的正文逻辑其实用不到 md_path，只有 process 里那段被注释掉的备份代码会用它拼落盘路径，放它是和真实 state 的长相对齐
        "file_title": "hak180产品安全手册"  # 同理，f 的正文也不读 file_title（步骤1 只查 chunks），放它只为对齐真实 state、兼给那段注释掉的备份代码备用
    }
    node = NodeBGEEmbedding()  # 【运行第4步】把节点对象建出来，走父类 BaseNode 的 __init__ 准备好 config 等
    response = node.process(init_state)  # 【运行第5步】真正开跑：注意这里是直接调 .process()，不是 e 单测里那种 node(init_state)——绕过了父类 __call__，所以这次控制台不会出现 e 那次有过的 base.py「--- 开始 --- / --- 完成 ---」两行日志，但 process 内部的活一分不少；返回的 state 接到 response 里，这里没 print 它，想看结果就看那段被注释的备份落盘、或自己加一行 print(response)
