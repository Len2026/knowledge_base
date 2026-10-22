# ============================================================
# g 节点：NodeImportMilvus（导入向量库节点 / 数据持久化）
# 注释版（按 d、e、f 的注释方式写）：只加注释，不改任何一行原逻辑
#   【定义】= 只是把类/函数定义出来，还没有运行
#   【运行第几步】= process() 真跑起来时，这一行在第几步被执行
#
# 这个节点在整条链里的位置：f 之后，是导入链 a→g 的最后一个节点
#   f 给它：state["chunks"]，每个 chunk 已带 "dense_vector" / "sparse_vector" 两个向量键
#           （再往前数：title / content / parent_title / file_title 是 d 写的、item_name 是 e 步骤4 加的）
#   它干的事：把 chunks 批量存进 Milvus 的 chunks 集合——集合不存在就先照 schema 建好（含索引），
#             插入前先按 file_title 把这篇文档的旧 chunk 全删掉（幂等，重复导入不堆两份），
#             插入后再把 Milvus 自动生成的主键 id 回填给每个 chunk，键名 "chunk_id"
#   它给后面留下的：state["chunks"] 每个 chunk 多一个 "chunk_id"（字符串）；数据本体已落库，
#             导入链到此结束，之后就是查询端按向量找 chunk 的事了
#   和 e 步骤6 的分工区别：e 建的是 item_name 集合（一篇文档只存 1 条：主体名 + 它的向量），
#             g 建的是 chunks 集合（一个 chunk 存 1 条）；e 删旧数据按 item_name，g 按 file_title
# ============================================================

import json  # 【定义】只在最下面 __main__ 单测里用：把读到的 *_new_new_chunks.json 文本转回 Python 列表

from pymilvus import DataType, MilvusException  # 【定义】DataType 是建表声明字段类型时用的枚举（INT64 / VARCHAR / FLOAT_VECTOR 这些）；MilvusException 是步骤3 清理失败时包装重抛的异常类型

from config.milvus_config import milvus_config  # 【定义】Milvus 配置对象：chunks 集合的名字从这里读（milvus_config.chunks_collection），代码里不写死，以本地 .env 的值为准
from processor.import_processor.base import BaseNode  # 【定义】所有节点的父类，提供 __call__（包装 process）；本节点 __main__ 里用的正是 node(state) 走 __call__ 的写法（和 f 的 .process 直调不同，见 __main__ 注释）
from processor.import_processor.state import ImportGraphState  # 【定义】整张图共用的 state 类型；只用作类型标注，运行时就是普通 dict
from utils.milvus_utils import get_milvus_client, escape_milvus_string  # 【定义】get_milvus_client 和 e 步骤6 用的是同一个单例入口；escape_milvus_string 也是 e 步骤6 同款转义工具——拼 delete 过滤条件前先把字符串里的引号等转义掉，防它打断过滤表达式


class NodeImportMilvus(BaseNode):
    # 【定义】g 节点类，继承 BaseNode
    """
    导入向量库节点：数据持久化
    """

    name = "node_import_milvus"  # 【定义】类属性：这个节点在图/任务映射里登记的名字

    def process(self, state: ImportGraphState):
        # 【定义】节点主入口：调度 5 步——校验并量维度、准备集合、幂等清理、批量插入并回填 id、更新 state
        print("node_import_milvus...导入milvus节点...")  # 【运行第1步】打印节点标记
        # 1 参数校验
        chunks_json_data, vector_dimension = self._step_1_check_input(state)  # 【运行第2步】跳去 _step_1，它一次返回两样东西，这里用逗号拆开接住：chunks 本体（变量名 chunks_json_data 点明这批数据是从 JSON 来的）和从第一条 chunk 量出的向量维度；接住的还是 state 里那个原列表（没复制）
        print(vector_dimension)  # 【运行第3步】调试打印：把维度打出来，hak180 应该是 1024，肉眼核对用
        # 2 集合准备
        milvus_client = self._step_2_prepare_collection(vector_dimension)  # 【运行第4步】跳去 _step_2：拿到 Milvus 客户端，并保证 chunks 集合已经存在（没有就建）；集合名在步骤2 内部从配置读，没往下传，后面步骤3、4 要用时各自再从 milvus_config 取

        # 3 幂等清理
        self._step_3_clean_old_data(milvus_client, chunks_json_data)  # 【运行第5步】跳去 _step_3：先把这篇文档上次导入的旧 chunk 删干净（按 file_title），这样重复跑导入不会在库里堆出两份；这步不需要返回值

        # 4 批量插入（回填）
        updated_chunks = self._step_4_insert_data(milvus_client, chunks_json_data)  # 【运行第6步】跳去 _step_4：批量插入，再把 Milvus 发的主键 id 回填进每个 chunk（键名 chunk_id），返回回填后的列表

        # 5 状态更新
        state["chunks"] = updated_chunks  # 【运行第7步】把 state 里的 chunks 换成回填后的列表——其实 _step_4 的回填是直接改原列表里的字典（同一个列表对象），写不写这行 state 里都是带 chunk_id 的那份；这行更多是形式上把交接写完整，和 f 那种「新列表、必须回写」不同、和 e 步骤4 靠原地改生效倒是一路

        return state  # 【运行第8步】把 state 交回给图；导入链到此走完

    # 步骤1参数处理
    def _step_1_check_input(self, state):
        # 【定义】步骤1：取出 chunks 做两个检查，并顺手量出向量维度
        # 注意这步没有自己的 print 标记行，进没进从 process 里那行维度打印能不能出现来判断
        chunks = state["chunks"]  # 用 [] 直接取键：state 里没有 chunks 键时这里直接 KeyError——和 e/f 步骤1 先 .get() 再自己报错的写法不同，g 是链尾、上游保证有 chunks，它就写得更省事
        if not chunks:  # None 或空列表 [] 都会进这里
            raise Exception("chunks is None")  # 抛通用 Exception（和 f 同款风格，不是 e 的 StateFieldError）；信息写的是 is None，但空列表进来打的也是这句，别被字面误导
        if not isinstance(chunks, list):  # 再查类型：有值但不是 list 也拦下
            raise Exception("chunks is not a list")  # 同样是通用 Exception、一句固定英文信息
        vector_dimension = len(chunks[0]["dense_vector"])  # 量维度：取第一条 chunk 的稠密向量、数它的长度——维度不读任何配置（.env 里就算写了别的数也影响不到这里），直接以真实数据为准，这就是步骤2 建表时 dense_vector 的 dim 来源；只量第一条，默认全体同维（同一个模型出来的，成立）；若第一条 chunk 没有 dense_vector 键（比如 f 没跑就直接喂 g），这里 KeyError——这是 f→g 的硬衔接，和 e→f 断在 item_name 是同一种断法
        return chunks, vector_dimension  # 一次返回两样：chunks 本体 + 维度，process 那边用逗号拆开接

    # 步骤2集合准备
    def _step_2_prepare_collection(self, vector_dimension):
        # 【定义】步骤2：拿到客户端，并保证 chunks 集合存在（不存在才建）
        milvus_client = get_milvus_client()  # 取 Milvus 客户端（项目封装的单例，和 e 步骤6 同一个入口）
        chunks_collection = milvus_config.chunks_collection  # 集合名从配置读：本地 .env 里配的是什么就是什么，代码里看不到具体名字

        if not milvus_client.has_collection(chunks_collection):  # 先问一句集合在不在：第一次跑 g 时不在，走下面建表；以后每次跑都在，整步跳过——建表是一次性的事
            self._create_chunks_collection(milvus_client, chunks_collection, vector_dimension)  # 跳去建表方法：把客户端、集合名、步骤1 量出的维度一起递过去

        return milvus_client  # 只把客户端返回给 process；集合名没顺手带回来，步骤3、4 用时各自再读 milvus_config

    # 步骤2方法1创建集合
    def _create_chunks_collection(self, milvus_client, chunks_collection, vector_dimension):
        # 【定义】步骤2 的建表方法：只有集合不存在时才会被调到；分两半——先声明字段（schema），再声明索引
        # 声明字段
        schema = milvus_client.create_schema()  # 先建一个空 schema 壳，再往里逐个 add_field（和 e 步骤6 建 item_name 表同款的 pymilvus 新 API 写法）
        schema.add_field(field_name="chunk_id", datatype=DataType.INT64, is_primary=True, auto_id=True)  # 主键：INT64、Milvus 自动发号（auto_id），插入时不用自己给值，步骤4 回填的 ids 就是它发出来的号；名字叫 chunk_id，和 e 那张表的 pk 不同，各表各的主键名
        schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=65535)  # 切片内容：正文，正文最长可能几千字，长度直接给到 65535 这个大量级，hak180 最长一块一千多字绰绰有余
        schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=100)  # 切片标题：上限 100 字符，hak180 的标题都短；以后碰到超长标题的文档，插入时会在这一列报错，第一个要查的就是它
        schema.add_field(field_name="parent_title", datatype=DataType.VARCHAR, max_length=100)  # 父标题：同样上限 100 字符
        schema.add_field(field_name="part", datatype=DataType.INT8)  # 分片编号：长切出来的子块才有编号（1、2、3…）；hak180 没有长切、chunk 里根本没有 part 键，步骤4 会给补 0 再插
        schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=100)  # 源文件标题：步骤3 删旧数据就是按它删的，它才是 g 幂等的依据
        schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=100)  # 商品名称（幂等性依据）：注意括号里这句是原代码自带的注释，但 g 实际删旧数据用的是 file_title 不是 item_name（见 _step_3），item_name 在这张表里只是存下来供查询端按主体过滤/展示用；以函数体为准、别被原注释带偏（和 f 那个名不副实的 _step_1_validate_paths 同理）
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)  # 稀疏向量：稀疏类型不用给 dim，它存的是 {词编号: 权重} 本身
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=vector_dimension)  # 稠密向量：dim 就用步骤1 从真实数据量出来的那个数（1024）；表一旦建成 dim 就定死了，以后换模型导致维度变，这张表得删掉重建

        # 声明索引
        index_params = milvus_client.prepare_index_params()  # 同理先建一个空的索引参数壳，再往里逐个 add_index
        # 稠密向量索引：AUTOINDEX自动选最优索引类型+余弦相似度（语义检索常用）
        index_params.add_index(
            field_name="dense_vector",  # 给稠密向量建索引
            index_name="dense_vector_index",  # 索引名
            index_type="AUTOINDEX",  # AUTOINDEX = 让 Milvus 自己选最优索引类型，不用像 e 步骤6 那样手写 IVF_FLAT 还要配 nlist
            metric_type="COSINE"  # 距离算法：余弦相似度，和 e 那张表一致
        )
        # 稀疏向量索引：专用SPARSE_INVERTED_INDEX+内积（IP），适配稀疏向量检索
        index_params.add_index(
            field_name="sparse_vector",  # 给稀疏向量建索引
            index_name="sparse_vector_index",  # 索引名
            index_type="SPARSE_INVERTED_INDEX",  # 稀疏专用倒排索引，和 e 步骤6 同款
            metric_type="IP",  # 距离算法：内积，稀疏检索的标准配法，和 e 一致
            params={"inverted_index_algo": "DAAT_MAXSCORE", "normalize": True, "quantization": "none"}  # 细参数：倒排算法 DAAT_MAXSCORE、归一化开、量化关（不压缩、保精度）；比 e 步骤6 那边写得更细
        )

        if not milvus_client.has_collection(chunks_collection):  # 建表前再问一次在不在:和 _step_2 开头那次检查重复，算双保险（防并发下别人刚建好），重复问一句没有副作用
            milvus_client.create_collection(collection_name=chunks_collection, schema=schema, index_params=index_params)  # 真正建表：集合名 + 上面声明好的字段 + 索引，一次落成；注意这里不像 e 步骤6 插入后还要 load_collection，代码就没写 load

    # 步骤3清理数据
    def _step_3_clean_old_data(self, milvus_client, chunks_json_data):
        # 【定义】步骤3:插入前的幂等清理——把这篇文档的旧 chunk 先删掉
        file_title = chunks_json_data[0].get("file_title")  # 只取第一条 chunk 的 file_title 当代表：一篇文档的所有 chunk 是同一个 file_title（d 写的），取哪条都一样；用 .get() 是防个别 chunk 缺这个键时不立刻崩（真缺了会拿到 None，下面拼出的条件就成了 file_title=='None'，删不到东西但也不报错，属于静默没删干净）
        self._clear_chunks_by_file_title(milvus_client, file_title)  # 跳去真正执行删除的方法，把客户端和 file_title 递过去

    # 步骤3方法1清理数据
    def _clear_chunks_by_file_title(self, milvus_client, file_title):
        # 【定义】步骤3 的删除方法：按 file_title 一次删掉整篇文档的旧 chunk
        print("clear chunks_by_file_title...")  # 进入清理的标记行
        try:  # 下面两行包在 try 里：删失败不许默默放过（否则新旧两份会混在库里），要转成异常往上抛
            file_title = escape_milvus_string(file_title)  # 先转义再拼条件：file_title 里若带引号等特殊字符，不转义会把过滤表达式拼断（和 e 步骤6 删 item_name 前那步同款处理）；转义后的值覆盖回 file_title 变量
            milvus_client.delete(collection_name=milvus_config.chunks_collection, filter=f"file_title=='{file_title}'")  # 真正删除：集合名再从配置读一次；filter 是 Milvus 的过滤表达式，意思是「file_title 等于这个值的所有行」——第一次导入时库里没有旧数据，这句删 0 条、不报错
        except Exception as e:  # 上面任何一步出错都落到这里
            print(f"清理失败...{e}")  # 先把原始错误打出来留个痕
            raise MilvusException(e)  # 再把原异常包成 MilvusException 往上抛：process 不接，整个节点就此中断、不会带着没删干净的库继续去插入

    # 步骤4插入数据
    def _step_4_insert_data(self, milvus_client, chunks_json_data):
        # 【定义】步骤4：本节点的正事——批量插入 + 把主键 id 回填进原 chunk
        print("入库节点，_step_4_insert_data...")  # 【运行】进入步骤4的标记行
        data_to_insert = []  # 先备一个空列表当「待插入箱」：要插的数据先在这里逐个加工好，再一次性整箱递给 Milvus
        for item in chunks_json_data:  # 逐个过每个 chunk 字典（这里的 item 是原字典本身，先别急着改它）
            item_copy = item.copy()  # 先复制一份当待插入条目（和 f 回填时同款 copy 手法）：补 part 只补在复制品上，原 chunk 字典不被这次加工动到
            if "part" not in item_copy:  # 只查键在不在、不查值：hak180 的 chunk 根本没有 part 键（d 没写、只有长切才写），会全员进这里；查的是 in 键集合，不是 .get() 的值——键存在但值是 None 的情况不会被这里兜住（hak180 不涉及）
                item_copy["part"] = 0  # 给复制品补上 part=0：建键并赋值（又是你在 f 那里问过的写法——键原本没有，左边一写就新建）；0 的意思就是「不是长切子块」；schema 里 part 是 INT8，不补这个键、或补个 None，插入都会被 Milvus 拒
            data_to_insert.append(item_copy)  # 把加工好的复制品装箱，顺序和原 chunks 完全一致——下一步回填靠下标对位，顺序不能乱（和 f 靠 j 对位是同一个道理）

        # 插入
        insert_result = milvus_client.insert(collection_name=milvus_config.chunks_collection, data=data_to_insert)  # 真正入库：把整箱复制品一次批量插入；每个复制品的键正好和 schema 字段一一对上（title / content / parent_title / part / file_title / item_name / dense_vector / sparse_vector），主键 chunk_id 不用给、Milvus 自动发号；返回值 insert_result 里带着插入条数和它发出的 ids
        insert_count = insert_result.get("insert_count")  # 从返回里取实际插入条数，用 .get() 取（取不到返回 None 而不崩）
        print(f"chunks表{insert_count}条数据插入...")  # 打印战报：hak180 应该是「chunks表7条数据插入...」

        # 数据回写
        ids = insert_result.get("ids")  # 取出 Milvus 发的主键列表：顺序和插入顺序一一对应，第 index 个正好是第 index 个 chunk 的号
        for index, item in enumerate(chunks_json_data):  # 再遍历一遍【原】chunks（不是刚才插入用的复制品）：index 是下标，专程用来去 ids 里取本条的号——文本、chunk、id 三者靠同一个下标对位，和 f 靠 j 对位同理
            item["chunk_id"] = str(ids[index])  # 把本条的 id 装回原 chunk：先 str() 转成字符串（Milvus 给的是 int 整数）再赋值；chunk_id 键原 chunk 里没有，这行同样是建键并赋值（f 那里问过的写法）；为什么回填到原件而不是复制品：process 要交回的、后面要用的都是原 chunks，复制品插完就没用了

        return chunks_json_data  # 把带上 chunk_id 的原列表返回给 process（就是开头传进来的那个列表本身，字典被原地加了键）


if __name__ == "__main__":
    # 【定义】单节点测试入口：只有直接运行这个文件时才进这一段，被图 import 调用时不会跑（和 b、c、d、e、f 同款套路）
    # 它的作用：不跑整张图，单独验 g——喂它 f 阶段的 *_new_new_chunks.json，看 7 条能不能真进 Milvus
    # 注意：这一跑是真建表、真删、真插（不是演习）：会按 file_title 先删掉 hak180 的旧 chunk 再插新的；第一次跑时表还没有，会先触发步骤2 建表
    json_path = r"E:\output\hak180产品安全手册\hak180产品安全手册_new_new_chunks.json"  # 【运行第1步】输入路径：f 阶段的产物，每个 chunk 带两个向量键——注意这个文件是你把 f 里那段备份代码取消注释后才落盘的；要是喂成别的阶段的文件（比如没有向量的 *_chunks.json），步骤1 量 dense_vector 长度那行就 KeyError
    with open(json_path, "r", encoding="utf-8") as f:  # 【运行第2步】打开文件只读；这里的 f 是文件对象变量，和节点类没关系、只是同名（和 f 节点 __main__ 里同款）
        state_json = f.read()  # 把文件内容一次性全读进来，此时还只是一个 JSON 格式的字符串
    init_state = {  # 【运行第3步】手工组装假 state：只放 chunks 一个键就够——g 通篇只读 state["chunks"]，file_title 它是从 chunk 里边取的，md_path 之类顶层键一概不用（比 f 的假 state 还精简）
        "chunks": json.loads(state_json)  # json.loads 把 JSON 字符串转回 Python 对象：装着 chunk 字典的列表。注意经 JSON 这一趟，sparse_vector 的键会从 int 变成 str（JSON 对象的键只能是字符串），这是「喂文件」和「图里内存直传」的一个真实差别，万一插入时报稀疏向量格式的错，这是头号嫌疑
    }
    # 执行核心处理流程
    node_import_milvus = NodeImportMilvus()  # 【运行第4步】把节点对象建出来，走父类 BaseNode 的 __init__
    result = node_import_milvus(init_state)  # 【运行第5步】真正开跑：注意这里是 node(state) 走父类 __call__ 再转 process（和 e 单测同款），不像 f 单测的 node.process(...) 直调——所以这次控制台会出现 base.py 的「开始 / 完成」日志行；返回的 state 接到 result 里，这里没 print 它，想验收回填就看 result["chunks"][0] 里有没有 "chunk_id" 键
