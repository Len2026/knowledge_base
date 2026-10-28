# ============================================================
# 检索端 g 节点：NodeAnswerOutput（答案生成节点）注释版
# 干什么：查询图最后一站。state 里已有答案（a 的澄清句/抱歉句）就直接输出；
#   否则拿 f 重排后的文档 + 历史对话拼 prompt，调 LLM 生成答案，提图片、写 Mongo 历史、推流式收尾事件
# 本文件没有 __main__：单跑入口是另外的测试文件 processor/query_processor/nodes/test_g_node_answer_output.py
#   （build_mock_state 造 mock，run_test 调 NodeAnswerOutput()(mock_state) 校验）
#
#
# re / re.compile / findall：正则。re.compile 把 pattern 编译成正则对象，findall 返回所有匹配到的括号捕获内容
# typing.Dict / List / Tuple / final：类型标注。注意 final 没用上（文件里只有变量 final_text 和“final 事件”的注释），和 a 节点未用的 join 同类小坑
# getattr(obj, "content", ""): 获得属性 内置函数——obj 有 content 属性就取值，没有就返回默认值 ""，比直接 obj.content 安全
# str.format / f-string：两种拼字符串的写法。ANSWER_PROMPT.format(context=..., ...) 是按名字填模板里的 {context}；f"..." 是把 {} 里的变量直接拼进去
# dict.get(k) / str.strip() / str.lower() / str.endswith(元组) / ", ".join(列表)：字典取值（取不到返回 None）、去两头空白、转小写、以后缀元组里任意一个结尾都算、把列表用分隔符拼成串
# min(a, b)：取较小的那个；enumerate(列表, start=1)：遍历时顺手给序号，从 1 开始；range(a, b)：a 到 b-1 的整数序列；abs(x)：绝对值
# push_to_session / SSEEvent（utils/sse_utils）：SSE 推送。push_to_session(session_id, 事件名, 数据）把事件放进该会话的队列，前端经 SSE 流收到；
#   SSEEvent 是事件名常量：DELTA 流式增量、FINAL 最终答案、ERROR 错误、READY 连接建立、PROGRESS 节点进度、CLOSE 关闭
# get_llm_client（utils/llm_utils）：取 LLM 客户端（a、c 节点也用它），带 .invoke(prompt) 一次性拿回答、.stream(prompt) 逐块拿增量
# save_chat_message（utils/mongo_history_utils）：写 Mongo 历史消息（a 步骤 8 存 user 消息也用它）
# set_task_result / add_done_task（utils/task_utils）：任务进度。set_task_result 存某个任务键的结果（前端轮询能拿到），add_done_task 记某个节点已完成
# 提图片和写历史两个方法都叫“步骤 4”（方法名与 process 注释的序号对不上）；第 72 行 print 里 _tep_1 少了个 s；
#   第 142 行 content 为 None 会报 TypeError（同文件 _step_4 里有 or "" 兜底，这里没有）；流式出错只推 ERROR 事件、没有非流式那句抱歉兜底
# ============================================================

import re  # 正则库；本文件只在 _step_4 里用 re.compile 提 markdown 图片链接
from typing import Dict, List, Tuple, final  # 类型标注用（见文件头知识点）；注意 final 没用上——文件里只有变量 final_text 和“final 事件”的注释，和 a 节点未用的 join 同类小坑

from processor.query_processor.base import NodeBase  # 父类：提供 __call__（打开始/完成日志再调 process）
from processor.query_processor.prompt.answer_prompt import ANSWER_PROMPT  # 答案 prompt 模板（processor/query_processor/prompt/answer_prompt.py，22 行）：基于参考内容作答、不编造、图片只来自本地切片文本、答案末尾追加独立图片区块
from processor.query_processor.state import QueryGraphState  # 查询图 state 类型；本节点读 answer / reranked_docs / rewritten_query / original_query / item_names / history / session_id / is_stream，写 prompt / answer / reranked_docs（经 _step_4_write_history 间接写 Mongo）
from tool.logger import logger  # 日志
from utils.llm_utils import get_llm_client  # 取 LLM 客户端（a、c 节点也用它）；带 .invoke() 一次性拿回答、.stream() 逐块拿增量
from utils.mongo_history_utils import save_chat_message  # 写 Mongo 历史消息（a 步骤 8 存 user 消息也用它）
from utils.sse_utils import push_to_session, SSEEvent  # SSE 推送（见文件头知识点）：push_to_session 往会话队列放事件，SSEEvent 是事件名常量
from utils.task_utils import set_task_result, add_done_task  # 任务进度（见文件头知识点）：set_task_result 存任务结果，add_done_task 记节点完成

MAX_CONTENT_CHARS = 12000  # 模块常量:拼 prompt 时参考内容（context）+ 历史对话（history）共用的字符预算，一共 12000 字符，两路依次扣减


class NodeAnswerOutput(NodeBase):  # 检索端 g 节点类，继承 NodeBase；查询图最后一站
    """
    节点功能: 答案生成
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_answer_output"  # 类属性：这个节点在图里登记的名字，和查询图 main_graph 里 add_node("node_answer_output", ...) 的键、父类日志里打的 {self.name} 都是它

    def process(self, state: QueryGraphState) -> QueryGraphState:  # 主入口，共 6 步（注释序号 1–6；注意方法名里提图片和写历史都叫“步骤 4”，和这里的序号对不上）
        """
        节点逻辑
        """
        # TODO
        logger.info(f"【{self.name}】节点逻辑")  # 打一行节点标记日志

        # 1 参数：判断是否有answer
        answer_exists = self._step_1_check_answer(state)  # 第 1 步：state 里已有 answer（a 的澄清句/抱歉句）就短路，返回 True；没有返回 False

        if not answer_exists:  # 没现成答案才走第 2、3 步生成；有现成答案时直接跳过这两步
            # 2 如果没answer，构建prompt
            prompt = self._step_2_construct_prompt(state)  # 第 2 步：拼 prompt（问题 + 参考内容 + 历史 + 商品名）
            state["prompt"] = prompt  # 把拼好的 prompt 存进 state（测试文件校验的就是它，g 的下游暂时没人读它）
            # 3 调用llm，模型生成答案
            result = self._step_3_generate_response(state, prompt)  # 第 3 步：调 LLM 生成答案；返回值是整个 state（_step_3 return state）,接进 result 但后面没再用它（只有下面注释掉的 print 用它）
            print("============llm_answer=============")
            print(result.get("answer"))
            print("============llm_answer=============")

        # 4 提取图片信息(history and 前端展示)
        image_urls = self._step_4_extract_images_from_docs(state.get("reranked_docs") or [])  # 第 4 步：从 f 的 reranked_docs 里提图片链接；reranked_docs 为 None 时传 [] 兜底（or [] 的意思：左边是 None/空就用右边的 []）
        # print("============image_urls=============")
        # for image_url in image_urls:
        #     print(image_url)
        # print("============image_urls=============")

        # 5 把答案写入history(mongo)中
        if state.get("answer"):  # 有答案才写历史；空答案不写
            self._step_5_write_history(state, image_urls=image_urls)  # 第 5 步：把 assistant 回答写进 Mongo 历史；方法名仍叫“步骤 4”，和注释的“5”对不上（见文件头注意点）；image_urls 用关键字传参
        add_done_task(state.get("session_id"), self.name, state.get("is_stream"))  # 放入节点进度  # 记节点完成进度：session_id 定位会话，self.name 是节点名，is_stream 说明是不是流式（原行尾注释保留）

        # 6 流式输出final事件（兜底结果,打印图片）
        if state.get("is_stream"):  # 只有流式模式才推 FINAL 事件;非流式时答案已由 set_task_result 存进任务结果，前端轮询拿
            push_to_session(  # 往会话的 SSE 队列推一个事件
                state.get("session_id"),  # 推给哪个会话
                SSEEvent.FINAL,  # 事件名 final（= "final"）:最终完整答案
                {  # 事件数据字典开始
                    "answer": state["answer"],  # 最终答案；直接取键（走到这里 answer 正常应有值：短路时 a 给过，生成时 _step_3 写过）
                    "status": "completed",  # 状态：完成
                    "image_urls": image_urls,  # 图片链接列表
                }  # 事件数据字典结束
            )  # push_to_session 调用结束

        return state  # 返回整个 state（直接改 state 本身，和 e、f 同款写法）

    # 步骤1参数校验
    def _step_1_check_answer(self, state: QueryGraphState):  # 第 1 步：检查 state 里是否已有现成答案
        print("输出节点,_step_1_check_answer...")  # 调试打印；注意 _tep_1 少了个 s（应为 _step_1），只影响打印文字、不影响运行
        answer = state.get("answer")  # 取现成答案（a 的澄清句/抱歉句会提前写在这里）
        is_stream = state.get("is_stream")  # 取是否流式：后面短路输出时，流式和非流式走不同的路

        if answer:  # 有现成答案就短路：跳过生成，直接把这个答案输出去
            print("输出节点,系统短路，流式输出结果...")  # 调试打印；“短路”指跳过第 2、3 步的生成、直接用现成答案
            if is_stream:  # 流式模式
                push_to_session(state.get("session_id"), SSEEvent.DELTA, {"delta": answer})  # sse  把整段现成答案当一条 delta（增量）推出去,前端收到就显示
                #     class SSEEvent:
                #     READY = "ready"  # 连接建立
                #     PROGRESS = "progress"  # 任务节点进度
                #     DELTA = "delta"  # LLM 流式输出增量
                #     FINAL = "final"  # 最终完整答案
                #     ERROR = "error"  # 错误信息
                #     CLOSE = "__close__"  # 关闭连接信号

            else:  # 非流式模式
                set_task_result(state.get("session_id"), "answer", answer)  # 任务进度  把答案存进任务结果，前端轮询任务进度时能拿到
            return True  # 返回 True;answer 已存在,process 跳过第 2、3 步
        else:  # 没现成答案
            return False  # 返回 False;继续走第 2、3 步生成

    # 步骤2提示词
    def _step_2_construct_prompt(self, state: QueryGraphState):  # 第 2 步：拼 prompt
        char_budget = MAX_CONTENT_CHARS  # 提示词字符上限  # 字符预算从 12000 起（原行尾注释保留）；context 和 history 两路共用这个预算，context 先用、剩下的给 history
        # 拼接提示词参数
        question = state.get("rewritten_query") or state.get("original_query", "")  # 问题优先用改写后的 rewritten_query；没有就用原始问题 original_query（.get 的第二个参数 "" 是取不到键时的默认值）；两个都没有就是空串
        item_names = state.get("item_names")  # 确认的商品名列表（a 步骤 7 确认的标准名）
        # 提示词：context
        context_str, char_budget = self._format_reranked_docs(state.get("reranked_docs") or [], char_budget)  # 格式化参考内容；同时返回拼好的字符串和剩余预算——剩余预算传给下一步，history 只能用剩下的（先到先得）
        # 提示词：history
        history_str, char_budget = self._format_chat_history(state.get("history") or [], char_budget)  # 格式化历史对话；用 context 剩下的预算（reranked_docs 为 None 时传 [] 兜底）
        # 提示词：item_names
        item_names_str = ", ".join(item_names) if item_names else "无选定商品"  # 用逗号分割,商品名用顿号拼成一串；没有商品名就写“无选定商品”
        # 拼接prompt
        prompt = ANSWER_PROMPT.format(  # 把四段填进 ANSWER_PROMPT 模板（模板在 prompt/answer_prompt.py，含 {context}、{history}、{item_names}、{question} 四个占位符）
            context=context_str or "无参考内容",  # 参考内容为空时填“无参考内容”
            history=history_str if history_str else "无历史消息",  # 历史为空时填“无历史消息”
            item_names=item_names_str,  # 商品名串
            question=question,  # 用户问题
        )  # .format 调用结束
        return prompt  # 返回拼好的 prompt

    # 步骤2方法1格式化docs(=context)
    def _format_reranked_docs(self, reranked_docs: List[Dict], char_budget: int) -> Tuple[str, int]:  # 格式化参考内容；参数是文档列表和剩余预算，返回（拼好的字符串，扣完后剩下的预算）
        """格式化重排序文档，带字符预算控制"""
        formatted_lines = []  # 结果箱：一行是一篇文档的“元数据头 + 正文”
        used_chars = 0  # 已用字符数

        # 从重排内容中，提取为资料字符串，不可超过限额
        # 优先使用结构化 reranked_docs（包含 source/chunk_id/url/score），便于约束与引用
        # ---------------------------------------------------------
        # 逻辑解释：
        # 1. 遍历重排序后的文档列表 (reranked_docs)，这些文档已经按相关性从高到低排序。
        # 2. 对每个文档提取关键信息 (text, source, chunk_id, url, title, score)。
        # 3. 构造 "元数据头 + 正文" 格式的字符串，例如：
        #    "[1] [local] [chunk_id=123] [score=0.95] [title=操作手册]
        #     这里是文档的正文内容..."
        # 4. 累加字符长度，如果超过 MAX_CONTEXT_CHARS (如 12000 字符)，则停止添加，
        #    确保 Prompt 长度在 LLM 的处理范围内，避免 Token 溢出。
        # ---------------------------------------------------------
        for idx, doc in enumerate(reranked_docs, start=1):  # 从 1 开始编号遍历（编号写进元数据头 [1]、[2]……；enumerate 默认从 0 起，start=1 改成从 1 起）
            content = doc.get("content")  # 取正文；注意 content 为 None 时第 142 行 "\n" + content 会报 TypeError（同文件 _step_4 里是 (doc.get("content") or "").strip()，有兜底，这里没有，两处不一致）
            meta_tags = [f"[{idx}]"]  # 元数据头先放序号，如 [1]
            for field, template in [  # 遍历下面 4 个字段和对应的模板
                ("source", "[source={}]"),  # 字段 source，模板 [source=...]
                ("chunk_id", "[chunk_id={}]"),  # 字段 chunk_id，模板 [chunk_id=...]
                ("url", "[url={}]"),  # 字段 url，模板 [url=...]
                ("title", "[title={}]"),  # 字段 title，模板 [title=...]
            ]:  # 字段-模板列表结束
                field_value = doc.get(field)  # 取该字段的值
                if field_value not in (None, ""):  # 值不是 None、也不是空串才写进元数据头（空的就不写，免得元数据头里出现 [url=] 这种空项）
                    meta_tags.append(template.format(str(field_value).strip()))  # 按模板格式化后追加；str() 转字符串、strip() 去两头空白

            relevance_score = doc.get("score")  # 取重排分数（f 第 2 步打的）
            if relevance_score is not None:  # 有分数才写（没分数的文档就不写 [score=...] 这一项）
                meta_tags.append(f"[score={float(relevance_score):.4f}]")  # 分数转 float、保留 4 位小数，如 [score=0.9500]（:.4f 是格式化写法：小数点后 4 位）

            doc_entry = " ".join(meta_tags) + "\n" + content  # 一篇文档拼成“元数据头 + 换行 + 正文”（content 为 None 时这里报 TypeError，见第 126 行）

            if used_chars + len(doc_entry) > char_budget:  # 加上这篇就超预算了
                break  # 停下，不再往后加（后面的文档整段不要，不管分数多高）

            formatted_lines.append(doc_entry)  # 没超预算就装进结果箱
            used_chars += len(doc_entry) + 2  # 累计已用字符；+2 是预留每篇之间 "\n\n" 两个换行符的位置（返回时各篇之间用 "\n\n" 连接）

        return "\n\n".join(formatted_lines), char_budget - used_chars  # 各篇之间空一行拼成整段 context；返回剩余预算

    # 步骤2方法1格式化history(=history)
    def _format_chat_history(self, chat_history: List[Dict], char_budget: int) -> Tuple[str, int]:  # 格式化历史对话；参数是历史消息列表和剩余预算，返回（拼好的字符串，扣完后剩下的预算）；注意原注释写“方法1”，其实是第二个方法，序号笔误
        """格式化历史对话"""
        formatted_lines = []  # 结果箱：一行是一条消息
        used_chars = 0  # 已用字符数

        role_label_map = {"user": "用户", "assistant": "助手"}  # 角色名映射：只留 user 和 assistant 两类，其他角色的消息会被跳过

        for message in chat_history:  # 逐条过历史消息
            role = message.get("role", "")  # 取角色；没有 role 键默认空串
            text = message.get("text", "")  # 取消息正文；没有 text 键默认空串
            if not text or role not in role_label_map:  # 正文为空、或角色不是 user/assistant 就跳过
                continue  # 跳过本条，看下一条

            formatted_line = f"{role_label_map[role]}: {text}"  # 拼成“用户: xxx”或“助手: xxx”
            used_chars += len(formatted_line) + 1  # 累计已用字符；+1 是预留换行符的位置

            if used_chars > char_budget:  # 加上这条就超预算了
                return "\n".join(formatted_lines), char_budget - used_chars  # 直接返回已拼好的部分（超预算的这条和后面的都不要）；注意这里返回的剩余预算会是负数（used_chars 已超了才返回），不过 _step_2 里拿到 history 后就不再用预算了，没影响

            formatted_lines.append(formatted_line)  # 没超就装进结果箱

        return "\n".join(formatted_lines), char_budget - used_chars  # 各条之间换行拼成整段 history；返回剩余预算

    # 步骤3模型生成答案
    def _step_3_generate_response(self, state: QueryGraphState, prompt: str):  # 第 3 步：调 LLM 生成答案
        session_id = state.get("session_id")  # 会话 id（推 SSE / 存任务结果都要用它定位会话）
        is_stream = state.get("is_stream")  # 是否流式:真走 stream() 逐块推，假走 invoke() 一次性拿
        ai_llm = get_llm_client()  # 取 LLM 客户端（无 json_mode,普通文本生成）

        if is_stream:  # 流式分支
            final_text = ""  # 空串起手：用来一小块一小块攒完整答案
            try:  # try：流式过程出错走 except
                for chunk in ai_llm.stream(prompt):  # 调 stream() 逐块拿生成结果；chunk 是一小块增量
                    delta = getattr(chunk, "content", "") or ""  # 取这块的文本：getattr 是“有 content 属性就取、没有就给默认 ''”；再 or "" 是 content 为 None 时也换成空串
                    if delta:  # 这块有内容才处理（空块跳过）
                        final_text += delta  # 攒进完整答案
                        push_to_session(session_id, SSEEvent.DELTA, {"delta": delta})  # 把这块增量推给前端（前端逐块显示）
            except Exception as e:  # 流式过程出错
                print(f"输出节点异常：_step_3_generate_response...,{e}")  # 调试打印：打异常信息
                push_to_session(session_id, SSEEvent.ERROR, {"error": str(e)})  # 推 ERROR 事件告诉前端出错了；注意这里只推事件，state["answer"] 留的是已攒的部分文本，没有像非流式那样给一句抱歉兜底
            state["answer"] = final_text  # 把攒好的完整答案写进 state（出错时就是出错前攒到的部分文本）
        else:  # 非流式分支
            # 非流式直接调用
            logger.info(f"模式: 非流式输出 (Blocking), Session: {session_id}")  # 日志：记一句当前是阻塞式调用（Blocking 的意思是一直等到模型回答完才返回）
            try:  # try：非流式调用出错走 except
                response = ai_llm.invoke(prompt)  # 调 invoke() 一次性拿完整回答
                content = response.content  # 取回答正文
                state["answer"] = content  # 写进 state
                set_task_result(session_id, "answer", content)  # 存进任务结果（前端轮询任务进度时能拿到）
                logger.info(f"生成回答完成，长度: {len(content)}")  # 日志：记一句回答长度
            except Exception as e:  # 非流式调用出错
                logger.error(f"生成回答出错: {e}", exc_info=True)  # 记错误日志；exc_info=True 是把完整堆栈也记下来
                state["answer"] = "抱歉，生成回答时出现错误。"  # 兜底：答案写一句抱歉（流式分支没有这句，见第 192 行）
        return state  # 返回整个 state

    def _step_4_extract_images_from_docs(self, reranked_docs: list[Dict]):  # 第 4 步（提图片）；注意方法名和 _step_4_write_history 都叫“步骤 4”，编号重了
        # 声明
        images = []  # 结果箱:图片链接列表
        seen = set()  # 去重集合:记已经收过的链接（set 查重快，且元素唯一）
        if not reranked_docs:  # 没文档就不用提了
            return []  # 直接返回空列表

        # web_doc的图片
        for i, doc in enumerate(reranked_docs):  # 逐篇过；i 是下标（这里其实没用到 i，只用了 doc）
            url = (doc.get("url") or "").strip()  # 取网址；没有或为 None 时换成空串再去空白
            if url:  # 有网址才继续
                if url.lower().endswith((".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".svg")):  # 网址小写后以后缀判图片：是图片后缀才收；endswith 传元组的意思是“以后缀里任意一个结尾都算”
                    if url not in seen:  # 还没收过才收（去重）
                        seen.add(url)  # 记下来：已收过
                        images.append(url)  # 装进结果箱

            # md_content的图片
            # md_img_pattern = re.compile(r'!\[.*?\]\(.*?\)')  # 旧的正则（已注释掉）：匹配 ![](任意链接)，不限后缀
            md_img_pattern = re.compile(r'!\[.*?\]\((.*?\.(?:png|jpg|jpeg|gif|bmp|webp|svg))\)')  # 编译 markdown 图片正则：匹配 ![](链接) 且链接以图片后缀结尾；.*? 是非贪婪匹配（能少不多）；(?:...) 是只分组不捕获（括号里只用来圈范围，不单独取值）；外层 (...) 则是捕获组——findall 返回的就是它抓到的链接本身（不带 ![]( ) 外壳）；注意这里的 pattern 是在循环里每篇都重新编译一次（放循环外编译一次也一样，效果相同）
            text = (doc.get("content") or "").strip()  # 取正文；没有或为 None 时换成空串（这里有兜底，和第 126/142 行不一样）
            if text:  # 有正文才找
                matches = md_img_pattern.findall(text)  # findall 找出正文里所有匹配的图片链接（返回括号里捕获到的链接列表）
                for match in matches:  # 逐个处理找出来的链接
                    img_url = match.strip()  # 去两头空白
                    if img_url and img_url not in seen:  # 非空且没收过才收
                        seen.add(img_url)  # 记下来
                        images.append(img_url)  # 装进结果箱
        return images  # 返回图片链接列表

    # 步骤5"写入记忆历史"数据
    def _step_5_write_history(self, state: QueryGraphState, image_urls: list[str]):  # 第 5 步（方法名仍叫“步骤 4”，和注释的“5”对不上）；image_urls 是提图片那步的结果
        session_id = state.get("session_id", "default")  # 会话 id；没有就用 "default"
        answer = (state.get("answer") or "").strip()  # 取答案正文；没有或为 None 时换成空串再去空白
        item_names = state.get("item_names") or []  # 商品名列表；没有就用空列表
        print("answer:", answer)  # 调试打印：把要存的答案打出来
        if answer:  # 答案非空才写（空答案不写历史）
            try:  # try：写 Mongo 出错走 except
                save_chat_message(  # 调写历史工具
                    session_id=session_id,  # 存到这个会话名下
                    role="assistant",  # 角色：助手（存的是模型回答）
                    text=answer,  # 正文：答案
                    rewritten_query="",  # 改写问题：这里固定传空串（a 步骤 8 存 user 消息时才填真正的 rewritten_query）
                    item_names=item_names,  # 商品名列表
                    image_urls=image_urls,  # 图片链接列表
                    message_id=None  # 消息 id：None 表示新消息（由 Mongo 那边生成）
                )  # save_chat_message 调用结束
            except Exception as e:  # 写 Mongo 出错
                print(f"导入mongodb失败，失败原因:{str(e)}")  # 调试打印：只打一句失败原因，不抛错、不中断整图（注意这里写的是“导入mongodb”，其实是写入历史失败的意思）
        return state  # 返回整个 state


if __name__ == "__main__":

    logger.info("开始测试: 答案生成节点")

    # 1. 构造模拟数据
    # 模拟重排序后的文档列表 (reranked_docs)
    # 包含：本地文档（带Markdown图片）、联网结果（带URL字段）、纯文本文档
    mock_reranked_docs = [
        {
            "chunk_id": "local_101",
            "source": "local",
            "title": "HAK 180 烫金机操作手册_v2",
            "score": 0.95,
            "url": None,
            "content": """
            HAK 180 烫金机的操作面板位于机器正前方。
            开启电源后，您需要先设置温度，默认建议设置在 110℃ 左右。
            具体的操作面板布局请参考下图：
            ![操作面板布局图](http://local-server/images/panel_view.jpg)

            如果是进行局部烫金，请调节侧面的旋钮。
            ![侧面旋钮细节](http://local-server/images/knob_detail.png)
            """
        },
        {
            "chunk_id": None,
            "source": "web",
            "title": "HAK 180 常见故障排除 - 官网",
            "score": 0.88,
            "url": "http://example.com/hak180_troubleshooting.jpeg",  # 这是一个直接指向图片的URL（虽然少见，但用于测试提取）
            "content": "如果机器无法加热，请检查保险丝是否熔断..."
        },
        {
            "chunk_id": "local_102",
            "source": "local",
            "title": "安全注意事项",
            "score": 0.82,
            "url": None,
            "content": "操作时请务必佩戴隔热手套，避免高温烫伤。"
        }
    ]

    # 模拟历史记录
    mock_history = [
        {"role": "user", "text": "你好，这款机器怎么用？"},
        {"role": "assistant", "text": "您好！请问您具体指的是哪一款机器？"},
        {"role": "user", "text": "HAK 180 烫金机"}
    ]

    # 模拟输入状态
    mock_state = {
        "session_id": "test_answer_session_001",
        "original_query": "HAK 180 烫金机怎么操作？",
        "rewritten_query": "HAK 180 烫金机的具体操作步骤和面板设置方法",
        "item_names": ["HAK 180 烫金机"],
        "history": mock_history,
        "reranked_docs": mock_reranked_docs,
        "is_stream": False,  # 测试非流式
        # "is_stream": True, # 若要测试流式，需确保 SSE 环境或 mock 相关函数
        "answer": None  # 初始无答案
    }

    # 运行节点
    node_answer_output = NodeAnswerOutput()
    result = node_answer_output(mock_state)

    # 1. 验证 Prompt 构建
    if "prompt" in result:
        print(f"[PASS] Prompt 构建成功 (长度: {len(result['prompt'])})")
        # print(f"Prompt 预览:\n{result['prompt'][:200]}...")
    else:
        print("[FAIL] Prompt 未构建")

    # 2. 验证答案生成
    answer = result.get("answer")
    if answer and len(answer) > 10:
        print(f"[PASS] 答案生成成功 (长度: {len(answer)})")
        print(f"答案预览: {answer[:50]}...")
    else:
        print(f"[WARN] 答案生成可能异常 (Content: {answer})")

    # 3. 验证图片提取
    # 我们期望提取到 3 张图片：
    # 1. http://local-server/images/panel_view.jpg (来自 local_101)
    # 2. http://local-server/images/knob_detail.png (来自 local_101)
    # 3. http://example.com/hak180_troubleshooting.jpeg (来自 web 结果的 url 字段)

    # 注意：这里我们没办法直接从 result state 里拿到 image_urls，因为它是作为 SSE 推送出去的，或者存库了
    # 但我们可以通过日志观察 _extract_images_from_docs 的输出
    # 如果需要验证，可以临时修改 node_answer_output 返回 image_urls

    # print("[INFO] 请检查上方日志中是否包含 '图片提取完成' 及以下 URL:")
    # print(" - http://local-server/images/panel_view.jpg")
    # print(" - http://local-server/images/knob_detail.png")
    # print(" - http://example.com/hak180_troubleshooting.jpeg")
