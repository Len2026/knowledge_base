"""
sections文本块列表
Chunk文本块对象
Chunk:(
    "title":"文本的标题",
    "content":"文本块内容",
    "parent_title":"副标题",
    "其他":""
)

一
    re.match()
    从字符串【开头】去匹配正则，不是全文搜索！只要开头不满足，直接返回None
    匹配成功返回一个 Match 对象，非空即为 True；匹配失败返回None

二
    append()
        lst = [1,2]
        lst.append([3,4])
        print(lst)
        # 输出：[1, 2, [3, 4]]
    extend()
        lst = [1,2]
        lst.append([3,4])
        print(lst)
        # 输出：[1, 2, 3, 4]

三
    body = "## 安全说明\n\n正文第一段"
    print(body)
    ## 安全说明
    #
    # 正文第一段

    # 切片语法
    body[7]     # 索引：只取第7个位置的那1个字 -> "\n"
    body[:7]    # 切片：取左边这一截 -> "## 安全说明"
    body[7:]    # 切片：取右边这一截 -> "\n\n正文第一段"

    body[7:]              # 第一步：切掉标题，只剩 "\n\n正文第一段"
           .lstrip()      # 第二步：对剩下的这串动手，只吃它开头的空白
                          # -> "正文第一段"

    # strip() 一家三口，都只吃空白（空格、\n、\t），不吃文字
    s = "  正文  "        # 前后各2个空格

    s.strip()    # -> "正文"     两头都吃
    s.lstrip()   # -> "正文  "   只吃左边，l = left
    s.rstrip()   # -> "  正文"   只吃右边，r = right
    中间的空白它们都不碰:"正 文".strip() 还是 "正 文"
    切片负责切掉标题,strip 一家只负责收拾字符串两头的空白

四
    .find()
    全文搜索
    找到 title -> 返回它开始的位置，一个 >= 0 的数
    没找到 title -> 返回 -1，这是 find() 约定好的"没找到"信号


"""


import json
import re
from pathlib import Path
from typing import List, Dict

from langchain_text_splitters import RecursiveCharacterTextSplitter

from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError
from processor.import_processor.import_config import get_config
from processor.import_processor.state import ImportGraphState


class NodeDocumentSplit(BaseNode):
    """
    文档切分节点：智能文档切片
    """

    name = "node_document_split"

    def process(self, state: ImportGraphState):
        print("node_document_split...文档切割节点...")

        # 步骤1：加载并标准化输入数据
        content, file_title = self._step_1_get_inputs(state)

        # 步骤2：按MD标题进行初次切分
        sections, title_count, lines_count = self._step_2_split_by_titles(content, file_title)
        print(f"title_count:{title_count}")
        print(f"lines_count:{lines_count}")
        # for section in sections:
        #     print(section)

        # 步骤3：无标题场景兜底处理
        sections = self._step_3_handle_no_title(content, sections, title_count, file_title)

        # 步骤4：Chunk精细化处理（长切短合）
        sections = self._step_4_refine_chunks(sections)
        for section in sections:
            print(section.get("title"))
            print(section.get("part"))

        # 步骤5：输出文档切分统计信息
        self._step_5_print_stats(lines_count, sections)

        # 步骤6：Chunk结果本地JSON备份
        self._step_6_backup(state, sections)

        state["chunks"] = sections
        return state

    # 步骤1参数
    def _step_1_get_inputs(self, state):
        md_content = state.get("md_content")
        if not md_content:
            raise StateFieldError(message="文档不存在...")

        file_title = state.get("file_title")
        if not file_title:
            raise StateFieldError(message="文档名称不存在...")
        md_content = md_content.replace("\r\n", "\n").replace("\r", "\n")   #所有回车加换行换成换行  回车换成换行
        return md_content, file_title

    # 步骤2标题初切
    def _step_2_split_by_titles(self, content: str, file_title: str):
        in_code_block = False   # 标记：是否处于代码块内部
        title_count: int = 0    # 统计：识别到的md标题数量
        current_title: str = "" # 缓存：当前正在处理的章节标题

        lines = content.split("\n")         # 把整个文本按换行切割成【每行字符串的列表】
        current_lines = []                  # 缓存:属于同一个标题下的所有文本行
        sections: List[Dict[str, str]] = [] #最终切分结果，存放所有章节dict
        #in_codde_block = False 是否在代码块里

        # 内部函数：把当前缓存的current_lines打包成一个章节，存入sections
        def _flush_section():
            if not current_lines:
                return
            sections.append({
                "title": current_title,
                "content": "\n".join(current_lines),
                "parent_title": "",
                "file_title": file_title
            })

        # 匹配markdown标题  # ~ ######
        title_pattern = r'\s*#{1,6}\s+.+'   # \s代表空格 *不确定有几个 #{1,6}中间有1到6个# \s+一个以上的空白字符  .+

        print("========== 正在逐行遍历文档所有行 ==========")
        for line in lines:
            # 处理干净的行
            strip_line = line.strip()# 当前行，去除首尾空白，用来判断是不是代码块标记

            # (1) 判断是否碰到代码块起止标记 ``` / ~~~
            if strip_line.startswith("```") or strip_line.startswith("~~~"):
                in_code_block = not in_code_block   # 翻转标记：进入/退出代码块 第一次进入后True第二遇到为False代表退出来代码块 这一段都是代码块
                current_lines.append(line)          # 代码块这一行原样存入缓存，不做标题判断
                continue                            # 跳过本次循环剩下逻辑，直接处理下一行

            # (2) 当前行line用re.match判断这一行是不是标题
            is_title = re.match(title_pattern, line)    # title_pattern = r'\s*#{1,6}\s+.+'
            # (3) 如果【不在代码块】并且【该行匹配到下一个md标题】
            if (not in_code_block) and is_title:
                _flush_section()                # 先把上一个标题缓存的内容刷入sections（收尾上一节）
                current_title = strip_line      # 更新当前章节标题为这一行标题文本
                current_lines = [current_title] # 清空行缓存，放入当前标题这一行作为第一节首行
                title_count += 1                # 增加标题数量
            else:
                current_lines.append(line)  # 存储普通行或者代码块的内容

        # 循环结束后把最后还留在current_lines里面剩余内容，存入sections
        _flush_section()

        return sections, title_count, len(lines)

    # 步骤3无标题兜底
    def _step_3_handle_no_title(self, content, sections, title_count, file_title):  #__eq__提示这个参数的类型支持相等比较
        if title_count == 0:    # 判断整篇文档有没有识别到任何markdown标题
            # 文档完全没有#标题，直接生成单个章节包裹全文
            return [{"title": "无标题", "content": content,"parent_title": "无标题", "file_title": file_title}]
        return sections         # 存在标题，直接返回原来切好的sections，不做改动

    # 步骤4精细化处理(长切短合)
    def _step_4_refine_chunks(self, sections):  # __iter__提示sections是可迭代类型
        print("切分节点，_step_4_refine_chunks...")

        # 长切
        refined_split = []          # 容器，存放长章节切割之后的结果
        for section in sections:    # 循环遍历step3输出的每一个粗分章节
            # 调用长切函数,单个大章节拆成多个小块,用extend追加进列表  把列表里面的所有字典，全部摊开放进sub_sections
            refined_split.extend(self._split_long_section(section)) #区分append和extend的区别

        # 短合    对切完的小块，执行短块合并
        final_sections = self._merge_short_sections(refined_split)

        # 兜底parent_title
        for section in final_sections:                          # 遍历所有最终chunk
            if not section.get("parent_title"):                 # 如果没有父标题
                section["parent_title"] = section.get("title")  # parent_title默认等于自身title

        return final_sections                                   # 返回经过长切+短合后的最终chunk列表

    # 步骤4 方法1长切
    def _split_long_section(self, section: Dict[str, str]):
        content = section.get("content", "") # 取出当前章节的文本内容
        content_len = len(content)  # 计算当前章节文本长度

        # 判断文本是否小于等于最大阈值 符合标准则直接返回
        if content_len <= get_config().max_content_length:  # get_config()根据improt_config的定义
            return [section]                                # 长度合格，不需要切割，直接返回原章节

        # 切分逻辑
        title = section["title"]                    # "## 安全说明"     取出当前章节标题
        prefix = f"{title}\n\n" if title else ""    # "## 安全说明\n\n" 拼接标题前缀，后面每个子chunk都带上这个标题
        body = content                              # "很长很长的正文……" 拿到章节完整文本

        # idx = body.find(title)
        # # 切分之前去掉正文里重复的标题文字,只保留正文主体用于切割
        # body = body[idx + len(title):].lstrip() if idx != -1 else body

        # 切分之前去掉正文开头的标题,只保留正文主体用于切割;开头不是标题就不动
        if body.startswith(title):
            body = body[len(title):].lstrip()

        # 扣除标题占用长度，得到正文可使用的最大长度
        available_len = get_config().max_content_length - len(prefix)
        # 实例化递归字符分割器
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=available_len,   # 正文部分的最大字符上限（不包含prefix标题）
            chunk_overlap=10,           # 相邻两个chunk重叠10个字符，保证上下文不丢失
            separators=["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";", " "]  # 中文+英文分隔符，优先按大段换行切，逐级降级
        )

        sub_sections = []   # 存放切割后的子chunk 最终要返回的列表，里面装 dict，先空着
        split_bodys = splitter.split_text(body) # 使用分割器把正文切分成多段文本
        # 输入:1 个大字符串 body
        # 输出:list[str]，比如切成 3 段 -> ["第一段正文…", "第二段正文…", "第三段正文…"]
        # 此时每段还只是纯字符串，没有 title/content 这些字段

        # enumerate(..., start=1):遍历的同时带一个从 1 开始的编号
        for index, chunk in enumerate(split_bodys, start=1):    #
            # 第1轮: index = 1, chunk = "第一段正文…"
            # 第2轮: index = 2, chunk = "第二段正文…"
            # 第3轮: index = 3, chunk = "第三段正文…"
            text = chunk.strip()    # 去掉这一段首尾的空白/换行
            if not text:            # 空字符串是假,not 空 -> True
                continue            # 这一轮作废,跳到下一轮(不是结束整个循环)
            full_text = (prefix + text).strip()
            # -> "## 安全说明\n\n第一段正文…"
            # 为什么贴回?前面费劲切掉标题是为了让 splitter 只切正文,
            # 切完每个小块必须再各自带上标题，单独拿出来才知道它属于哪一节

            sub_sections.append({
                "title": f"{title}-{index}" if title else f"chunk-{index}", # "## 安全说明-1" 本小块的名字 = 原标题 + 编号；title 为空时退化成 "chunk-1"
                "content": full_text,                                       # "## 安全说明\n\n第一段正文…"
                "parent_title": title,                                      # "## 安全说明" 没带编号的原标题，和 title 对照着看
                "part": index,                                              # 1 记录这是原章节的第几块
                "file_title": section.get("file_title"),                    # 从原 section 原样透传，没动过
            })
        # 全部装完，一次性返回整个列表
        return sub_sections # -> [chunk字典1, chunk字典2, chunk字典3]

    # 步骤4 方法2短合
    def _merge_short_sections(self, sections: List[Dict[str, str]]):
        if not sections:    # 空列表直接返回，防止报错
            return []

        merged_sections = []  # 存放合并完成后的chunk
        current_chunk = None  # 缓存当前正在合并的chunk,初始为空

        # 合并章节
        for sec in sections:            # 步骤4.2.4：循环遍历长切之后的每一个小块
            if current_chunk is None:   # 当前缓存是空
                current_chunk = sec     # 把当前小块放入缓存，开启合并
                continue
            # 判断
            is_current_short = len(current_chunk.get("content")) < get_config().min_content_length  # 长度是否小于500
            is_same_parent = current_chunk.get("parent_title") == sec.get("parent_title")   # 判断两个chunk是否属于同一个父标题
            # 满足两个条件:当前块太短 + 父标题相同,则合并
            if is_current_short and is_same_parent:
                # 合并
                parent_title = sec.get("parent_title")  # 取出下一块的父标题
                next_content = sec.get("content")       # 取出下一块内容

                if parent_title and next_content.startswith(parent_title):      # 字符串.startswith(前缀) 返回 True / False,只回答一个问题:它是不是以这个前缀开头？
                    next_content = next_content[len(parent_title):].lstrip()    # 切掉下一块内容的父标题
                current_chunk["content"] += "\n\n" + next_content               # 把下一块内容追加进缓存chunk
                if "part" in sec: # 更新part编号
                    current_chunk["part"] = sec["part"]  # 将来对章节来源的可追溯性
            else:
                # 不满足合并条件,把缓存的chunk存入结果列表
                merged_sections.append(current_chunk)
                current_chunk = sec # 重置缓存为当前这一块，开启新一轮合并

        if current_chunk is not None:   # 循环结束，把最后留在缓存里的chunk加入列表
            merged_sections.append(current_chunk)
        # 返回合并完成后的chunk列表
        return merged_sections

    def _step_5_print_stats(self, lines_count: int, sections: List[Dict[str, str]]) -> None:
        # lines_count: step2 返回的 MD 原始总行数; sections: step4 产出的最终 chunk 列表
        # -> None: 这个方法只打日志，没有返回值
        print("切分节点，打印日志...")
        chunk_num = len(sections)  # 最终 chunk 数量 = 列表里有几个 dict
        # 输出核心统计信息：原始行数/最终Chunk数（原注释写的"首个Chunk预览"代码里并没有，是对不上的那处）
        self.logger.info("-" * 50 + " 文档切分统计信息 " + "-" * 50)
        # self.logger 是继承 BaseNode 时 __init__ 建好的，名字是 import.node_document_split
        # "-" * 50: 把 "-" 这个字符重复 50 次，拼一条分隔线
        self.logger.info(f"MD原始文本总行数：{lines_count}")
        self.logger.info(f"最终生成Chunk数量：{chunk_num}")

    def _step_6_backup(self, state, sections):
        path = Path(state.get("md_path")).parent / f"{state.get('file_title')}_chunks.json"
        # Path(...): 把 state 里的 md_path 字符串转成 Path 对象（和前面几处一个套路）
        # .parent: 取它所在的文件夹，和 c 节点拼 images_dir 时用的是同一招
        #   md_path = E:\output\hak180产品安全手册\hak180产品安全手册_new.md
        #   .parent = E:\output\hak180产品安全手册
        # / f"...": 再拼上备份文件名 -> E:\output\hak180产品安全手册\hak180产品安全手册_chunks.json
        with open(path, "w", encoding="utf-8") as f:  # "w" 写入模式：文件已存在就覆盖，with 结束自动关文件
            json.dump(
                sections,               # 要落盘的数据：最终 chunk 列表 List[dict]
                f,                      # 写到上面打开的这个文件对象里
                ensure_ascii=False,     # 保留中文,不转义为 \u 编码
                indent=2                # 开头空两格,格式化缩进,便于阅读
            )
        # 注意：这个 JSON 只是给人看的备份，真正传给 e 节点的是 process() 最后那行 state["chunks"] = sections

if __name__ == "__main__":
    # 这行是固定写法：只有"直接运行本文件"时下面才执行；被 LangGraph import 时不执行
    # 所以这里是 d 节点的单节点自测入口，绕开 a/b/c，自己手工造一个 state 喂进来
    with open("E:\output\hak180产品安全手册\hak180产品安全手册_new.md", "r", encoding="utf-8") as f:
        md_content = f.read()  # 把整个 MD 文件读成一整串字符串（c 节点生成的附件）
    init_state = {
        "md_path": "E:\output\hak180产品安全手册\hak180产品安全手册_new.md",  # step1 校验它、step6 靠它定备份位置
        "md_content": md_content,           # step1 真正要切的就是这一串
        "file_title": "hak180产品安全手册",   # 整图里本该由 a 节点填，自测时手写；会进每个 chunk 的 file_title 字段
    }
    node = NodeDocumentSplit()  # 实例化节点对象，顺带触发 BaseNode 的 __init__（建好 config 和 logger）
    response = node(init_state)
    # node 后面直接加括号能"像函数一样调用"，是因为 BaseNode 定义了 __call__，
    # 它会转去调用本类的 process(state)，外层还包了统一的日志和异常处理
    # 返回的 response 其实就是更新后的 state，里面已经多了 "chunks" 这个键

