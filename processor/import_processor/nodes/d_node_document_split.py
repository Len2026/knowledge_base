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
    匹配成功返回一个 Match 对象，**非空即为 True**；匹配失败返回None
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

        lines = content.split("\n")  # 把整个文本按换行切割成【每行字符串的列表】
        current_lines = []  # 缓存:属于同一个标题下的所有文本行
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
                in_code_block = not in_code_block   # 翻转标记：进入/退出代码块
                current_lines.append(line)  # 代码块这一行原样存入缓存，不做标题判断
                continue    # 跳过本次循环剩下逻辑，直接处理下一行

            # (2) 当前行line用re.match判断这一行是不是标题
            is_title = re.match(title_pattern, line)    # title_pattern = r'\s*#{1,6}\s+.+'
            # (3) 如果【不在代码块】并且【该行匹配到下一个md标题】
            if (not in_code_block) and is_title:
                _flush_section()    # 先把上一个标题缓存的内容刷入sections（收尾上一节）
                current_title = strip_line  # 更新当前章节标题为这一行标题文本
                current_lines = [current_title] # 清空行缓存，放入当前标题这一行作为第一节首行
                title_count += 1    # 增加标题数量
            else:
                current_lines.append(line)  # 存储普通行或者代码块的内容

        # 循环结束后把最后还留在current_lines里面剩余内容，存入sections
        _flush_section()

        return sections, title_count, len(lines)

    # 步骤3无标题兜底
    def _step_3_handle_no_title(self, content, sections, title_count, file_title):
        if title_count == 0:    # 判断整篇文档有没有识别到任何markdown标题
            # 文档完全没有#标题，直接生成单个章节包裹全文
            return [{"title": "无标题", "content": content, "file_title": file_title}]
        return sections # 存在标题，直接返回原来切好的sections，不做改动

    # 步骤4精细化处理(长切短合)
    def _step_4_refine_chunks(self, sections):
        print("切分节点，_step_4_refine_chunks...")

        # 长切
        refined_split = []  # 容器，存放长章节切割之后的结果
        for section in sections:    # 循环遍历step3输出的每一个粗分章节
            # 调用长切函数，单个大章节拆成多个小块，extend追加进列表
            refined_split.extend(self._split_long_section(section))

        # 短合    对切完的小块，执行短块合并
        final_sections = self._merge_short_sections(refined_split)

        # 兜底parent_title
        for section in final_sections:  # 遍历所有最终chunk
            if not section.get("parent_title"): # 如果没有父标题
                section["parent_title"] = section.get("title")  # parent_title默认等于自身title

        return final_sections   # 返回经过长切+短合后的最终chunk列表

    # 步骤4方法1长切
    def _split_long_section(self, section: Dict[str, str]):
        content = section.get("content", "") # 取出当前章节的文本内容
        content_len = len(content)

        # 符合标准则直接返回
        if content_len <= get_config().max_content_length:
            return [section]

        # 切分逻辑
        title = section["title"]
        prefix = f"{title}\n\n" if title else ""
        body = content
        body = body[body.find(title) + len(title):].lstrip()  # 切分之前砍掉title
        available_len = get_config().max_content_length - len(prefix)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=available_len,
            chunk_overlap=10,
            separators=["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";", " "]
        )

        sub_sections = []
        split_bodys = splitter.split_text(body)
        for index, chunk in enumerate(split_bodys, start=1):
            text = chunk.strip()
            if not text:
                continue
            full_text = (prefix + text).strip()
            sub_sections.append({
                "title": f"{title}-{index}" if title else f"chunk-{index}",
                "content": full_text,
                "parent_title": title,
                "part": index,
                "file_title": section.get("file_title"),
            })
        return sub_sections

    # 步骤4方法2短合
    def _merge_short_sections(self, sections: List[Dict[str, str]]):

        if not sections:
            return []

        merged_sections = []
        current_chunk = None  # 当前章节

        # 合并章节
        for sec in sections:
            if current_chunk is None:
                current_chunk = sec
                continue
            # 判断
            is_current_short = len(current_chunk.get("content")) < get_config().min_content_length  # 长度是否小于500
            is_same_parent = current_chunk.get("parent_title") == sec.get("parent_title")
            if is_current_short and is_same_parent:
                # 合并
                parent_title = sec.get("parent_title")
                next_content = sec.get("content")
                if parent_title and next_content.startswith(parent_title):
                    next_content = next_content[len(parent_title):].lstrip()
                current_chunk["content"] += "\n\n" + next_content
                if "part" in sec:
                    current_chunk["part"] = sec["part"]  # 将来对章节来源的可追溯性
            else:
                merged_sections.append(current_chunk)
                current_chunk = sec

        if current_chunk is not None:
            merged_sections.append(current_chunk)

        return merged_sections

    def _step_5_print_stats(self, lines_count: int, sections: List[Dict[str, str]]) -> None:
        print("切分节点，打印日志...")
        chunk_num = len(sections)
        # 输出核心统计信息：原始行数/最终Chunk数/首个Chunk预览
        self.logger.info("-" * 50 + " 文档切分统计信息 " + "-" * 50)
        self.logger.info(f"MD原始文本总行数：{lines_count}")
        self.logger.info(f"最终生成Chunk数量：{chunk_num}")

    def _step_6_backup(self, state, sections):
        path = Path(state.get("md_path")).parent / f"{state.get('file_title')}_chunks.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                sections,
                f,
                ensure_ascii=False,  # 保留中文，不转义为\u编码
                indent=2  # 格式化缩进，便于阅读
            )


if __name__ == "__main__":
    with open(r"E:\output\hak180产品安全手册\hak180产品安全手册_new.md", "r", encoding="utf-8") as f:
        md_content = f.read()
    init_state = {
        "md_path": r"E:\output\hak180产品安全手册\hak180产品安全手册_new.md",
        "md_content": md_content,
        "file_title": "hak180产品安全手册",
    }
    node = NodeDocumentSplit()
    response = node(init_state)
