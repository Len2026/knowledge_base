import re

from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError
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

        # # 步骤3：无标题场景兜底处理
        # sections = self._step_3_handle_no_title(content, sections, title_count, file_title)
        #
        # # 步骤4：Chunk精细化处理（长切短合）
        # sections = self._step_4_refine_chunks(sections)
        #
        # # 步骤5：输出文档切分统计信息
        # self._step_5_print_stats(lines_count, sections)
        #
        # # 步骤6：Chunk结果本地JSON备份
        # self._step_6_backup(state, sections)

        return state

        # 步骤1参数

    def _step_1_get_inputs(self, state):
        md_content = state.get("md_content")
        if not md_content:
            raise StateFieldError(message="文档不存在...")

        file_title = state.get("file_title")
        if not file_title:
            raise StateFieldError(message="文档名称不存在...")
        md_content = md_content.replace("\r\n", "\n").replace("\r", "\n")
        return md_content, file_title

    def _step_2_split_by_titles(self, content: str, file_title: str):
        in_code_block = False
        title_count: int = 0
        current_title: str = ""

        lines = content.split("\n")  # 文档的所有行信息
        current_lines = []
        sections: list[dict[str, str]] = []

        # 刷入sections
        def _flush_section():
            if not current_lines:
                return
            sections.append({
                "title": current_title,
                "content": "\n".join(current_lines),
                "parent_title": "父标题",
                "file_title": file_title
            })

        # 循环文档的所有行
        title_pattern = r'\s*#{1,6}\s+.+'
        for line in lines:
            # 处理干净的行
            strip_line = line.strip()

            # 是不是代码块
            if strip_line.startswith("```") or strip_line.startswith("~~~"):
                in_code_block = not in_code_block
                current_lines.append(line)
                continue

            is_title = re.match(title_pattern, line)  # 是不是标题
            if (not in_code_block) and is_title:
                _flush_section()
                current_title = strip_line
                current_lines = [current_title]
                title_count += 1
            else:
                current_lines.append(line)  # 存储普通行或者代码块的内容

        # 循环结束后将最后的所有剩下的行刷入sections
        _flush_section()

        return sections, title_count, len(lines)