from processor.import_processor.base import BaseNode
from processor.import_processor.state import ImportGraphState


class NodeEntry(BaseNode):
    """
    入口节点：任务分发
    走完返回ImportGraphState
    """

    name = "node_entry"

    def process(self, state: ImportGraphState):
        print("node_entry...校验和判断传入参数...，入口节点功能")

        return state