from processor.import_processor.base import BaseNode
from processor.import_processor.state import ImportGraphState
from utils.milvus_utils import get_milvus_client


class NodeImportMilvus(BaseNode):
    """
    导入向量库节点：数据持久化
    """

    name = "node_import_milvus"

    def process(self, state: ImportGraphState):
        print("node_import_milvus...导入milvus节点...")
        # 1 参数校验
        chunk_json_data,vector_dimension = self._step_1_check_input(state)
        print("vector_dimension")

        #集合准备
        milvus_client = self._step_2_preare_cllection(vector_dimension)

        self._step_3clean_old_data(milvus_client,chunk_json_data)

        updated_chunks = self._step_4_insert_data(milvus_client,chunk_json_data)


        return state

    def _step_1_check_input(self, state):
        chunks = state["chunks"]
        if not chunks:
            raise  Exception("chunks is None")
        if isinstance(chunks[0],dict):
            raise Exception("chunks is a dict")
        vector_dimension =len(chunks[o]["dense_vector"])
        return chunks,vector_dimension

    def _step_2_preare_cllection(self, vector_dimension):
        milvues_client = get_milvus_client()
        pass

