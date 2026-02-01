# 导入必要的标准库
import os
import logging
import asyncio
from functools import partial

# 从lightrag库中导入LightRAG类和QueryParam类
from lightrag import LightRAG, QueryParam
# 从lightrag.llm.zhipu模块中导入智普大模型的文本生成和嵌入函数
from lightrag.llm.zhipu import zhipu_complete, zhipu_embedding
# 从lightrag.utils模块中导入EmbeddingFunc类，用于定义嵌入函数
from lightrag.utils import EmbeddingFunc
# 从lightrag.kg.shared_storage模块中导入初始化管道状态的函数
from lightrag.kg.shared_storage import initialize_pipeline_status
# 从chunking模块导入分块函数
from lightrag.operate import chunking_by_token_size
from lightrag.chunking.semantic_chunker import semantic_chunking

# 设置工作目录
WORKING_DIR = "./dickens_semantic"

# 分块方法选择: 'semantic' 或 'token' (默认为 'token')
CHUNKING_METHOD = "semantic"  # 修改为 'token' 使用原来的固定长度分块

# 配置日志记录，设置日志格式和日志级别为INFO
logging.basicConfig(format="%(levelname)s:%(message)s", level=logging.INFO)

# 如果工作目录不存在，则创建该目录
if not os.path.exists(WORKING_DIR):
    os.mkdir(WORKING_DIR)
    
# 设置智普大模型的API密钥
os.environ["ZHIPUAI_API_KEY"] = "62f3d05f2b004752831a9b62041cbde4.JEFrRjm0kd5mnPsn"

# 获取环境变量中的API密钥
api_key = os.environ.get("ZHIPUAI_API_KEY")
# 如果API密钥未设置，则抛出异常提示用户设置API密钥
if api_key is None:
    raise Exception("Please set ZHIPU_API_KEY in your environment")

# 定义一个异步函数，用于初始化LightRAG实例
async def initialize_rag():
    # 根据CHUNKING_METHOD选择分块函数
    if CHUNKING_METHOD == "semantic":
        # 使用语义分块，可通过partial自定义参数
        chunking_func = partial(
            semantic_chunking,
            # chunk_token_size=1200,      # 块的最大token数
            min_chunk_tokens=200,       # 块的最小token数
            similarity_threshold=0.75,  # 语义相似度阈值
        )
        logging.info("使用语义分块方法 (semantic_chunking)")
    else:
        # 使用原来的固定长度分块
        chunking_func = chunking_by_token_size
        logging.info("使用固定长度分块方法 (chunking_by_token_size)")
    
    # 创建LightRAG实例
    rag = LightRAG(
        working_dir=WORKING_DIR,  # 设置工作目录
        llm_model_func=zhipu_complete,  # 设置使用的语言模型函数
        llm_model_name="glm-4-flashx",  # 设置使用的语言模型名称
        llm_model_max_async=4,  # 设置最大异步请求数
        summary_context_size=30000,  # 设置模型处理的最大token数量
        chunking_func=chunking_func,  # 注入分块函数
        # 设置嵌入函数
        embedding_func=EmbeddingFunc(
            embedding_dim=2048,  # 设置嵌入向量的维度
            max_token_size=8192,  # 设置模型处理的最大token数量
            func=zhipu_embedding.func,  # 传入未封装的底层函数
        ),
    )

    # 初始化存储系统
    await rag.initialize_storages()
    # 初始化管道状态
    await initialize_pipeline_status()

    # 返回初始化好的LightRAG实例
    return rag

# 定义主函数
def main():
    # 使用异步事件循环初始化LightRAG实例
    rag = asyncio.run(initialize_rag())

    # 读取本地文本文件并将其内容插入到LightRAG中
    with open("./lightrag/chunking/test_documents.txt", "r", encoding="utf-8") as f:
        rag.insert(f.read())

    # # 使用不同的查询模式进行检索并打印结果
    # # 朴素检索：基础查询模式
    # print(
    #     rag.query(
    #         "What are the top themes in this story?", param=QueryParam(mode="naive")
    #     )
    # )

    # 局部检索：局部检索模式，仅查找与输入相关的区域
    print(
        rag.query(
            "What are the top themes in this story?", param=QueryParam(mode="local")
        )
    )

    # 全局检索：全局检索模式，扩展到整个知识图谱的关系
    print(
        rag.query(
            "What are the top themes in this story?", param=QueryParam(mode="global")
        )
    )

    # # 混合检索：混合模式，结合局部与全局信息
    # print(
    #     rag.query(
    #         "What are the top themes in this story?", param=QueryParam(mode="hybrid")
    #     )
    # )

# 如果当前模块是主模块，则调用主函数
if __name__ == "__main__":
    main()