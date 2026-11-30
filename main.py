"""Confluence 文档同步、Milvus 向量检索与 RAG 问答服务。

模块包含四个主要职责：
1. 从环境变量加载服务配置；
2. 管理 Milvus 数据库、集合及文档向量；
3. 拉取并清洗 Confluence 页面；
4. 通过 FastAPI 暴露健康检查和 RAG 问答接口。
"""

import hashlib
import logging
import os
import random
import threading
import time
from datetime import datetime
from typing import Any, Dict, Iterator, List, Optional

import html2text
import requests
import torch
import uvicorn
from apscheduler.schedulers.background import BackgroundScheduler
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from fastapi import FastAPI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from pydantic import BaseModel, Field, field_validator
from pymilvus import AnnSearchRequest, DataType, Function, FunctionType, MilvusClient
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# 先加载 .env，再读取下方配置项。
load_dotenv()

# 日志必须在解析环境变量前完成初始化。这样即使某个整数配置格式错误，
# get_env_int 也可以安全地记录警告并回退到默认值。
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# 集中管理默认值和算法参数，避免类与初始化代码中散落魔法数字。
DEFAULT_MILVUS_DATABASE = "datalex"
DEFAULT_MILVUS_COLLECTION = "confluence_docs"
DEFAULT_EMBEDDING_MODEL = "mxbai-embed-large-v1"
DEFAULT_EMBEDDING_BATCH_SIZE = 4
DEFAULT_CONFLUENCE_BATCH_COUNT = 50
DEFAULT_CHUNK_SIZE = 256
DEFAULT_CHUNK_OVERLAP = 40
DEFAULT_INSERT_BATCH_SIZE = 10
DEFAULT_SEARCH_LIMIT = 3
MAX_SEARCH_LIMIT = 50
HYBRID_SEARCH_CANDIDATE_MULTIPLIER = 3
HYBRID_SEARCH_SPARSE_DROP_RATIO = 0.2
HYBRID_SEARCH_RRF_K = 100
DEFAULT_LOAD_TIMEOUT_SECONDS = 60
DEFAULT_CONFLUENCE_PAGE_LIMIT = 20
DEFAULT_CONFLUENCE_PAGE_DELAY_SECONDS = 15
EMBEDDING_MAX_RETRIES = 3
MAX_DOCUMENT_CHUNKS_QUERY = 16384

app = FastAPI(title="Datalex DOC + Milvus API")


def get_env_int(name: str, default: int) -> int:
    """读取整数环境变量；变量缺失或格式非法时返回默认值。"""
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw.strip())
    except (ValueError, TypeError):
        logger.warning("环境变量 %s 值「%s」不是合法整数，使用默认 %s", name, raw, default)
        return default


# ====================== 1. 从环境变量读取配置 =====================
# Milvus
MILVUS_URI = os.getenv("MILVUS_URI", "http://127.0.0.1:19530")
MILVUS_DATABASE = os.getenv("MILVUS_DATABASE", DEFAULT_MILVUS_DATABASE)
MILVUS_COLLECTION = os.getenv("MILVUS_COLLECTION", DEFAULT_MILVUS_COLLECTION)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
# 维度由模型决定；如果显式配置，则在启动时校验，而不是截断向量。
CONFIGURED_EMBEDDING_DIM = os.getenv("EMBEDDING_DIM")
EMBEDDING_BATCH_SIZE = get_env_int(
    "EMBEDDING_BATCH_SIZE", DEFAULT_EMBEDDING_BATCH_SIZE
)
CHUNK_SIZE = get_env_int("CHUNK_SIZE", DEFAULT_CHUNK_SIZE)
CHUNK_OVERLAP = get_env_int("CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP)

# Confluence
CONFLUENCE_URL = os.getenv("CONFLUENCE_URL", "https://confluence.confluence.datalex.com/wiki")
CONFLUENCE_COOKIE = os.getenv("CONFLUENCE_COOKIE", "")
CONFLUENCE_SPACE_KEYS = os.getenv("CONFLUENCE_SPACE_KEYS", "")
CONFLUENCE_BATCH_COUNT = get_env_int(
    "CONFLUENCE_BATCH_COUNT", DEFAULT_CONFLUENCE_BATCH_COUNT
)

# DeepSeek（兼容 OpenAI Chat Completions API）
DEEPSEEK_BASE_URL = (
    os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com"
)
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL") or "deepseek-chat"

# ====================== 2. 初始化客户端和模型 =====================
def create_embedding_model(model_name: str) -> SentenceTransformer:
    """根据可用设备，以适合该设备的数据类型加载嵌入模型。

    CPU 上强制使用 FP32，避免大型 Transformer 以 FP16 运行时出现严重的
    性能下降；CUDA 上继续使用吞吐量更高、显存占用更低的 FP16。
    """
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    model_dtype = torch.float16 if use_cuda else torch.float32

    logger.info(
        "加载嵌入模型: model=%s, device=%s, dtype=%s",
        model_name,
        device,
        model_dtype,
    )
    return SentenceTransformer(
        model_name,
        device=device,
        model_kwargs={"dtype": model_dtype},
    )


def resolve_embedding_dim(model: SentenceTransformer, configured: Optional[str]) -> int:
    """以模型输出维度为准，在创建集合或开始同步前拒绝不一致的配置。"""
    dim = model.get_sentence_embedding_dimension()
    if dim is None or dim <= 0:
        raise ValueError("无法确定嵌入模型的输出维度")
    if configured is not None and int(configured) != dim:
        raise ValueError(f"EMBEDDING_DIM={configured} 与模型输出维度 {dim} 不一致")
    return dim


def create_deepseek_client(
    base_url: str,
    api_key: Optional[str],
) -> OpenAI:
    """创建 DeepSeek 的 OpenAI 兼容客户端。"""
    if not api_key:
        raise ValueError("环境变量 DEEPSEEK_API_KEY 不能为空")

    logger.info(
        "初始化 DeepSeek 客户端: base_url=%s, model=%s",
        base_url,
        DEEPSEEK_MODEL,
    )
    return OpenAI(
        base_url=base_url,
        api_key=api_key,
    )


# 这些对象由各管理类共享，避免每次请求重复加载连接和模型。
client = MilvusClient(uri=MILVUS_URI, timeout=30)
embedding_model = create_embedding_model(EMBEDDING_MODEL)
deepseek_client = create_deepseek_client(
    DEEPSEEK_BASE_URL,
    DEEPSEEK_API_KEY,
)

# 非阻塞锁用于阻止初始同步与定时同步并发执行。
_sync_lock = threading.Lock()


# ====================== 3. Milvus 数据库管理 =====================
class MilvusDatabaseManager:
    """封装 Milvus 数据库的创建、查询和删除操作。"""

    def __init__(self, milvus_client: MilvusClient) -> None:
        """初始化管理器。

        Args:
            milvus_client: 已建立连接的 Milvus 客户端。
        """
        self.milvus_client = milvus_client

    def create_milvus_database(
        self, db_name: str = DEFAULT_MILVUS_DATABASE
    ) -> bool:
        """创建数据库，并在创建后验证数据库是否存在。

        Args:
            db_name: 要创建的数据库名称。

        Returns:
            创建成功或数据库已存在时返回 ``True``，否则返回 ``False``。
        """

        try:
            logger.info("开始创建Milvus数据库...")

            # 验证数据库名称
            if not db_name or not isinstance(db_name, str):
                raise ValueError("数据库名称不能为空且必须是字符串类型")

            # 数据库名称格式验证（只允许字母、数字、下划线，且不能以数字开头）
            if not db_name.replace('_', '').replace('-', '').isalnum():
                raise ValueError("数据库名称只能包含字母、数字、下划线和连字符")

            if db_name[0].isdigit():
                raise ValueError("数据库名称不能以数字开头")

            logger.info(f"数据库名称: {db_name}校验成功")

            # 1、检查数据库是否已存在
            logger.info("检查数据库是否已存在...")
            existing_databases = self.milvus_client.list_databases()

            if db_name in existing_databases:
                logger.warning(f"数据库 '{db_name}' 已存在，跳过创建")
                return True

            # 2、创建数据库
            logger.info(f"正在创建数据库: {db_name}")
            self.milvus_client.create_database(db_name=db_name)
            logger.info(f"数据库 '{db_name}' 创建成功")

            # 3、验证数据库是否创建成功
            logger.info("验证数据库创建结果...")
            updated_databases = self.milvus_client.list_databases()

            if db_name not in updated_databases:
                raise RuntimeError(f"数据库 '{db_name}' 创建失败，未在数据库列表中找到")

            # 4、查询并显示数据库列表
            logger.info("查询当前所有数据库...")
            databases = self.milvus_client.list_databases()
            logger.info(f"当前数据库列表: {databases}")

            return True

        except ConnectionError as e:
            logger.error(f"连接错误: {e}")
            return False

        except ValueError as e:
            logger.error(f"参数错误: {e}")
            return False

        except RuntimeError as e:
            logger.error(f"运行时错误: {e}")
            return False

        except Exception as e:
            logger.error(f"未知错误: {e}")
            return False

    def list_databases_safely(self) -> Optional[List[str]]:
        """
        安全地列出所有数据库

        Returns:
            Optional[List[str]]: 数据库列表，失败时返回None
        """
        try:
            logger.info(f"正在获取数据库列表")
            databases = self.milvus_client.list_databases()
            logger.info(f"成功获取数据库列表: {databases}")
            return databases
        except Exception as e:
            logger.error(f"获取数据库列表失败: {e}")
            return None

    def check_database_exists(self, db_name: str) -> bool:
        """
        检查指定数据库是否存在

        Args:
            db_name: 数据库名称

        Returns:
            bool: 数据库是否存在
        """
        try:
            databases = self.list_databases_safely()
            if databases is None:
                return False
            return db_name in databases
        except Exception as e:
            logger.error(f"检查数据库存在性时出错: {e}")
            return False

    def delete_database_safely(self, db_name: str) -> bool:
        """
        安全地删除数据库

        Args:
            db_name: 要删除的数据库名称

        Returns:
            bool: 操作是否成功
        """
        try:
            logger.info(f"正在删除数据库: {db_name}")

            # 检查数据库是否存在
            if not self.check_database_exists(db_name):
                logger.warning(f"数据库 '{db_name}' 不存在，无需删除")
                return True

            # 删除数据库
            self.milvus_client.drop_database(db_name=db_name)
            logger.info(f"数据库 '{db_name}' 删除成功")
            return True

        except Exception as e:
            logger.error(f"删除数据库失败: {e}")
            return False


# ====================== 4. Milvus 集合管理 =====================
class MilvusCollectionManager:
    """负责创建 Milvus 集合的 Schema、索引，并查询集合状态。"""

    def __init__(
        self,
        milvus_client: MilvusClient,
        dim: int,
    ) -> None:
        """初始化集合管理器。

        Args:
            milvus_client: 已建立连接的 Milvus 客户端。
            dim: 密集向量的维度，必须与嵌入模型输出维度一致。
        """
        self.milvus_client = milvus_client
        self.dim = dim

    def create_schema(self) -> Optional[Any]:
        """创建包含元数据、密集向量和稀疏向量字段的 Schema。

        Returns:
            创建成功时返回 Schema；失败时返回 ``None``。
        """
        try:
            logger.info("开始创建Schema定义...")

            # 定义schema，启用动态字段支持
            schema = MilvusClient.create_schema(enable_dynamic_field=True)

            # === 字段定义 ===
            logger.info("添加字段定义...")

            # 主键字段：文档块ID（自动生成）
            schema.add_field(
                field_name="id",
                datatype=DataType.INT64,
                auto_id=True,
                is_primary=True,
                description="文档块id"
            )

            # 原始文档信息字段
            schema.add_field(
                field_name="docId",
                datatype=DataType.VARCHAR,
                max_length=100,
                description="原始文档唯一标识"
            )
            schema.add_field(
                field_name="chunk_index",
                datatype=DataType.INT64,
                description="文档块在原文档中的序号"
            )

            # 文章标题字段 支持稀疏向量全文搜索
            analyzer_params = {"type": "chinese"}
            schema.add_field(
                field_name="title",
                datatype=DataType.VARCHAR,
                max_length=1000,
                analyzer_params=analyzer_params,
                enable_match=True,
                enable_analyzer=True,
                description="文章标题"
            )
            schema.add_field(
                field_name="title_sparse",
                datatype=DataType.SPARSE_FLOAT_VECTOR,
                description="文章标题的稀疏嵌入由内置BM25函数自动生成"
            )

            # 其他元数据字段
            schema.add_field(
                field_name="link",
                datatype=DataType.VARCHAR,
                max_length=500,
                description="文章原始链接地址"
            )
            schema.add_field(
                field_name="pubDate",
                datatype=DataType.VARCHAR,
                max_length=100,
                description="发布时间"
            )
            schema.add_field(
                field_name="pubAuthor",
                datatype=DataType.VARCHAR,
                max_length=100,
                description="发布者"
            )
            # 同步元数据用于判断页面是否发生变化。nullable=True 兼容缺少
            # Confluence 版本信息的外部文档。
            schema.add_field(
                field_name="version",
                datatype=DataType.INT64,
                nullable=True,
                description="Confluence 页面版本号",
            )
            schema.add_field(
                field_name="updatedAt",
                datatype=DataType.VARCHAR,
                max_length=100,
                nullable=True,
                description="Confluence 页面更新时间",
            )
            schema.add_field(
                field_name="content_hash",
                datatype=DataType.VARCHAR,
                max_length=64,
                nullable=True,
                description="清洗后正文的 SHA-256 哈希",
            )
            schema.add_field(
                field_name="embedding_config_hash",
                datatype=DataType.VARCHAR,
                max_length=64,
                nullable=True,
                description="模型和文本分块配置的 SHA-256 哈希",
            )
            schema.add_field(
                field_name="full_content",
                datatype=DataType.VARCHAR,
                max_length=50000,
                description="原始完整文章内容"
            )

            # 文档块内容字段 支持密集向量语义搜索和稀疏向量关键词搜索
            schema.add_field(
                field_name="content_chunk",
                datatype=DataType.VARCHAR,
                max_length=3000,
                analyzer_params=analyzer_params,
                enable_match=True,
                enable_analyzer=True,
                description="文档内容块"
            )
            schema.add_field(
                field_name="content_dense",
                datatype=DataType.FLOAT_VECTOR,
                dim=self.dim,
                description="文档块的密集向量嵌入"
            )
            schema.add_field(
                field_name="content_sparse",
                datatype=DataType.SPARSE_FLOAT_VECTOR,
                description="文档块的稀疏向量嵌入"
            )

            logger.info("字段定义添加完成")
            return schema

        except Exception as e:
            logger.error(f"创建Schema失败: {e}")
            return None

    @staticmethod
    def add_bm25_functions(schema: Any) -> bool:
        """
        为Schema添加BM25函数

        Args:
            schema: Schema对象

        Returns:
            bool: 操作是否成功
        """
        try:
            logger.info("添加BM25函数定义...")

            # 定义标题BM25函数
            title_bm25_function = Function(
                name="title_bm25_emb",
                input_field_names=["title"],
                output_field_names=["title_sparse"],
                function_type=FunctionType.BM25,
            )

            # 定义内容BM25函数
            content_bm25_function = Function(
                name="content_bm25_emb",
                input_field_names=["content_chunk"],
                output_field_names=["content_sparse"],
                function_type=FunctionType.BM25,
            )

            # 将函数添加到schema
            schema.add_function(title_bm25_function)
            schema.add_function(content_bm25_function)

            logger.info("BM25函数添加完成")
            return True

        except Exception as e:
            logger.error(f"添加BM25函数失败: {e}")
            return False

    def create_index_params(self) -> Optional[Any]:
        """
        创建索引参数配置

        Returns:
            Optional[Any]: 索引参数对象，失败时返回None
        """
        try:
            logger.info("开始创建索引参数...")

            # 创建索引参数对象
            index_params = self.milvus_client.prepare_index_params()

            # 主键索引
            index_params.add_index(
                field_name="id",
                index_type="AUTOINDEX"
            )
            logger.info("添加主键索引")

            # 文档ID索引，便于查询同一文档的所有块
            index_params.add_index(
                field_name="docId",
                index_type="AUTOINDEX"
            )
            logger.info("添加文档ID索引")

            # 稀疏向量索引 - 标题
            index_params.add_index(
                field_name="title_sparse",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="BM25",
                params={
                    "inverted_index_algo": "DAAT_MAXSCORE",  # 算法选择
                    "bm25_k1": 1.2,  # 词频饱和度控制参数
                    "bm25_b": 0.75  # 文档长度归一化参数
                }
            )
            logger.info("添加标题稀疏向量索引")

            # 稀疏向量索引 - 内容
            index_params.add_index(
                field_name="content_sparse",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="BM25",
                params={
                    "inverted_index_algo": "DAAT_MAXSCORE",
                    "bm25_k1": 1.2,
                    "bm25_b": 0.75
                }
            )
            logger.info("添加内容稀疏向量索引")

            # 密集向量索引
            index_params.add_index(
                field_name="content_dense",
                index_type="AUTOINDEX",
                metric_type="COSINE"  # 使用余弦相似度
            )
            logger.info("添加密集向量索引")

            logger.info("索引参数创建完成")
            return index_params

        except Exception as e:
            logger.error(f"创建索引参数失败: {e}")
            return None

    def create_collection(
        self,
        collection_name: str = "my_collection_demo_chunked",
        drop_existing: bool = True,
        wait_for_load: bool = True,
        load_timeout: int = DEFAULT_LOAD_TIMEOUT_SECONDS,
    ) -> bool:
        """创建集合，并按需等待集合加载完成。

        Args:
            collection_name: 要创建的集合名称。
            drop_existing: 同名集合存在时是否先删除该集合。
            wait_for_load: 创建后是否轮询等待集合完成加载。
            load_timeout: 等待加载的最长秒数。

        Returns:
            操作成功时返回 ``True``，发生异常时返回 ``False``。
        """
        try:
            logger.info(f"开始创建集合: {collection_name}")

            # 验证集合名称
            if not collection_name or not isinstance(collection_name, str):
                raise ValueError("集合名称不能为空且必须是字符串类型")

            # 集合名称格式验证
            if not collection_name.replace('_', '').replace('-', '').isalnum():
                raise ValueError("集合名称只能包含字母、数字、下划线和连字符")

            # 检查集合是否已存在
            if self.milvus_client.has_collection(collection_name):
                if drop_existing:
                    logger.warning(f"集合 '{collection_name}' 已存在，正在删除...")
                    self.milvus_client.drop_collection(collection_name)
                    logger.info(f"集合 '{collection_name}' 删除成功")
                    # 等待一段时间确保删除完成
                    time.sleep(2)
                else:
                    logger.warning(f"集合 '{collection_name}' 已存在，跳过创建")
                    return True

            # 创建Schema
            schema = self.create_schema()
            if schema is None:
                raise RuntimeError("Schema创建失败")

            # 添加BM25函数
            if not MilvusCollectionManager.add_bm25_functions(schema):
                raise RuntimeError("BM25函数添加失败")

            # 创建索引参数
            index_params = self.create_index_params()
            if index_params is None:
                raise RuntimeError("索引参数创建失败")

            # 创建集合
            logger.info(f"正在创建集合 '{collection_name}'...")
            self.milvus_client.create_collection(
                collection_name=collection_name,
                schema=schema,
                index_params=index_params
            )
            logger.info(f"集合 '{collection_name}' 创建成功")

            # 等待集合加载完成
            if wait_for_load:
                logger.info("等待集合加载完成...")
                start_time = time.time()

                while time.time() - start_time < load_timeout:
                    try:
                        load_state = self.milvus_client.get_load_state(
                            collection_name=collection_name
                        )
                        # logger.info(f"集合当前状态:{load_state['state'].name}")
                        if load_state['state'].name == 'Loaded':
                            logger.info("集合加载完成")
                            break
                        elif load_state['state'].name == 'Loading':
                            logger.info("集合正在加载中...")
                            time.sleep(2)
                        else:
                            logger.warning(f"集合加载状态异常: {load_state}")
                            time.sleep(2)
                    except Exception as e:
                        logger.warning(f"获取加载状态时出错: {e}")
                        time.sleep(2)
                else:
                    logger.warning(f"集合加载超时（{load_timeout}秒）")

            return True

        except Exception as e:
            logger.error(f"创建集合失败: {e}")
            return False

    def get_collection_info(self, collection_name: str) -> Optional[Dict[str, Any]]:
        """
        获取集合的详细信息

        Args:
            collection_name: 集合名称

        Returns:
            Optional[Dict[str, Any]]: 集合信息，失败时返回None
        """
        try:
            logger.info(f"获取集合 '{collection_name}' 的信息...")

            # 检查集合是否存在
            if not self.milvus_client.has_collection(collection_name):
                logger.error(f"集合 '{collection_name}' 不存在")
                return None

            # 获取集合状态
            load_state = self.milvus_client.get_load_state(collection_name=collection_name)

            # 获取集合详细信息
            collection_info = self.milvus_client.describe_collection(
                collection_name=collection_name
            )

            # 获取集合统计信息
            try:
                stats = self.milvus_client.get_collection_stats(collection_name=collection_name)
            except Exception as e:
                logger.warning(f"获取集合统计信息失败: {e}")
                stats = None

            info = {
                "load_state": load_state,
                "collection_info": collection_info,
                "stats": stats
            }
            logger.info(f"集合信息获取成功: {info}")
            return info
        except Exception as e:
            logger.error(f"获取集合信息失败: {e}")
            return None


# ====================== 5. 文本分块与向量写入 =====================
class MilvusDataInsertManager:
    """负责文档校验、token 分块、向量生成及 Milvus 批量写入。"""

    def __init__(
        self,
        milvus_client: MilvusClient,
        embedding_model: SentenceTransformer,
        *,
        dim: int,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        embedding_batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
    ) -> None:
        """初始化数据写入管理器。

        Args:
            milvus_client: 已建立连接的 Milvus 客户端。
            embedding_model: 用于生成密集向量的嵌入模型。
            chunk_size: 每个文本块的最大 token 数。
            chunk_overlap: 相邻文本块之间重叠的 token 数。
            dim: 嵌入向量维度，用于校验模型输出。
            embedding_batch_size: 单次模型前向计算的文本块数量。
            embedding_model_name: 当前嵌入模型名称，用于生成配置指纹。
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size 必须大于 0")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap 不能小于 0")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap 必须小于 chunk_size")
        if embedding_batch_size <= 0:
            raise ValueError("embedding_batch_size 必须大于 0")

        self.milvus_client = milvus_client
        self.dim = dim
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embedding_batch_size = embedding_batch_size
        embedding_config = (
            f"model={embedding_model_name}|dim={dim}|"
            f"chunk_size={chunk_size}|chunk_overlap={chunk_overlap}"
        )
        self.embedding_config_hash = hashlib.sha256(
            embedding_config.encode("utf-8")
        ).hexdigest()
        logger.info(
            "初始化文档分块: chunk_size=%s, chunk_overlap=%s, config_hash=%s",
            chunk_size,
            chunk_overlap,
            self.embedding_config_hash[:12],
        )
        self.embedding_model = embedding_model
        self.text_splitter = RecursiveCharacterTextSplitter(
            # length_function 使用 token 计数，因此这里的单位不是字符。
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=self.token_len,
            separators=["\n\n", "\n", ". ", " ", ""],
            keep_separator=True,
            is_separator_regex=False,
        )

    def token_len(self, text: str) -> int:
        """使用实际编码模型的分词器计数，不将特殊 token 计入正文。"""
        return len(self.embedding_model.tokenizer.encode(
            text, add_special_tokens=False, verbose=False,
        ))

    def emb_texts(
        self,
        texts: List[str],
        max_retries: int = EMBEDDING_MAX_RETRIES,
    ) -> List[Optional[List[float]]]:
        """批量生成归一化向量，无法生成的文本返回 ``None``。

        每个批次先按指数退避重试。重试耗尽后将批次拆半继续处理，直到
        定位到单个失败文本。失败文本不会生成零向量或随机向量。
        """
        if not texts:
            return []
        if max_retries <= 0:
            raise ValueError("max_retries 必须大于 0")

        embeddings: List[Optional[List[float]]] = [None] * len(texts)
        valid_items = [
            (index, text)
            for index, text in enumerate(texts)
            if isinstance(text, str) and text
        ]

        invalid_count = len(texts) - len(valid_items)
        if invalid_count:
            logger.error("%s 个输入文本为空或非字符串，跳过向量生成", invalid_count)

        def encode_items(items: List[tuple[int, str]]) -> None:
            """重试一个批次，失败后递归拆分以隔离异常文本。"""
            indices = [item[0] for item in items]
            batch_texts = [item[1] for item in items]
            last_error: Optional[Exception] = None

            for attempt in range(max_retries):
                try:
                    logger.debug(
                        "批量生成 %s 个嵌入向量，模型批大小=%s（尝试 %s/%s）",
                        len(batch_texts),
                        self.embedding_batch_size,
                        attempt + 1,
                        max_retries,
                    )
                    encoded = self.embedding_model.encode(
                        batch_texts,
                        # mxbai 的文档提示为空，保持已有文档向量的编码方式。
                        prompt_name="passage" if self.embedding_model.prompts.get("passage") else None,
                        batch_size=self.embedding_batch_size,
                        convert_to_numpy=True,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    ).tolist()

                    if len(encoded) != len(indices):
                        raise RuntimeError(
                            "嵌入模型返回的向量数量与输入文本数量不一致"
                        )
                    if any(len(vector) != self.dim for vector in encoded):
                        raise RuntimeError(
                            f"嵌入模型返回的向量维度不是 {self.dim}"
                        )

                    for index, vector in zip(indices, encoded):
                        embeddings[index] = vector
                    logger.debug("成功批量生成 %s 个嵌入向量", len(encoded))
                    return

                except Exception as e:
                    last_error = e
                    logger.warning(
                        "批量生成嵌入向量失败（尝试 %s/%s）: %s",
                        attempt + 1,
                        max_retries,
                        e,
                    )
                    if attempt < max_retries - 1:
                        wait_time = (2 ** attempt) + random.uniform(0, 1)
                        logger.info("等待 %.2f 秒后重试...", wait_time)
                        time.sleep(wait_time)

            if len(items) == 1:
                logger.error(
                    "文本块向量生成最终失败，已跳过该块: index=%s, error=%s",
                    indices[0],
                    last_error,
                )
                return

            midpoint = len(items) // 2
            logger.warning(
                "嵌入批次连续失败，将 %s 个文本拆分后重试",
                len(items),
            )
            encode_items(items[:midpoint])
            encode_items(items[midpoint:])

        if valid_items:
            encode_items(valid_items)
        return embeddings

    def emb_text(
        self, text: str, max_retries: int = EMBEDDING_MAX_RETRIES
    ) -> List[float]:
        """生成单条文本向量，失败时抛出异常而不是返回伪造向量。"""
        embedding = self.emb_texts([text], max_retries=max_retries)[0]
        if embedding is None:
            raise RuntimeError("文本向量生成失败")
        return embedding

    def split_text_into_chunks(self, text: str) -> List[str]:
        """按配置的 token 大小和重叠量切分文本。"""
        chunks = self.text_splitter.split_text(text)
        logger.debug(f"文本分割完成，共生成 {len(chunks)} 个块")
        return chunks

    @staticmethod
    def validate_document(doc_data: Dict[str, Any], doc_idx: int) -> bool:
        """验证单篇文档的必填字段、字段类型和长度。

        Args:
            doc_data: Confluence 页面转换后的文档字典。
            doc_idx: 文档在当前批次中的索引，用于错误日志定位。

        Returns:
            文档满足写入要求时返回 ``True``。
        """
        try:
            # 只有影响文档身份和向量内容的字段是必填项。链接、时间和
            # 作者属于可选元数据，缺失时由解析层规范化为空字符串。
            required_fields = ["docId", "title", "content"]

            for field in required_fields:
                if field not in doc_data:
                    logger.error(f"文档 {doc_idx} 缺少必需字段: {field}")
                    return False

                if not doc_data[field]:
                    logger.warning(f"文档 {doc_idx} 的字段 {field} 为空")
                    return False

            # 验证字段类型和长度
            if not isinstance(doc_data['docId'], str) or len(doc_data['docId']) > 100:
                logger.error(f"文档 {doc_idx} 的docId无效")
                return False

            if not isinstance(doc_data['title'], str) or len(doc_data['title']) > 1000:
                logger.error(f"文档 {doc_idx} 的title无效")
                return False

            if not isinstance(doc_data['content'], str):
                logger.error(f"文档 {doc_idx} 的content无效")
                return False

            return True

        except Exception as e:
            logger.error(f"验证文档 {doc_idx} 时出错: {e}")
            return False

    def batch_insert_documents_with_chunks(
        self,
        collection_name: str,
        documents: List[Dict[str, Any]],
        batch_size: int = DEFAULT_INSERT_BATCH_SIZE,
    ) -> Dict[str, Any]:
        """将文档切分为向量块，并按批次写入指定集合。

        Args:
            collection_name: 目标 Milvus 集合名称。
            documents: 待处理的结构化文档列表。
            batch_size: 每次提交给 Milvus 的文档块数量。

        Returns:
            包含文档数、块数、失败项和总体状态的统计字典。
        """
        try:
            # 参数验证
            if not collection_name or not isinstance(collection_name, str):
                raise ValueError("集合名称不能为空且必须是字符串类型")

            if not documents or not isinstance(documents, list):
                logger.warning("没有文档需要插入")
                return {"total_documents": 0, "total_chunks": 0, "success": True}

            if batch_size <= 0:
                raise ValueError("batch_size必须大于0")

            # 检查集合是否存在
            if not self.milvus_client.has_collection(collection_name):
                raise ValueError(f"集合 '{collection_name}' 不存在")

            # 先在内存中完成校验、分块和向量生成，再统一按 batch_size 写入。
            all_chunks: List[Dict[str, Any]] = []
            document_stats: Dict[str, int] = {}
            failed_documents: List[int] = []
            failed_document_ids: List[str] = []
            successful_document_ids: List[str] = []

            logger.info(f"开始处理 {len(documents)} 个文档...")

            # 使用进度条处理每个文档
            for doc_idx, doc_data in enumerate(tqdm(documents, desc="处理文档")):
                doc_id = str(doc_data.get("docId", doc_idx))
                try:
                    # 验证文档数据
                    if not MilvusDataInsertManager.validate_document(doc_data, doc_idx):
                        failed_documents.append(doc_idx)
                        failed_document_ids.append(doc_id)
                        continue

                    # 分割内容
                    content_chunks = self.split_text_into_chunks(doc_data['content'])

                    if not content_chunks:
                        logger.warning(f"文档 {doc_data['docId']} 分割后无有效块")
                        failed_documents.append(doc_idx)
                        failed_document_ids.append(doc_id)
                        continue

                    document_stats[doc_data["docId"]] = len(content_chunks)

                    # 一次提交整篇文档的所有块；失败块保持为 None，不会
                    # 使用零向量或随机向量污染集合。
                    dense_vectors = self.emb_texts(content_chunks)
                    failed_chunk_indices = [
                        index
                        for index, vector in enumerate(dense_vectors)
                        if vector is None
                    ]
                    if failed_chunk_indices:
                        logger.error(
                            "文档 %s 有 %s 个块无法生成向量，保留旧版本并跳过写入: %s",
                            doc_id,
                            len(failed_chunk_indices),
                            failed_chunk_indices,
                        )
                        failed_documents.append(doc_idx)
                        failed_document_ids.append(doc_id)
                        continue

                    # 先记住文档写入前的位置。如果构建任一块失败，移除该
                    # 文档已构建的块，保证不会写入不完整文档。
                    document_chunk_start = len(all_chunks)
                    document_build_failed = False
                    for chunk_idx, (chunk, dense_vector) in enumerate(
                        zip(content_chunks, dense_vectors)
                    ):
                        try:
                            chunk_data = {
                                "docId": doc_id,
                                "chunk_index": chunk_idx,
                                "title": str(doc_data["title"])[:1000],
                                "link": str(doc_data.get("link") or "")[:500],
                                "pubDate": str(
                                    doc_data.get("pubDate") or ""
                                )[:100],
                                "pubAuthor": str(
                                    doc_data.get("pubAuthor") or ""
                                )[:100],
                                "version": doc_data.get("version"),
                                "updatedAt": (
                                    str(doc_data["updatedAt"])[:100]
                                    if doc_data.get("updatedAt")
                                    else None
                                ),
                                "content_hash": doc_data.get("content_hash"),
                                "embedding_config_hash": (
                                    self.embedding_config_hash
                                ),
                                "content_chunk": chunk[:3000],
                                "content_dense": dense_vector,
                                "full_content": str(doc_data["content"])[:20000],
                            }
                            all_chunks.append(chunk_data)

                        except Exception as e:
                            logger.error(
                                "处理文档 %s 的块 %s 时出错: %s",
                                doc_id,
                                chunk_idx,
                                e,
                            )
                            document_build_failed = True
                            break

                    if document_build_failed:
                        del all_chunks[document_chunk_start:]
                        failed_documents.append(doc_idx)
                        failed_document_ids.append(doc_id)
                        continue

                    successful_document_ids.append(doc_id)
                    logger.debug(
                        "文档 %s 已分割为 %s 个块",
                        doc_id,
                        len(content_chunks),
                    )

                except Exception as e:
                    logger.error(f"处理文档 {doc_idx} 时出错: {e}")
                    failed_documents.append(doc_idx)
                    failed_document_ids.append(doc_id)
                    continue

            if not all_chunks:
                logger.error("没有有效的文档块需要插入")
                return {
                    "total_documents": len(documents),
                    "total_chunks": 0,
                    "inserted_chunks": 0,
                    "inserted_ids": [],
                    "failed_batches": 0,
                    "failed_documents": failed_documents,
                    "failed_document_ids": failed_document_ids,
                    "successful_document_ids": [],
                    "document_stats": document_stats,
                    "write_success": False,
                    "success": False,
                }

            # 批量插入数据
            logger.info(f"开始批量插入 {len(all_chunks)} 个文档块...")

            total_inserted = 0
            inserted_ids: List[int] = []
            failed_batches: List[int] = []

            # 使用进度条分批插入
            for i in tqdm(range(0, len(all_chunks), batch_size), desc="插入数据"):
                batch_data = all_chunks[i:i + batch_size]
                try:
                    logger.info(f"【DEBUG】批次首条向量长度：{len(batch_data[0]['content_dense'])}")
                    insert_result = self.milvus_client.insert(
                        collection_name=collection_name,
                        data=batch_data,
                    )
                    inserted_ids.extend(insert_result.get("ids", []))
                    total_inserted += len(batch_data)
                    logger.info(f"批次 {(i // batch_size) + 1}: 成功插入 {len(batch_data)} 个块")
                except Exception as e:
                    logger.error(f"批次 {(i // batch_size) + 1} 插入失败: {e}")
                    failed_batches.append((i // batch_size) + 1)
                    continue

            logger.info("=== 批量插入完成 ===")
            logger.info(f"处理文档数: {len(documents)}")
            logger.info(f"生成文档块数: {len(all_chunks)}")
            logger.info(f"成功插入块数: {total_inserted}")
            logger.info(f"失败批次数: {len(failed_batches)}")

            logger.info("=== 各文档分块统计 ===")
            for docId, chunk_count in document_stats.items():
                logger.info(f"文档 {docId}: {chunk_count} 个块")

            return {
                "total_documents": len(documents),
                "total_chunks": len(all_chunks),
                "inserted_chunks": total_inserted,
                "inserted_ids": inserted_ids,
                "failed_batches": len(failed_batches),
                "failed_documents": failed_documents,
                "failed_document_ids": failed_document_ids,
                "successful_document_ids": successful_document_ids,
                "document_stats": document_stats,
                "write_success": not failed_batches,
                "success": not failed_batches and not failed_documents,
            }

        except Exception as e:
            logger.error(f"批量插入失败: {e}")
            return {
                "total_documents": len(documents),
                "total_chunks": 0,
                "inserted_chunks": 0,
                "inserted_ids": [],
                "failed_batches": 0,
                "failed_documents": [],
                "failed_document_ids": [],
                "successful_document_ids": [],
                "document_stats": {},
                "write_success": False,
                "success": False,
            }

    @staticmethod
    def _escape_filter_value(value: str) -> str:
        """转义 Milvus 字符串过滤表达式中的特殊字符。"""
        return value.replace("\\", "\\\\").replace('"', '\\"')

    def get_document_records(
        self,
        collection_name: str,
        doc_id: str,
    ) -> List[Dict[str, Any]]:
        """读取一个文档当前存储的全部块及同步元数据。"""
        escaped_doc_id = self._escape_filter_value(str(doc_id))
        return self.milvus_client.query(
            collection_name=collection_name,
            filter=f'docId == "{escaped_doc_id}"',
            output_fields=[
                "id",
                "docId",
                "version",
                "content_hash",
                "embedding_config_hash",
            ],
            limit=MAX_DOCUMENT_CHUNKS_QUERY,
        )

    def _record_matches_document(
        self,
        record: Dict[str, Any],
        document: Dict[str, Any],
    ) -> bool:
        """同时比较索引配置和文档版本，判断记录是否仍然有效。"""
        # 分块大小、重叠量、模型或维度变化时，即使 Confluence 页面没有
        # 修改，也必须重新分块和生成向量。
        if record.get("embedding_config_hash") != self.embedding_config_hash:
            return False

        document_version = document.get("version")
        record_version = record.get("version")
        if document_version is not None and record_version is not None:
            return str(document_version) == str(record_version)

        document_hash = document.get("content_hash")
        record_hash = record.get("content_hash")
        if document_hash and record_hash:
            return document_hash == record_hash
        return False

    def sync_documents_with_chunks(
        self,
        collection_name: str,
        documents: List[Dict[str, Any]],
        batch_size: int = DEFAULT_INSERT_BATCH_SIZE,
    ) -> Dict[str, Any]:
        """仅向量化发生变化的文档，并安全替换旧文档块。

        新块全部插入成功后才删除旧块；插入部分失败时删除本轮已插入的
        新块并保留旧数据，避免同步失败导致线上文档不可检索。
        """
        changed_documents: List[Dict[str, Any]] = []
        old_ids_by_document: Dict[str, List[int]] = {}
        stale_ids: List[int] = []
        skipped_documents = 0
        invalid_documents: List[str] = []
        metadata_failures: List[str] = []

        # 同一页面可能同时出现在多个空间或异常分页结果中。同步前按 docId
        # 去重，避免同一批次重复生成并写入相同文档。
        unique_documents: Dict[str, Dict[str, Any]] = {}
        for document in documents:
            unique_documents[str(document.get("docId", ""))] = document
        duplicate_documents = len(documents) - len(unique_documents)

        for doc_idx, (doc_id, document) in enumerate(
            unique_documents.items()
        ):
            # 无效页面只影响自身，不应导致同批次其他有效页面全部回滚。
            if not self.validate_document(document, doc_idx):
                invalid_documents.append(doc_id)
                continue

            try:
                records = self.get_document_records(collection_name, doc_id)
            except Exception as e:
                logger.error("读取文档 %s 的同步状态失败: %s", doc_id, e)
                metadata_failures.append(doc_id)
                continue

            matching_records = [
                record
                for record in records
                if self._record_matches_document(record, document)
            ]
            if matching_records:
                skipped_documents += 1
                matching_ids = {
                    record.get("id")
                    for record in matching_records
                    if record.get("id") is not None
                }
                stale_ids.extend(
                    record["id"]
                    for record in records
                    if record.get("id") is not None
                    and record.get("id") not in matching_ids
                )
                logger.debug("文档 %s 未变化，跳过向量生成", doc_id)
                continue

            changed_documents.append(document)
            old_ids_by_document[doc_id] = [
                record["id"]
                for record in records
                if record.get("id") is not None
            ]

        # 如果此前删除旧块失败，下一轮会在这里清理同一文档的过期记录。
        if stale_ids:
            try:
                self.milvus_client.delete(
                    collection_name=collection_name,
                    ids=list(dict.fromkeys(stale_ids)),
                )
                logger.info("清理 %s 个过期文档块", len(set(stale_ids)))
            except Exception as e:
                logger.warning("清理过期文档块失败，将在下轮同步重试: %s", e)

        if not changed_documents:
            return {
                "total_documents": len(documents),
                "unique_documents": len(unique_documents),
                "duplicate_documents": duplicate_documents,
                "changed_documents": 0,
                "updated_documents": 0,
                "skipped_documents": skipped_documents,
                "invalid_documents": invalid_documents,
                "metadata_failures": metadata_failures,
                "success": not metadata_failures and not invalid_documents,
            }

        insert_result = self.batch_insert_documents_with_chunks(
            collection_name,
            changed_documents,
            batch_size=batch_size,
        )
        new_ids = insert_result.get("inserted_ids", [])

        # Milvus 写入批次失败时无法确认各文档是否完整，因此回滚本轮
        # 所有新增记录。单个文档的嵌入失败不属于写入失败，其他成功
        # 文档可以继续完成替换。
        if not insert_result.get("write_success"):
            if new_ids:
                try:
                    self.milvus_client.delete(
                        collection_name=collection_name,
                        ids=new_ids,
                    )
                except Exception as e:
                    logger.error("回滚本轮新增文档块失败: %s", e)
            insert_result.update(
                {
                    "unique_documents": len(unique_documents),
                    "duplicate_documents": duplicate_documents,
                    "changed_documents": len(changed_documents),
                    "updated_documents": 0,
                    "skipped_documents": skipped_documents,
                    "invalid_documents": invalid_documents,
                    "metadata_failures": metadata_failures,
                }
            )
            return insert_result

        successful_document_ids = set(
            insert_result.get("successful_document_ids", [])
        )
        old_ids = [
            old_id
            for doc_id in successful_document_ids
            for old_id in old_ids_by_document.get(doc_id, [])
        ]

        # 只删除已经完整生成并成功写入新块的文档旧版本。嵌入失败的
        # 文档没有新数据，其旧版本会继续保留并在下一轮同步重试。
        if old_ids:
            try:
                unique_old_ids = list(dict.fromkeys(old_ids))
                self.milvus_client.delete(
                    collection_name=collection_name,
                    ids=unique_old_ids,
                )
                logger.info("替换并删除 %s 个旧文档块", len(unique_old_ids))
            except Exception as e:
                logger.warning("新文档已写入，但旧文档块删除失败: %s", e)
                insert_result["success"] = False

        insert_result.update(
            {
                "unique_documents": len(unique_documents),
                "duplicate_documents": duplicate_documents,
                "changed_documents": len(changed_documents),
                "updated_documents": len(successful_document_ids),
                "skipped_documents": skipped_documents,
                "invalid_documents": invalid_documents,
                "metadata_failures": metadata_failures,
            }
        )
        if metadata_failures or invalid_documents:
            insert_result["success"] = False
        return insert_result


# ====================== 6. Milvus 混合检索 =====================
class MilvusSearchManager:
    """融合密集向量、标题关键词和正文关键词三路检索结果。"""

    OUTPUT_FIELDS = [
        "docId",
        "chunk_index",
        "title",
        "content_chunk",
        "link",
        "pubAuthor",
    ]

    def __init__(
        self,
        milvus_client: MilvusClient,
        embedding_model: SentenceTransformer,
        collection_name: str,
        database_name: str = "default",
    ) -> None:
        """初始化检索管理器并切换到目标数据库。

        Args:
            milvus_client: 已建立连接的 Milvus 客户端。
            embedding_model: 查询向量使用的嵌入模型。
            collection_name: 要检索的集合名称。
            database_name: 集合所在的 Milvus 数据库名称。
        """
        self.milvus_client = milvus_client
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.milvus_client.use_database(database_name)

        # RRF 只依赖各检索路径中的排名，不直接比较不同度量产生的分数。
        # 这比手动指定权重更适合融合 COSINE 和 BM25 两类异构结果。
        self.ranker = Function(
            name="hybrid_search_rrf",
            input_field_names=[],
            function_type=FunctionType.RERANK,
            params={
                "reranker": "rrf",
                "k": HYBRID_SEARCH_RRF_K,
            },
        )

    def emb_text(self, query: str) -> List[float]:
        """生成归一化查询向量。"""
        return self.embedding_model.encode(
            query,
            prompt_name="query" if self.embedding_model.prompts.get("query") else None,
            convert_to_tensor=False,
            normalize_embeddings=True,
        ).tolist()

    def search(
        self,
        query: str,
        limit: int = DEFAULT_SEARCH_LIMIT,
    ) -> List[List[Dict[str, Any]]]:
        """执行三路混合检索，并通过 RRF 返回统一排序结果。

        检索路径包括正文密集向量、标题 BM25 和正文 BM25。每一路先召回
        ``limit`` 三倍的候选项，再由 RRF 融合并截取最终的 ``limit`` 项。

        Args:
            query: 用户查询文本。
            limit: 最终返回结果的最大数量。

        Returns:
            Milvus 按查询分组返回的混合检索结果。

        Raises:
            ValueError: 查询为空或 ``limit`` 不是正整数。
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("查询文本不能为空")
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("limit 必须是正整数")

        normalized_query = query.strip()
        candidate_limit = limit * HYBRID_SEARCH_CANDIDATE_MULTIPLIER

        # 语义召回适合匹配表达不同但含义相近的正文。
        dense_request = AnnSearchRequest(
            data=[self.emb_text(normalized_query)],
            anns_field="content_dense",
            param={"metric_type": "COSINE"},
            limit=candidate_limit,
        )

        # 标题关键词召回强化主题名称、产品名等高辨识度词语。
        title_sparse_request = AnnSearchRequest(
            data=[normalized_query],
            anns_field="title_sparse",
            param={"drop_ratio_search": HYBRID_SEARCH_SPARSE_DROP_RATIO},
            limit=candidate_limit,
        )

        # 正文关键词召回补足语义向量可能遗漏的精确术语和编号。
        content_sparse_request = AnnSearchRequest(
            data=[normalized_query],
            anns_field="content_sparse",
            param={"drop_ratio_search": HYBRID_SEARCH_SPARSE_DROP_RATIO},
            limit=candidate_limit,
        )

        logger.debug(
            "执行 Milvus 混合检索: query=%r, limit=%s, candidate_limit=%s",
            normalized_query,
            limit,
            candidate_limit,
        )
        return self.milvus_client.hybrid_search(
            collection_name=self.collection_name,
            reqs=[dense_request, title_sparse_request, content_sparse_request],
            ranker=self.ranker,
            limit=limit,
            output_fields=self.OUTPUT_FIELDS,
        )


# ====================== 7. Confluence 页面读取与清洗 =====================
class ConfluenceClient:
    """读取 Confluence 页面，并将 storage HTML 转换为 Markdown。"""

    def __init__(self, base_url: str, cookie: str) -> None:
        """初始化 Confluence 客户端。

        Args:
            base_url: Confluence 实例地址，例如
                ``https://confluence.example.com/wiki``。
            cookie: 调用 Confluence API 所需的认证 Cookie。
        """
        self.base_url = base_url.rstrip("/")
        # expand 决定页面接口同时返回正文、创建历史和版本信息。
        self.expand = "body.storage,history,version"
        self.headers = {
            "Cookie": cookie,
            "X-Atlassian-Token": "no-check",
            "Content-Type": "application/json",
        }
        self.session = requests.Session()

    def get_page_by_id(self, page_id: str) -> Optional[Dict[str, Any]]:
        """根据页面 ID 获取单篇 Confluence 原始数据。"""
        url = f"{self.base_url}/rest/api/content/{page_id}"
        params = {"expand": self.expand}
        resp = self.session.get(url, params=params)
        if resp.status_code != 200:
            print(f"获取pageId={page_id}失败, status={resp.status_code}, resp={resp.text}")
            return None
        return resp.json()

    def get_pages_by_space_key(
        self,
        space_key: str,
        limit: int = DEFAULT_CONFLUENCE_PAGE_LIMIT,
        page_delay: float = DEFAULT_CONFLUENCE_PAGE_DELAY_SECONDS,
    ) -> Iterator[Dict[str, Any]]:
        """分页读取指定空间中的所有页面。

        第一页立即请求；后续页面在 ``page_delay`` 基础上增加 0 到 1 秒
        随机抖动，以降低连续请求触发限流的概率。

        Args:
            space_key: Confluence 空间标识，例如 ``"AI"``。
            limit: 每页请求的页面数量。
            page_delay: 后续分页请求前的基础等待秒数。

        Yields:
            Confluence API 返回的单篇页面原始字典。
        """
        start = 0
        is_first_page = True
        while True:
            # 非第一页请求前等待，并增加 0 到 1 秒随机抖动。
            if not is_first_page:
                sleep_sec = page_delay + random.uniform(0, 1)
                logger.info(f"分页限流等待 {sleep_sec:.2f}s ...")
                time.sleep(sleep_sec)

            url = f"{self.base_url}/rest/api/content"
            params = {
                "spaceKey": space_key,
                "type": "page",
                "expand": self.expand,
                "start": start,
                "limit": limit
            }
            resp = requests.get(url, headers=self.headers, params=params)
            resp.raise_for_status()
            data = resp.json()
            results = data.get("results", [])
            if not results:
                break
            for item in results:
                yield item

            # Confluence 的 size 是本页实际返回条数。必须推进 start，
            # 否则会不断重复读取第一页并造成同一文档重复向量化。
            page_size = data.get("size", len(results))
            if page_size < limit:
                break
            start += page_size
            is_first_page = False

    @staticmethod
    def clean_confluence_html_to_markdown(html: str) -> str:
        """移除 Confluence 宏等噪音元素，并将 storage HTML 转为 Markdown。"""
        if not html:
            return ""
        soup = BeautifulSoup(html, "html.parser")

        # 第一步：移除图片、附件和宏参数等不参与文本检索的元素。
        noise_selector = (
            "ac\\:image, ac\\:structured-macro, "
            "ri\\:attachment, ac\\:parameter"
        )
        for tag in soup.select(noise_selector):
            tag.decompose()

        # 展开宏只移除外层标签，保留其中可检索的正文。
        for tag in soup.select("ac\\:expand"):
            tag.unwrap()

        # 删除不包含文本或子节点的空容器，减少无意义空行。
        for tag in soup.find_all(["div", "span"]):
            if not tag.get_text(strip=True) and not tag.find_all():
                tag.decompose()

        clean_html = str(soup)

        # 第二步：转换为 Markdown。保留链接用于溯源，忽略无法检索的图片。
        markdown_converter = html2text.HTML2Text()
        markdown_converter.ignore_links = False
        markdown_converter.ignore_images = True
        markdown_converter.body_width = 0  # 禁止自动折行，避免产生额外换行符。
        markdown = markdown_converter.handle(clean_html)
        return markdown.strip()

    @staticmethod
    def parse_page(page_raw: Dict[str, Any]) -> Dict[str, Any]:
        """将 Confluence 原始响应转换为后续写入所需的文档结构。"""
        if not page_raw:
            return {}
        history = page_raw.get("history", {})
        version_info = page_raw.get("version", {})
        content_html = page_raw.get("body", {}).get("storage", {}).get("value")
        links = page_raw.get("_links", {})
        source = page_raw.get("_expandable", {}).get("space", {})

        # 哈希基于清洗后的 Markdown，只有真正影响向量内容的变化才会触发
        # 重新切片和嵌入。
        content = ConfluenceClient.clean_confluence_html_to_markdown(content_html)
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        updated_at = version_info.get("when") or history.get(
            "lastUpdated", {}
        ).get("when")

        return {
            "docId": page_raw.get("id"),
            "title": page_raw.get("title"),
            "content": content,
            "link": links.get("webui") or "",
            "pubDate": history.get("createdDate") or "",
            "pubAuthor": (
                history.get("createdBy", {}).get("displayName") or ""
            ),
            "source": source,
            "version": version_info.get("number"),
            "updatedAt": updated_at,
            "content_hash": content_hash,
        }


def load_confluence_docs(insert_manager: MilvusDataInsertManager) -> None:
    """同步所有配置空间的 Confluence 页面到 Milvus。

    此函数同时用于启动时后台线程和 APScheduler 定时任务。非阻塞锁保证
    任一时刻最多执行一轮同步；如果上一轮尚未完成，本轮直接跳过。
    """
    # 尝试获取锁，拿不到直接放弃本次调度
    if not _sync_lock.acquire(blocking=False):
        logger.warning("上一轮Confluence同步任务还在运行，跳过本次调度")
        return

    try:
        logger.info("===== 开始执行 Confluence 文档同步任务 =====")

        # 支持逗号分隔多个空间，并忽略空白项和连续逗号。
        space_keys = [
            key.strip()
            for key in CONFLUENCE_SPACE_KEYS.split(",")
            if key.strip()
        ]

        if not space_keys:
            logger.warning("CONFLUENCE_SPACE_KEYS 为空，直接退出同步")
            return
        batch: List[Dict[str, Any]] = []

        confluence_client = ConfluenceClient(
            base_url=CONFLUENCE_URL,
            cookie=CONFLUENCE_COOKIE
        )

        # 遍历space下所有页面生成器
        for space_key in space_keys:
            for page in confluence_client.get_pages_by_space_key(
                    space_key=space_key,
                    page_delay=1
            ):
                try:
                    doc = ConfluenceClient.parse_page(page)
                    if not doc:
                        logger.warning(f"page_id={page.get('id')} 解析得到空文档，跳过")
                        continue

                    batch.append(doc)
                    logger.debug(f"已加载文档: {doc.get('title')}")

                    # 达到批次大小后先比较版本/正文哈希，仅写入变化文档。
                    if len(batch) >= CONFLUENCE_BATCH_COUNT:
                        sync_result = insert_manager.sync_documents_with_chunks(
                            MILVUS_COLLECTION,
                            batch,
                        )
                        logger.info(
                            "增量同步批次完成: 总数=%s, 变化=%s, 更新=%s, "
                            "跳过=%s, 重复=%s, 无效=%s, 写入块=%s",
                            len(batch),
                            sync_result.get("changed_documents", 0),
                            sync_result.get("updated_documents", 0),
                            sync_result.get("skipped_documents", 0),
                            sync_result.get("duplicate_documents", 0),
                            len(sync_result.get("invalid_documents", [])),
                            sync_result.get("inserted_chunks", 0),
                        )
                        if not sync_result.get("success"):
                            logger.warning(
                                "增量同步批次存在失败: 无效文档=%s, "
                                "嵌入失败文档=%s, 元数据查询失败=%s, "
                                "写入失败批次=%s",
                                sync_result.get("invalid_documents", []),
                                sync_result.get("failed_document_ids", []),
                                sync_result.get("metadata_failures", []),
                                sync_result.get("failed_batches", 0),
                            )
                        batch.clear()

                except Exception as e:
                    logger.exception(f"单篇文档解析/入库异常，page_id={page.get('id', 'unknown')}")
                    continue

            # 当前空间遍历结束后同步不足一个批次的剩余文档。
            if batch:
                sync_result = insert_manager.sync_documents_with_chunks(
                    MILVUS_COLLECTION,
                    batch,
                )
                logger.info(
                    "剩余文档增量同步完成: 总数=%s, 变化=%s, 更新=%s, "
                    "跳过=%s, 重复=%s, 无效=%s, 写入块=%s",
                    len(batch),
                    sync_result.get("changed_documents", 0),
                    sync_result.get("updated_documents", 0),
                    sync_result.get("skipped_documents", 0),
                    sync_result.get("duplicate_documents", 0),
                    len(sync_result.get("invalid_documents", [])),
                    sync_result.get("inserted_chunks", 0),
                )
                if not sync_result.get("success"):
                    logger.warning(
                        "剩余文档增量同步存在失败: 无效文档=%s, "
                        "嵌入失败文档=%s, 元数据查询失败=%s, "
                        "写入失败批次=%s",
                        sync_result.get("invalid_documents", []),
                        sync_result.get("failed_document_ids", []),
                        sync_result.get("metadata_failures", []),
                        sync_result.get("failed_batches", 0),
                    )
                batch.clear()

        logger.info("===== Confluence 文档同步任务执行完成 =====")

    except Exception as e:
        logger.exception("Confluence 同步任务全局异常")
    finally:
        # 必须释放锁！保证下一次调度可以正常进来
        _sync_lock.release()


# ====================== 8. FastAPI 接口 ======================
class QueryRequest(BaseModel):
    """RAG 查询接口的请求体。"""

    question: str = Field(min_length=1, description="用户问题")
    top_k: int = Field(
        default=DEFAULT_SEARCH_LIMIT,
        ge=1,
        le=MAX_SEARCH_LIMIT,
        description="混合检索最终返回的文档块数量",
    )

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        """拒绝只包含空白字符的问题。"""
        if not value.strip():
            raise ValueError("question 不能为空")
        return value


@app.post("/rag/query", summary="RAG问答接口")
def rag_query(req: QueryRequest) -> Dict[str, Any]:
    """通过 Milvus 混合检索构造上下文，并调用大语言模型生成答案。"""
    search_manager = MilvusSearchManager(
        client,
        embedding_model,
        MILVUS_COLLECTION,
        MILVUS_DATABASE,
    )

    # hybrid_search 仍按查询分组返回结果；当前接口每次只提交一条查询。
    responses = search_manager.search(req.question, req.top_k)
    logger.debug("Milvus 混合检索结果: %s", responses)

    context_list: List[str] = []
    retrieval_sources: List[Dict[str, Any]] = []

    # 同时构建给 LLM 使用的文本上下文和给调用方使用的结构化来源信息。
    for hit_group in responses:
        for hit in hit_group:
            entity = hit.get("entity", {})
            title = entity.get("title") or "未知标题"
            content_chunk = entity.get("content_chunk") or ""
            link = entity.get("link") or ""
            source_label = f"{title} | {link}" if link else title

            context_list.append(
                f"【来源：{source_label}】\n{content_chunk}"
            )
            retrieval_sources.append(
                {
                    "id": hit.get("id"),
                    "doc_id": entity.get("docId"),
                    "chunk_index": entity.get("chunk_index"),
                    "title": title,
                    "link": link,
                    "author": entity.get("pubAuthor"),
                    "score": hit.get("distance"),
                }
            )

    context = "\n\n".join(context_list)
    prompt = f"""
            请基于下面的参考文档回答用户问题，如果文档没有相关信息，如实说明。
            参考文档：
            {context}

            用户问题：{req.question}
            """
    # 调用 DeepSeek Chat Completions API 生成最终答案。
    resp = deepseek_client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    answer = resp.choices[0].message.content
    return {
        "question": req.question,
        "retrieval_strategy": "dense_bm25_rrf",
        "retrieval_context": context_list,
        "retrieval_sources": retrieval_sources,
        "answer": answer,
    }


@app.get("/health")
def health_check() -> Dict[str, str]:
    """返回服务状态和当前服务器时间。"""
    return {"status": "ok", "time": str(datetime.now())}


# ====================== 9. 应用初始化与定时任务 ======================
def init() -> None:
    """初始化 Milvus 资源，并启动首次同步和每日定时同步任务。"""
    dim = resolve_embedding_dim(embedding_model, CONFIGURED_EMBEDDING_DIM)

    # 1. 通过列出数据库验证 Milvus 服务连接。
    try:
        client.list_databases()
        logger.info("成功连接到Milvus服务器")
    except Exception as e:
        raise ConnectionError(f"无法连接到Milvus服务器: {e}")

    # 2. 确保目标数据库存在。
    db_manager = MilvusDatabaseManager(client)
    if not db_manager.check_database_exists(MILVUS_DATABASE):
        db_manager.create_milvus_database(MILVUS_DATABASE)

    # 3. 再次验证数据库，并将共享客户端切换到目标数据库。
    if not db_manager.check_database_exists(MILVUS_DATABASE):
        raise ConnectionError(f"无法连接到Milvus数据库: {MILVUS_DATABASE}")
    client.use_database(MILVUS_DATABASE)

    # 4. 仅创建缺失的集合；维度不兼容时保留旧索引，拒绝启动同步。
    collection_manager = MilvusCollectionManager(client, dim=dim)
    if not client.has_collection(MILVUS_COLLECTION):
        if not collection_manager.create_collection(MILVUS_COLLECTION, drop_existing=False):
            raise RuntimeError(f"无法创建 Milvus 集合: {MILVUS_COLLECTION}")
    info = client.describe_collection(collection_name=MILVUS_COLLECTION)
    stored_dim = next(
        (field.get("params", {}).get("dim") for field in info["fields"] if field["name"] == "content_dense"),
        None,
    )
    if str(stored_dim) != str(dim):
        raise ValueError(
            f"集合 {MILVUS_COLLECTION} 的 content_dense 维度 {stored_dim} 与模型输出维度 {dim} "
            "不一致。请指定新的 MILVUS_COLLECTION 并重新编码文档，旧集合未修改。"
        )

    # 5. 集合可用后，构建供同步任务共享的数据写入管理器。
    insert_manager = MilvusDataInsertManager(
        client,
        embedding_model,
        dim=dim,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        embedding_batch_size=EMBEDDING_BATCH_SIZE,
        embedding_model_name=EMBEDDING_MODEL,
    )

    # 6. 后台执行首次同步，避免阻塞 API 服务启动。
    logger.info("启动后台线程执行Confluence初始同步任务，不阻塞服务启动")
    init_sync_thread = threading.Thread(
        target=load_confluence_docs,
        args=(insert_manager,),
        daemon=True,  # 主进程退出时自动结束初始同步线程。
    )
    init_sync_thread.start()

    # 7. 每天 02:00 再执行一轮同步。
    scheduler = BackgroundScheduler()
    scheduler.add_job(
        func=load_confluence_docs,
        args=[insert_manager],
        trigger="cron",
        hour=2,
        minute=0,
        second=0,
        id="confluence_fetch_job",
        replace_existing=True,
        max_instances=1,
        misfire_grace_time=60,
    )
    scheduler.start()
    print(f"Scheduler started, fetch every 1800s")


if __name__ == "__main__":
    init()
    uvicorn.run("main:app", host="0.0.0.0", port=8080)