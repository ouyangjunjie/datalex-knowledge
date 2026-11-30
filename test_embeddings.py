"""嵌入检索和启动流程的离线回归测试，不访问 Milvus 或模型仓库。"""
import hashlib
import importlib.util
import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


def load_test_app():
    # main 在导入时创建客户端；隔离这些构造器，不加载本地 .env。
    spec = importlib.util.spec_from_file_location("embedding_test_app", Path(__file__).with_name("main.py"))
    app = importlib.util.module_from_spec(spec)
    with (
        patch("dotenv.load_dotenv"),
        patch.dict(os.environ, {"DEEPSEEK_API_KEY": "unit-test"}),
        patch("huggingface_hub.snapshot_download", return_value="unit-test-snapshot"),
        patch("sentence_transformers.SentenceTransformer"),
        patch("openai.OpenAI"),
        patch("pymilvus.MilvusClient"),
    ):
        spec.loader.exec_module(app)
    return app


class EmbeddingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = load_test_app()

    def setUp(self):
        self.client = Mock()
        self.model = Mock()
        self.model.get_sentence_embedding_dimension.return_value = 768

    def test_nomic_loader_pins_weights_and_code_for_nomic_only(self):
        app = self.app
        self.assertEqual(app.DEFAULT_EMBEDDING_MODEL, "nomic-ai/nomic-embed-text-v2-moe")
        self.assertEqual(app.DEFAULT_MILVUS_COLLECTION, "confluence_docs_nomic_v2")
        with (patch.object(app, "snapshot_download", return_value="fixed-snapshot") as download,
              patch.object(app, "SentenceTransformer") as loader):
            app.create_embedding_model(app.NOMIC_MODEL_ID)
            self.assertEqual(download.call_args.kwargs["repo_id"], app.NOMIC_MODEL_ID)
            self.assertEqual(download.call_args.kwargs["revision"], app.NOMIC_WEIGHTS_REVISION)
            self.assertEqual(loader.call_args.args, ("fixed-snapshot",))
            kwargs = loader.call_args.kwargs
            self.assertIs(kwargs["trust_remote_code"], True)
            for key in ("config_kwargs", "model_kwargs", "processor_kwargs"):
                self.assertEqual(kwargs[key]["code_revision"], app.NOMIC_CODE_REVISION)
            app.create_embedding_model("mixedbread-ai/mxbai-embed-large-v1")
            self.assertFalse(loader.call_args.kwargs.get("trust_remote_code", False))
            download.assert_called_once()

    def test_query_and_document_roles(self):
        cases = [
            ({"query": "Represent this sentence for searching relevant passages: ", "passage": ""}, "query", None),
            ({"query": "search_query: ", "passage": "search_document: "}, "query", "passage"),
            ({}, None, None),
        ]
        for prompts, query_role, doc_role in cases:
            with self.subTest(prompts=prompts):
                self.model.prompts = prompts
                search = self.app.MilvusSearchManager(self.client, self.model, "docs")
                writer = self.app.MilvusDataInsertManager(self.client, self.model, dim=2)
                self.model.encode.return_value.tolist.return_value = [1.0, 0.0]
                with patch.object(self.app, "AnnSearchRequest") as request:
                    search.search("  ticket rules  ")
                    self.model.encode.assert_called_with("ticket rules", prompt_name=query_role,
                                                         normalize_embeddings=True, convert_to_tensor=False)
                    # BM25 不能包含语义检索提示。
                    self.assertEqual([c.kwargs["data"] for c in request.call_args_list],
                                     [[[1.0, 0.0]], ["ticket rules"], ["ticket rules"]])
                self.model.encode.return_value.tolist.return_value = [[1.0, 0.0]]
                self.assertEqual(writer.emb_texts(["Fare rules"]), [[1.0, 0.0]])
                self.model.encode.assert_called_with(["Fare rules"], prompt_name=doc_role, batch_size=4,
                                                     normalize_embeddings=True, convert_to_numpy=True,
                                                     show_progress_bar=False)

    def test_current_tokenizer_and_unchanged_mxbai_document_fingerprint(self):
        writer = self.app.MilvusDataInsertManager(self.client, self.model, dim=1024,
                                                  embedding_model_name="mixedbread-ai/mxbai-embed-large-v1")
        self.model.tokenizer.encode.return_value = [1, 2]
        self.assertEqual(writer.split_text_into_chunks("hello world"), ["hello world"])
        self.model.tokenizer.encode.assert_any_call("hello", add_special_tokens=False, verbose=False)
        original = b"model=mixedbread-ai/mxbai-embed-large-v1|dim=1024|chunk_size=256|chunk_overlap=40"
        self.assertEqual(writer.embedding_config_hash, hashlib.sha256(original).hexdigest())

    def test_configured_dimension(self):
        for value in (None, "768"):
            self.assertEqual(self.app.resolve_embedding_dim(self.model, value), 768)
        for value in ("1024", "invalid"):
            with self.assertRaises(ValueError):
                self.app.resolve_embedding_dim(self.model, value)

    def run_init(self, exists, stored_dim):
        app = self.app
        self.client.list_databases.return_value = [app.MILVUS_DATABASE]
        self.client.has_collection.return_value = exists
        self.client.describe_collection.return_value = {
            "fields": [{"name": "content_dense", "params": {"dim": stored_dim}}]
        }
        with (
            patch.object(app, "client", self.client),
            patch.object(app, "embedding_model", self.model),
            patch.object(app, "CONFIGURED_EMBEDDING_DIM", None),
            patch.object(app, "BackgroundScheduler"),
            patch.object(app.threading, "Thread") as thread,
        ):
            self.thread = thread
            app.init()

    def test_new_collection_and_writer_share_model_dimension(self):
        self.client.get_load_state.return_value = {"state": Mock()}
        self.client.get_load_state.return_value["state"].name = "Loaded"
        self.run_init(False, "768")
        schema = self.client.create_collection.call_args.kwargs["schema"]
        dense_fields = [c.kwargs for c in schema.add_field.call_args_list if c.kwargs["field_name"] == "content_dense"]
        self.assertEqual([f["dim"] for f in dense_fields], [768])
        writer, = self.thread.call_args.kwargs["args"]
        self.assertEqual(writer.dim, 768)
        self.client.drop_collection.assert_not_called()

    def test_existing_collection_mismatch_stops_before_sync(self):
        with self.assertRaisesRegex(ValueError, "MILVUS_COLLECTION"):
            self.run_init(True, 1024)
        self.client.create_collection.assert_not_called()
        self.client.drop_collection.assert_not_called()
        self.thread.assert_not_called()


if __name__ == "__main__":
    unittest.main()
