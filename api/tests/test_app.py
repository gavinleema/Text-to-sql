import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import database
import model_service
import app as web


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / 'test # database.sqlite'
        connection = sqlite3.connect(self.path)
        connection.executescript('''
            CREATE TABLE publisher (publisher_id INTEGER PRIMARY KEY, publisher_name TEXT);
            CREATE TABLE book (book_id INTEGER PRIMARY KEY, title TEXT, publisher_id INTEGER,
                FOREIGN KEY (publisher_id) REFERENCES publisher(publisher_id));
            INSERT INTO publisher VALUES (1, 'Example');
            INSERT INTO book VALUES (1, 'One', 1), (2, 'Two', 1), (3, 'Three', 1);
        ''')
        connection.close()

    def tearDown(self):
        self.directory.cleanup()

    def test_duplicate_names_and_valid_sql_functions(self):
        columns, rows, _ = database.execute_readonly_sql(
            "SELECT 1 AS value, 2 AS value, REPLACE('a;b', ';', ':')", self.path
        )
        self.assertEqual(columns, ['value', 'value', "REPLACE('a;b', ';', ':')"])
        self.assertEqual(rows, [[1, 2, 'a:b']])

    def test_writes_and_multiple_statements_rejected(self):
        for sql in [
            'DELETE FROM book', 'DROP TABLE book', 'PRAGMA user_version=1',
            "ATTACH DATABASE ':memory:' AS extra", 'CREATE TEMP TABLE temp_book (id)',
            'SELECT 1; DELETE FROM book', "SELECT load_extension('anything')",
        ]:
            with self.subTest(sql=sql), self.assertRaises(sqlite3.Error):
                database.execute_readonly_sql(sql, self.path)
        _, rows, _ = database.execute_readonly_sql('SELECT COUNT(*) FROM book', self.path)
        self.assertEqual(rows, [[3]])

    def test_row_preview_and_binary_display(self):
        _, rows, truncated = database.execute_readonly_sql(
            'SELECT book_id FROM book ORDER BY book_id', self.path, max_rows=2
        )
        self.assertEqual(rows, [[1], [2]])
        self.assertTrue(truncated)
        _, rows, _ = database.execute_readonly_sql("SELECT x'0102'", self.path)
        self.assertEqual(rows, [['[binary: 2 bytes]']])

    def test_timeout(self):
        sql = 'WITH RECURSIVE t(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM t) SELECT SUM(x) FROM t'
        with self.assertRaisesRegex(ValueError, 'execution exceeded'):
            database.execute_readonly_sql(sql, self.path, timeout_seconds=0.001)

    def test_ddl_retrieval_and_fallback(self):
        catalog = database.read_catalog(self.path)
        full = database.select_schema(catalog, '', 'full')
        self.assertIn('CREATE TABLE book', full['schema'])
        self.assertIn('FOREIGN KEY', full['schema'])
        result = database.select_schema(catalog, 'book publisher')
        self.assertEqual(result['selected_tables'], ['book', 'publisher'])
        self.assertFalse(result['fallback_full_schema'])
        fallback = database.select_schema(catalog, 'zzzzzz')
        self.assertTrue(fallback['fallback_full_schema'])
        self.assertEqual(fallback['schema'], full['schema'])

    def test_foreign_key_bridge(self):
        graph = {'movie': {'movie_company'}, 'movie_company': {'movie', 'production_company'}, 'production_company': {'movie_company'}}
        self.assertEqual(
            database.shortest_path(graph, 'movie', 'production_company'),
            ['movie', 'movie_company', 'production_company'],
        )

    def test_fence_does_not_discard_extra_statements(self):
        text = "```sql\nSELECT 'x;y';\n```"
        self.assertEqual(database.extract_sql(text), "SELECT 'x;y';")
        text = 'SELECT 1; SELECT 2;'
        self.assertEqual(database.extract_sql(text), text)
        with self.assertRaises(sqlite3.Error):
            database.execute_readonly_sql(database.extract_sql(text), self.path)

    def test_api_end_to_end_without_gpu(self):
        with patch.object(web, 'DATABASES', {'default': self.path, 'second': self.path}), patch.object(web, 'MODEL_BACKEND', 'mock'):
            client = web.app.test_client()
            self.assertEqual(client.get('/').status_code, 200)
            schema = client.get('/api/schema?database=second').get_json()
            self.assertEqual(schema['mode'], 'mock')
            self.assertIn('CREATE TABLE', schema['schema'])
            self.assertEqual(schema['database_id'], 'second')
            response = client.post('/api/query', json={'question': 'How many books?'})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.get_json()['mode'], 'mock')
            self.assertEqual(response.get_json()['model'], 'base')
            self.assertEqual(response.get_json()['schema_mode'], 'retrieved')
            self.assertIsNone(response.get_json()['input_tokens'])

    def test_api_validation_and_model_error(self):
        with patch.object(web, 'DATABASES', {'default': self.path}), patch.object(web, 'MODEL_BACKEND', 'qwen'):
            client = web.app.test_client()
            for body in [[], {'question': 7}, {'question': ''}, {'question': 'x', 'database': '../bad'}, {'question': 'x', 'database': []}, {'question': 'x', 'model': '7b'}, {'question': 'x', 'schema_mode': 'unknown'}]:
                with self.subTest(body=body):
                    self.assertEqual(client.post('/api/query', json=body).status_code, 400)
            generated = {'raw_response': 'SELECT missing FROM book', 'input_tokens': 20, 'output_tokens': 4, 'hit_output_limit': False}
            with patch.object(web.MODEL_SERVICE, 'generate', return_value=generated):
                response = client.post('/api/query', json={'question': 'How many books?', 'model': 'lora', 'schema_mode': 'full'})
                self.assertEqual(response.status_code, 400)
                self.assertIn('no such column', response.get_json()['error'])
                self.assertEqual(response.get_json()['sql'], generated['raw_response'])

    def test_api_model_receives_only_selected_schema(self):
        generated = {'raw_response': 'SELECT COUNT(*) FROM book', 'input_tokens': 20, 'output_tokens': 5, 'hit_output_limit': False}
        with patch.object(web, 'DATABASES', {'default': self.path}), patch.object(web, 'MODEL_BACKEND', 'qwen'), patch.object(web.MODEL_SERVICE, 'generate', return_value=generated) as generate:
            response = web.app.test_client().post('/api/query', json={'question': 'How many books?', 'model': 'base'})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.get_json()['rows'], [[3]])
            self.assertEqual(generate.call_args.args[0], 'How many books?')
            self.assertTrue(generate.call_args.args[1].startswith('CREATE TABLE'))
            self.assertEqual(generate.call_args.args[2], 'base')


class FakeBatch(dict):
    def __init__(self, length=2):
        self.input_ids = SimpleNamespace(shape=(1, length))
        super().__init__(input_ids=self.input_ids)

    def to(self, device):
        return self


class FakeTokenizer:
    pad_token_id = 0
    eos_token = '<eos>'
    length = 2

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        return 'prompt'

    def __call__(self, prompt, **kwargs):
        return FakeBatch(self.length)

    def decode(self, tokens, **kwargs):
        return 'SELECT ' + str(tokens[0])


class FakeOutput:
    def __init__(self, value):
        self.value = value

    def __getitem__(self, key):
        return [self.value]


class FakeModel:
    def __init__(self):
        self.config = SimpleNamespace(use_cache=False)
        self.adapted = False
        self.fail = False

    def eval(self):
        return self

    def generate(self, **kwargs):
        if self.fail:
            raise RuntimeError('generation failed')
        return FakeOutput(2 if self.adapted else 1)

    @contextmanager
    def disable_adapter(self):
        self.adapted = False
        try:
            yield
        finally:
            self.adapted = True


class ModelSwitchTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = FakeTokenizer()
        self.base = FakeModel()
        self.loads = []
        self.adapter_loads = []
        torch = ModuleType('torch')
        torch.cuda = SimpleNamespace(is_available=lambda: True)
        torch.float16, torch.float32 = 'float16', 'float32'
        torch.inference_mode = nullcontext
        transformers = ModuleType('transformers')
        transformers.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *a, **k: self.tokenizer)
        def load(*args, **kwargs):
            self.loads.append(kwargs)
            return self.base
        transformers.AutoModelForCausalLM = SimpleNamespace(from_pretrained=load)
        transformers.BitsAndBytesConfig = lambda **kwargs: kwargs
        peft = ModuleType('peft')
        def attach(model, path, **kwargs):
            self.adapter_loads.append(path)
            model.adapted = True
            return model
        peft.PeftModel = SimpleNamespace(from_pretrained=attach)
        self.modules = patch.dict(sys.modules, {'torch':torch, 'transformers':transformers, 'peft':peft})
        self.modules.start()
        self.service = model_service.ModelService('unused')
        self.validation = patch.object(self.service, 'validate_adapter')
        self.validation.start()

    def tearDown(self):
        self.validation.stop()
        self.modules.stop()

    def test_base_lora_base_reuses_weights_and_restores_adapter(self):
        results = [self.service.generate('Count rows', 'CREATE TABLE t(id);', choice)['raw_response'] for choice in ['base','lora','base','lora']]
        self.assertEqual(results, ['SELECT 1','SELECT 2','SELECT 1','SELECT 2'])
        self.assertEqual(len(self.loads), 1)
        self.assertEqual(len(self.adapter_loads), 1)
        self.assertEqual(self.loads[0]['revision'], model_service.MODEL_REVISION)
        self.assertEqual(self.loads[0]['quantization_config']['bnb_4bit_quant_type'], 'nf4')
        self.assertTrue(self.base.adapted)
        self.assertEqual(self.tokenizer.messages, model_service.messages_for('Count rows', 'CREATE TABLE t(id);'))
        self.assertEqual(self.tokenizer.messages[0]['content'], model_service.SYSTEM_MESSAGE)
        self.assertIn('Evidence:\n\n\nQuestion:', self.tokenizer.messages[1]['content'])

    def test_failed_base_generation_restores_adapter(self):
        self.service.generate('x','schema','lora')
        self.base.fail = True
        with self.assertRaisesRegex(RuntimeError, 'generation failed'):
            self.service.generate('x','schema','base')
        self.assertTrue(self.base.adapted)

    def test_prompt_overflow_is_not_truncated(self):
        self.tokenizer.length = 4097
        with self.assertRaisesRegex(ValueError, '4096'):
            self.service.generate('x','schema','base')

    def test_missing_adapter_does_not_break_base_only_setup(self):
        service = model_service.ModelService('/missing/adapter')
        with self.assertRaises(FileNotFoundError):
            service.validate_adapter()


if __name__ == '__main__':
    unittest.main()
