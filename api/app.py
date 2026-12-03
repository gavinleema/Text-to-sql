import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

from database import read_catalog, select_schema, extract_sql, execute_readonly_sql, quote_name
from model_service import ModelService, BASE_MODEL, MODEL_REVISION


API_DIR = Path(__file__).resolve().parent
load_dotenv(API_DIR / '.env')
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 64 * 1024
MODEL_BACKEND = os.getenv('MODEL_BACKEND', 'mock').lower()
LOAD_IN_4BIT = os.getenv('LOAD_IN_4BIT', 'true').lower()
if LOAD_IN_4BIT not in {'true', 'false'}:
    raise ValueError('LOAD_IN_4BIT must be true or false.')
MAX_ROWS = int(os.getenv('MAX_ROWS', '200'))
QUERY_TIMEOUT = float(os.getenv('QUERY_TIMEOUT', '30'))
if MODEL_BACKEND not in {'mock', 'qwen'}:
    raise ValueError('MODEL_BACKEND must be mock or qwen.')
if not 1 <= MAX_ROWS <= 10000 or not 0 < QUERY_TIMEOUT <= 120:
    raise ValueError('MAX_ROWS must be 1–10000 and QUERY_TIMEOUT must be >0 and <=120.')
if os.getenv('BASE_MODEL', BASE_MODEL) != BASE_MODEL:
    raise ValueError(f'Set BASE_MODEL={BASE_MODEL} to match the trained adapter.')
if os.getenv('MODEL_REVISION', MODEL_REVISION) != MODEL_REVISION:
    raise ValueError('MODEL_REVISION differs from the capstone checkpoint.')


def local_path(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (API_DIR / path).resolve()


database_settings = json.loads(os.getenv('DATABASES_JSON', '{}'))
if not isinstance(database_settings, dict) or any(
    not isinstance(key, str) or not key or not isinstance(value, str) or not value
    for key, value in database_settings.items()
):
    raise ValueError('DATABASES_JSON must map database names to file paths.')
DATABASES = {
    key: local_path(value) for key, value in database_settings.items()
} or {'default': local_path(os.getenv('DB_PATH', 'data/books.sqlite'))}
DEFAULT_DATABASE = next(iter(DATABASES))
MODEL_SERVICE = ModelService(
    local_path(os.getenv('LORA_ADAPTER', 'adapters/selected_adapter')),
    load_in_4bit=LOAD_IN_4BIT == 'true',
    device=os.getenv('MODEL_DEVICE', 'auto').lower(),
)


def database_path(database_id):
    if not isinstance(database_id, str) or database_id not in DATABASES:
        raise ValueError('Unknown database selection.')
    return DATABASES[database_id]


def example_questions(catalog):
    if 'book' in catalog:
        return ['How many books have more than 300 pages?', 'What is the average shipping-method cost?']
    if 'movie' in catalog:
        return ['How many movies have a runtime greater than 120 minutes?', 'What is the highest recorded movie revenue?']
    first = quote_name(next(iter(catalog)))
    return [f'How many rows are in the {first} table?', f'Show the first five rows from the {first} table.']


@app.get('/')
def home():
    return render_template('index.html')


@app.get('/api/schema')
def schema():
    try:
        database_id = request.args.get('database', DEFAULT_DATABASE)
        path = database_path(database_id)
        catalog = read_catalog(path)
        return jsonify({
            'schema': select_schema(catalog, '', 'full')['schema'],
            'tables': sorted(catalog), 'database': path.name,
            'database_id': database_id, 'databases': list(DATABASES),
            'examples': example_questions(catalog), 'mode': MODEL_BACKEND,
            'base_model': BASE_MODEL,
        })
    except Exception as error:
        return jsonify({'error': str(error)}), 400


@app.post('/api/query')
def query():
    started = time.perf_counter()
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({'error': 'Send a JSON object.'}), 400
    question = body.get('question', '')
    if not isinstance(question, str) or not question.strip():
        return jsonify({'error': 'Please enter a question.'}), 400
    question = question.strip()
    if len(question) > 4000:
        return jsonify({'error': 'Please keep the question under 4000 characters.'}), 400
    model_choice = body.get('model', 'base')
    schema_mode = body.get('schema_mode', 'retrieved')
    if model_choice not in ('base', 'lora') or schema_mode not in ('full', 'retrieved'):
        return jsonify({'error': 'Unknown model or schema selection.'}), 400
    raw_sql = None
    sql = None
    try:
        database_id = body.get('database', DEFAULT_DATABASE)
        path = database_path(database_id)
        catalog = read_catalog(path)
        choice = select_schema(catalog, question, schema_mode)
        if MODEL_BACKEND == 'mock':
            first = quote_name(next(iter(catalog)))
            raw_sql = f'SELECT * FROM {first} LIMIT 10;'
            generation = {'input_tokens': None, 'output_tokens': None, 'hit_output_limit': False}
        else:
            generation = MODEL_SERVICE.generate(question, choice['schema'], model_choice)
            raw_sql = generation['raw_response']
        sql = extract_sql(raw_sql)
        columns, result_rows, truncated = execute_readonly_sql(
            sql, path, max_rows=MAX_ROWS, timeout_seconds=QUERY_TIMEOUT
        )
        return jsonify({
            'question': question, 'model': model_choice, 'base_model': BASE_MODEL,
            'database_id': database_id, 'database': path.name, 'schema_mode': schema_mode,
            'selected_tables': choice['selected_tables'],
            'fallback_full_schema': choice['fallback_full_schema'],
            'sql': sql, 'columns': columns, 'rows': result_rows,
            'row_count': len(result_rows), 'max_rows': MAX_ROWS, 'truncated': truncated,
            'input_tokens': generation['input_tokens'], 'output_tokens': generation['output_tokens'],
            'hit_output_limit': generation['hit_output_limit'],
            'elapsed_seconds': round(time.perf_counter() - started, 3),
            'mode': MODEL_BACKEND,
        })
    except Exception as error:
        return jsonify({
            'error': str(error), 'generated_text': raw_sql, 'sql': sql,
            'elapsed_seconds': round(time.perf_counter() - started, 3),
        }), 400


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=int(os.getenv('PORT', '5000')), debug=False)
