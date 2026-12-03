import sqlite3
import time
from collections import Counter, deque
from itertools import combinations
from math import log
from pathlib import Path
import re


def connect(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Database not found: {path}. Check DB_PATH or DATABASES_JSON.")
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=10)


def quote_name(name):
    return '"' + name.replace('"', '""') + '"'


def read_catalog(path):
    connection = connect(path)
    try:
        definitions = connection.execute(
            "SELECT name, sql FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        catalog = {}
        for name, sql in definitions:
            columns = connection.execute(f"PRAGMA table_info({quote_name(name)})").fetchall()
            keys = connection.execute(f"PRAGMA foreign_key_list({quote_name(name)})").fetchall()
            catalog[name] = {
                "sql": sql + ";", "columns": [row[1] for row in columns],
                "parents": [row[2] for row in keys],
            }
        if not catalog:
            raise ValueError("The selected database has no user tables.")
        return catalog
    finally:
        connection.close()


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def shortest_path(graph, start, end):
    queue = deque([[start]])
    visited = {start}
    while queue:
        path = queue.popleft()
        if path[-1] == end:
            return path
        for neighbor in sorted(graph[path[-1]]):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(path + [neighbor])
    return []


def select_schema(catalog, question, mode="retrieved"):
    selected = sorted(catalog)
    seeds = []
    fallback = False
    if mode == "retrieved":
        documents = {name: words(name + " " + " ".join(t["columns"])) for name, t in catalog.items()}
        frequencies = {name: Counter(tokens) for name, tokens in documents.items()}
        document_frequency = Counter(token for tokens in documents.values() for token in set(tokens))
        average_length = sum(map(len, documents.values())) / len(documents)
        scores = {}
        for name, tokens in documents.items():
            score = 0.0
            for token in set(words(question)):
                frequency = frequencies[name][token]
                if frequency:
                    count = document_frequency[token]
                    idf = log(1 + (len(documents) - count + 0.5) / (count + 0.5))
                    adjustment = 1 - 0.75 + 0.75 * len(tokens) / average_length
                    score += idf * frequency * 2.5 / (frequency + 1.5 * adjustment)
            scores[name] = score
        ranked = sorted(scores, key=lambda name: (-scores[name], name))
        seeds = [name for name in ranked if scores[name] > 0][:3]
        fallback = not seeds
        chosen = set(seeds) if seeds else set(catalog)
        graph = {name: set() for name in catalog}
        for name, table in catalog.items():
            for parent in table["parents"]:
                if parent in graph:
                    graph[name].add(parent)
                    graph[parent].add(name)
        for first, second in combinations(seeds, 2):
            chosen.update(shortest_path(graph, first, second))
        selected = sorted(chosen)
    elif mode != "full":
        raise ValueError("Unknown schema mode.")
    return {
        "schema": "\n\n".join(catalog[name]["sql"] for name in selected),
        "selected_tables": selected, "seed_tables": seeds,
        "fallback_full_schema": fallback,
    }


def allow_read_only(action, argument1, argument2, database, trigger):
    allowed = {
        sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE,
    }
    if action == sqlite3.SQLITE_FUNCTION:
        function = str(argument2 or argument1 or "").lower()
        if function in {"load_extension", "readfile", "writefile"}:
            return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY


def extract_sql(text):
    text = text.strip()
    fence = re.fullmatch(r"```(?:sql|sqlite)?\s*(.*?)\s*```", text, flags=re.I | re.S)
    return fence.group(1).strip() if fence else text


def execute_readonly_sql(sql, path, max_rows=200, timeout_seconds=30):
    connection = connect(path)
    started = time.perf_counter()
    try:
        connection.execute("PRAGMA query_only = ON")
        connection.set_authorizer(allow_read_only)
        connection.set_progress_handler(
            lambda: int(time.perf_counter() - started > timeout_seconds), 1000
        )
        cursor = connection.execute(sql)
        if cursor.description is None:
            raise ValueError("Expected one read-only query returning columns.")
        columns = [column[0] for column in cursor.description]
        rows = cursor.fetchmany(max_rows + 1)
        truncated = len(rows) > max_rows
        displayed = [
            [f"[binary: {len(value)} bytes]" if isinstance(value, bytes) else value for value in row]
            for row in rows[:max_rows]
        ]
        return columns, displayed, truncated
    except sqlite3.OperationalError as error:
        if str(error) == "interrupted":
            raise ValueError(f"SQL execution exceeded the {timeout_seconds:g}-second limit.") from error
        raise
    finally:
        connection.close()
