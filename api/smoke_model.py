import json
from pathlib import Path

import app as web
from database import read_catalog, select_schema, extract_sql, execute_readonly_sql


def main():
    if web.MODEL_BACKEND != "qwen":
        raise ValueError("Set MODEL_BACKEND=qwen before running the real model check.")
    database_id = next(
        (name for name, path in web.DATABASES.items() if path.stem == "books"), None
    )
    if database_id is None:
        raise ValueError("Configure books.sqlite using DB_PATH or DATABASES_JSON first.")
    path = web.DATABASES[database_id]
    question = "How many books have more than 300 pages?"
    catalog = read_catalog(path)
    choice = select_schema(catalog, question, "retrieved")
    _, reference, _ = execute_readonly_sql("SELECT COUNT(*) FROM book WHERE num_pages > 300", path)
    records = []
    for model_choice in ["base", "lora", "base"]:
        generated = web.MODEL_SERVICE.generate(question, choice["schema"], model_choice)
        sql = extract_sql(generated["raw_response"])
        try:
            columns, rows, truncated = execute_readonly_sql(sql, path)
            correct = not truncated and len(columns) == 1 and rows == reference
            error = ""
        except Exception as exception:
            correct, error = False, str(exception)
        records.append({"model": model_choice, "sql": sql, "correct": correct, "error": error})
        print(model_choice, "| correct:", correct, "|", sql)
    result = {
        "predictions": records,
        "base_sql_unchanged": records[0]["sql"] == records[2]["sql"],
    }
    output = Path(__file__).resolve().parent / "model_smoke_results.json"
    output.write_text(json.dumps(result, indent=2))
    print("Saved:", output)
    if not all(row["correct"] for row in records) or not result["base_sql_unchanged"]:
        raise SystemExit("Model smoke check needs review. Inspect model_smoke_results.json.")


if __name__ == "__main__":
    main()
