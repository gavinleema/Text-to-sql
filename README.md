# Text-to-SQL Capstone
Exploring whether LoRA fine-tuning and schema retrieval improve a small language model's ability to generate SQL from English questions.

## What the application does

- Accepts an English question about a SQLite database.
- Provides the model with either the full schema or tables selected using BM25.
- Generates and executes read-only SQL.
- Displays the SQL, results, execution status, and response time.
- Supports comparison between the original 3B model and our trained LoRA adapter.

## Model and training

- **Base model:** Qwen2.5-Coder-3B-Instruct
- **Fine-tuning:** LoRA with a 4-bit quantized base model
- **Training data:** 972 accepted BIRD training examples
- **Application databases:** Books and Movies

## Run the application

See [api/README.md](api/README.md) for file locations, installation, and run commands.

Database files, adapter weights, and local settings are not included in GitHub.
