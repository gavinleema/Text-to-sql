# Text-to-SQL Web App

## 1. Place the files

Copy these files from our shared Drive:

| File | Location |
|---|---|
| `books.sqlite` | `api/data/books.sqlite` |
| `adapter_config.json` | `api/adapters/selected_adapter/adapter_config.json` |
| `adapter_model.safetensors` | `api/adapters/selected_adapter/adapter_model.safetensors` |

## 2. Install dependencies

Open a Windows terminal inside `api`:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-model.txt
```

Install a CUDA-enabled PyTorch build compatible with your GPU.
For our tested GTX 1050 Ti setup:

```powershell
.venv\Scripts\python.exe -m pip install --force-reinstall "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu126
```

## 3. Configure the app

Copy `.env.example` to `.env`:

```powershell
copy .env.example .env
```

Open `.env` and set:

```env
MODEL_BACKEND=qwen
DB_PATH=data/books.sqlite
LORA_ADAPTER=adapters/selected_adapter
```

Keep the other template settings. Do not push `.env` to GitHub.

## 4. Run

Check model loading once:

```powershell
.venv\Scripts\python.exe smoke_model.py
```

Start the app:

```powershell
.venv\Scripts\python.exe app.py
```

Open **http://127.0.0.1:5000**.

The base model downloads automatically on first use. Later launches only need the `app.py` command. Press **Ctrl+C** to stop.