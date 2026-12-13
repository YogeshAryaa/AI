from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- database
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db: str = "ragapp"

    # --- security
    admin_token: str
    app_secret_key: str
    cors_origins: str = "http://localhost:3000,http://localhost:5173"
    docs_enabled: bool = True             # set false in production to hide /docs
    max_upload_mb: int = 50
    default_key_rpm: int = 120            # default per-minute limit for new app API keys
    auth_fail_limit: int = 20             # wrong-token attempts per IP per minute before blocking

    # --- frontend (served by the backend when the build exists)
    serve_frontend: bool = True
    frontend_dist: str = "../frontend/dist"

    # --- embeddings
    # multilingual-e5-small understands English, Hindi and (reasonably) Hinglish.
    embedding_model: str = "intfloat/multilingual-e5-small"
    query_prefix: str = ""                # "" = automatic for known models, "none" = no prefix
    doc_prefix: str = ""
    embedding_backend: str = "torch"      # torch | onnx (onnx is ~2x faster on CPU, needs optimum[onnxruntime])
    embedding_batch_size: int = 64
    embedding_threads: int = 0            # 0 = let torch decide
    reranker_model: str = "ms-marco-MultiBERT-L-12"  # FlashRank; multilingual reranking

    # --- vector search
    vector_backend: str = "local"         # local (in-process, any MongoDB) | atlas ($vectorSearch)
    vector_index_name: str = "vector_index"
    vector_dtype: str = "float32"         # float32 (fastest) | float16 (half the RAM, a bit slower)

    # --- answering defaults (changeable at runtime through PUT /settings)
    min_score: float = 0.5
    min_score_mode: str = "auto"          # auto = calibrated from your data | manual = use min_score
    top_k: int = 5
    cache_enabled: bool = True
    cache_threshold: float = 0.97
    cache_ttl_days: int = 14
    send_context_to_external: bool = True
    max_context_chars: int = 6000
    query_rewrite: bool = True            # retry a missed search with an AI-rewritten English query

    # Optional grounded multilingual answer service. Leave empty to keep the existing path.
    nlg_service_url: str = ""
    nlg_service_api_key: str = ""
    nlg_service_timeout_seconds: float = 20.0

    # --- chat history
    history_days: int = 0                 # 0 = keep forever

    # --- MongoDB auto-sync
    auto_sync_collections: str = ""
    auto_sync_minutes: int = 5
    sync_max_records: int = 0             # 0 = no limit

    # --- files the AI makes in the chat ("iski PDF bana do", "ek poster ki image banao")
    chat_files: bool = True               # false = treat such requests as normal questions
    # order to try: local (own AI on this server) | pollinations (free online) | openai (any OpenAI-compatible) | off
    image_provider: str = "comfyui,local,pollinations"
    image_api_url: str = ""               # openai: base URL, e.g. https://api.openai.com/v1 (pollinations: optional)
    image_api_key: str = ""
    image_model: str = ""                 # e.g. flux (pollinations), gpt-image-1, black-forest-labs/FLUX.1-schnell
    image_size: str = "1024x1024"
    image_timeout_seconds: int = 120
    image_local_model: str = "stabilityai/sd-turbo"  # or CompVis/stable-diffusion-v1-4 (accept its HF licence first)
    image_local_steps: int = 2            # Turbo: 1-4; classic SD: typically 20-50
    image_local_guidance: float = 0.0     # Turbo: 0; classic Stable Diffusion: typically 7.0-8.5
    image_local_size: int = 512           # native generation size; output is resized to requested IMAGE_SIZE
    comfyui_url: str = "http://127.0.0.1:8188"
    comfyui_timeout_seconds: int = 900
    pdf_color: str = "blue"               # default colour of PDFs made in the chat (see styles.COLORS)
    files_days: int = 0                   # delete generated files after N days (0 = keep)

    # --- Studio: read files / scanned PDFs on this server (OCR), no AI service
    ocr_languages: str = "en,hi"          # EasyOCR codes; Hindi must be paired with English only
    ocr_model_dir: str = ""               # where OCR models are kept ("" = ~/.EasyOCR)

    # --- VoiceStudio (local TTS, voice cloning/design, transcription): https://github.com/debpalash/VoiceStudio
    voicestudio_url: str = "http://localhost:3900"
    voicestudio_api_key: str = ""
    voicestudio_timeout_seconds: int = 180
    voicestudio_model: str = "tts-1"
    voicestudio_voice: str = "alloy"
    voicestudio_format: str = "wav"

    # --- Ollama (local AI). Used for any provider that points at Ollama (port 11434)
    ollama_native: bool = True            # use Ollama's own API: sets context size + keep-alive per request
    ollama_keep_alive: str = "24h"        # how long a model stays in memory after a request ("-1" = forever)
    ollama_num_ctx: int = 8192            # context window (prompt + answer); raised automatically for long prompts
    ollama_warmup: bool = True            # load the model at start-up so the first question is not slow

    # --- speed and code writing
    condense_mode: str = "auto"           # auto = skip the AI follow-up rewrite when a question is already clear | always | never
    schema_context: bool = True           # let local/trusted AI see your collection field names when writing database code
    code_verify: bool = True              # syntax-check generated Python/JSON and fix it once if broken

    # --- datasets and models: Hugging Face, Kaggle, Ollama (see app/dataset_store.py, app/model_manager.py)
    # Tokens can also be saved (encrypted) from the AI Hub page / PUT /datasets/credentials; these are the fallback.
    hf_token: str = ""                    # Hugging Face token (public datasets work without one; gated/private need it)
    kaggle_username: str = ""             # Kaggle: username + API key ...
    kaggle_key: str = ""
    kaggle_api_token: str = ""            # ... or a KGAT_ access token
    dataset_max_items: int = 100000       # most records one import may store
    dataset_max_mb: int = 500             # largest download accepted (Kaggle zip)
    dataset_image_max_mb: int = 5         # largest single image stored in MongoDB
    dataset_examples: bool = True         # add 1-2 similar solved examples from imported datasets to code prompts
    dataset_examples_count: int = 2
    # Self-learning from approved answers (app/learn.py): off | review (an admin approves in the Hub) | auto (the asker's thumbs-up)
    learn_mode: str = "review"
    learn_max_pending: int = 500
    image_ollama_model: str = "x/z-image-turbo"   # image model for IMAGE_PROVIDER=ollama (experimental in Ollama)

    chunk_chars: int = 1000
    chunk_overlap: int = 150


cfg = Config()
