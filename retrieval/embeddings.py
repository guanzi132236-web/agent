import os

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings




def create_embedding_model()->HuggingFaceEmbeddings:

    load_dotenv(verbose=True)
    model_path = os.getenv("BGE_MODEL_PATH")

    return HuggingFaceEmbeddings(
        model_name=model_path,
        model_kwargs ={"device":"cpu","local_files_only":True},
        encode_kwargs = {"normalize_embeddings":True},
    )

