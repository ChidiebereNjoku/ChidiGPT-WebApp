# modal_app.py
from modal import Stub, Image, web_endpoint
import os

stub = Stub("chidigpt-qwen-backend")

# Build an image with required pip packages
image = Image.debian_slim().pip_install(
    "torch", "transformers", "flask", "accelerate", "safetensors", "gunicorn", "sentencepiece", "tokenizers", "requests"
)

# Use a GPU-capable machine type for inference if your model requires it.
# When deploying, you'll specify an appropriate GPU in modal CLI or via function config.
@stub.function(image=image, gpu="A100")  # replace gpu with available GPU type in your workspace
@web_endpoint(method="POST")  # Exposes this function as an HTTP web endpoint
def serve(request):
    """
    This function is run inside Modal when the web endpoint is called.
    We'll import the Flask app and run it here. Modal wraps the function
    and makes it accessible via a public URL (once deployed).
    """
    # If you want to run Flask inside modal as a routed app, one pattern is:
    # - The web_endpoint handler can proxy requests to your Flask app functionally,
    #   or you can embed the model inference code directly here.
    #
    # For simplicity: call the same inference logic as in app.py (we re-import the
    # function that calls the model). This avoids running a separate Flask server.
    from FlaskBackendQwen import generate_response  # ensure app.py is in the same directory and exposes generate_response
    data = request.json or {}
    question = data.get("question", "")
    if not question:
        return {"response": ""}

    # NOTE: this minimal example doesn't maintain conversation context across calls.
    # For conversation, pass a session/context id and store state in a DB or modal.SharedVolume.
    answer = generate_response(question, context="")
    return {"response": answer}
