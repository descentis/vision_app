import time
import os
from typing import Tuple

import streamlit as st
from PIL import Image

from optimum.intel.openvino import OVModelForVisualCausalLM
from transformers import AutoProcessor

# ------------ CONFIG ------------
HF_MODEL_ID = "OpenVINO/Phi-3.5-vision-instruct-fp16-ov"
LOCAL_MODEL_DIR = "vision_model"   # folder downloaded by model_download.py
DEFAULT_DEVICE = "GPU"                 # "CPU", "GPU", or "AUTO"
# -------------------------------


@st.cache_resource(show_spinner=True)
def load_model_and_processor(device: str) -> Tuple[OVModelForVisualCausalLM, AutoProcessor]:
    """
    Load the OpenVINO Phi-3.5 Vision model and processor.
    - If LOCAL_MODEL_DIR exists, load from there.
    - Otherwise, load from HF Hub (it will be cached automatically).
    """
    if os.path.isdir(LOCAL_MODEL_DIR):
        model_id = LOCAL_MODEL_DIR
    else:
        model_id = HF_MODEL_ID

    st.write(f"Loading model from `{model_id}` on device `{device}`")

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    ov_model = OVModelForVisualCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        device=device,
    )
    return ov_model, processor


def run_inference(
    model: OVModelForVisualCausalLM,
    processor: AutoProcessor,
    image: Image.Image,
    question: str,
    max_new_tokens: int = 200,
    temperature: float = 0.2,
) -> str:
    """
    Single-turn image+text inference with Phi-3.5 Vision.
    """
    # Phi-3.5 Vision expects <|image_1|> token to denote the image
    prompt = f"<|image_1|>\n{question}"

    inputs = model.preprocess_inputs(
        text=prompt,
        image=image,
        processor=processor,
    )

    generate_ids = model.generate(
        **inputs,
        eos_token_id=processor.tokenizer.eos_token_id,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        do_sample=temperature > 0,
    )

    # Keep only newly generated tokens (strip prompt part)
    new_ids = generate_ids[:, inputs["input_ids"].shape[1]:]

    response = processor.batch_decode(
        new_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )[0]

    return response.strip()


def stream_text(text: str, delay: float = 0.02):
    placeholder = st.empty()
    streamed = ""
    for ch in text:
        streamed += ch
        placeholder.markdown(streamed)
        time.sleep(delay)


def main():
    st.set_page_config(
        page_title="Phi-3.5 Vision (OpenVINO) Demo",
        layout="wide",
    )

    st.title("Phi-3.5-Vision Instruct • OpenVINO • Streamlit")
    st.caption("Ask questions about images using an Intel AI PC + OpenVINO.")

    # Sidebar
    with st.sidebar:
        st.header("Settings")

        device = st.selectbox(
            "Inference device",
            options=["AUTO", "CPU", "GPU"],
            index=["AUTO", "CPU", "GPU"].index(DEFAULT_DEVICE),
        )

        max_new_tokens = st.slider(
            "Max new tokens",
            min_value=32,
            max_value=1024,
            value=200,
            step=32,
        )

        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=0.2,
            step=0.05,
        )

        st.markdown("---")
        st.info("Lower temperature = more deterministic, higher = more creative.")

    col_left, col_right = st.columns([1, 1])

    # Left: inputs
    with col_left:
        st.subheader("Upload image")

        uploaded_file = st.file_uploader(
            "Choose an image (PNG/JPG)",
            type=["png", "jpg", "jpeg"],
        )

        image_url = st.text_input(
            "…or provide an image URL (optional)",
            value="",
        )

        question = st.text_area(
            "Ask a question about the image",
            value="Describe this image in detail.",
            height=100,
        )

        run_btn = st.button("Run Phi-3.5 Vision")

    # Right: preview
    with col_right:
        st.subheader("Image preview")

        image = None

        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded image", use_container_width=True)
        elif image_url:
            try:
                import requests

                resp = requests.get(image_url, stream=True, timeout=10)
                resp.raise_for_status()
                image = Image.open(resp.raw).convert("RGB")
                st.image(image, caption="Image from URL", use_container_width=True)
            except Exception as e:
                st.error(f"Could not load image from URL: {e}")
        else:
            st.info("Upload an image or paste a URL to begin.")

    # Run inference
    if run_btn:
        if image is None:
            st.error("Please upload an image or provide a valid image URL first.")
            return

        with st.spinner("Loading model & running inference…"):
            ov_model, processor = load_model_and_processor(device)
            try:
                answer = run_inference(
                    model=ov_model,
                    processor=processor,
                    image=image,
                    question=question,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                )
            except Exception as e:
                st.error(f"Inference error: {e}")
                return

        st.success("Done")
        st.subheader("Model answer (streaming)")

        if not answer:
            st.markdown("_(Empty response)_")
        else:
            stream_text(answer, delay=0.01)


if __name__ == "__main__":
    main()
