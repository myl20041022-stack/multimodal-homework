"""Configuration defaults for Local Multimodal AI Agent."""

from pathlib import Path

# Default local vector database directory, anchored to the project root so
# commands use the same persistent index from any working directory.
DEFAULT_DB_DIR = Path(__file__).resolve().parent.parent / "chroma_db"

# ChromaDB collection names
PAPERS_COLLECTION = "papers"
IMAGES_COLLECTION = "images"

# Default lightweight local models recommended by the assignment
TEXT_MODEL_NAME = "all-MiniLM-L6-v2"
CLIP_MODEL_NAME = "clip-ViT-B-32"

# Text chunking parameters (characters)
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
MAX_PAGES_FOR_CLASSIFICATION = 3
MAX_CHUNKS_PER_PAPER = 120

# Supported image extensions
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tiff"}

# Default retrieval count
DEFAULT_TOP_K = 5

# Built-in zero-shot topic anchors for the six reference directions.
# A topic score averages its two highest anchor-to-paper cosine similarities.
# Classification is embedding-based, not a generative LLM or a trained classifier.
TOPIC_DESCRIPTIONS = {
    "CV": [
        "Computer vision for image classification and visual recognition.",
        "Object detection and image segmentation using neural networks.",
        "Convolutional networks and vision transformers as image backbones for computer vision tasks.",
        "Self-supervised visual representation learning for dense prediction and image features.",
        "Masked image modeling and vision pretraining for downstream visual recognition.",
        "Vision Transformer (ViT) for image classification: split an image into patches and apply a transformer encoder to recognize its class.",
    ],
    "NLP": [
        "Natural language processing and computational linguistics.",
        "Large language models, GPT and BERT for text generation and understanding.",
        "Transformer language models, self-attention, machine translation, and text pretraining.",
        "Language model reasoning, instruction following, and question answering over text.",
        "Large language model pretraining, multilingual language understanding, and natural language generation.",
        "Mixture-of-experts and dense language models for coding, reasoning, and text tasks.",
        "Llama, Qwen, DeepSeek, GPT-4 and BERT are large language models for natural language understanding and reasoning.",
    ],
    "Multimodal": [
        "Multimodal vision-language pretraining with contrastive image-text learning such as CLIP, SigLIP, BLIP, and Flamingo.",
        "Vision-language models for visual question answering, image captioning, and visual instruction tuning.",
        "Joint image-text representations and cross-modal alignment between visual and linguistic information.",
        "Multimodal understanding of both images and language.",
        "Text-conditioned visual recognition and open-vocabulary grounding with natural language descriptions.",
        "Language-guided visual localization, segmentation, and detection using multimodal embeddings.",
        "A large multimodal model that accepts image and text inputs and produces text outputs.",
    ],
    "Generative": [
        "Generative models for image synthesis using diffusion probabilistic models.",
        "Denoising diffusion probabilistic models for generating images by learning to reverse a gradual noising process.",
        "Latent diffusion models and diffusion transformers for high-resolution image synthesis and text-to-image generation.",
        "Generative adversarial networks, variational autoencoders, and normalizing flows.",
        "Flow matching, rectified flow, and generative modeling of images and videos.",
    ],
    "RL": [
        "Reinforcement learning for sequential decision making and control.",
        "Policy optimization, actor-critic methods, Q-learning, and reward maximization.",
        "Deep reinforcement learning agents trained on Atari games and simulated environments.",
        "Learning policies from rewards and reinforcement learning to incentivize LLM reasoning.",
    ],
    "Embodied": [
        "Embodied intelligence: robots that perceive, plan, and act in the physical world.",
        "Vision-language-action models for general robot manipulation and control.",
        "Robotic policies such as RT-2, OpenVLA, and pi0 that map instructions and observations to robot actions.",
        "World models and self-supervised video representations for understanding, predicting, and planning physical interactions.",
        "Model-based planning and predictive world models for embodied decision making and robot control.",
        "Video world models for physical reasoning, future prediction, and action planning in embodied environments.",
    ],
}
