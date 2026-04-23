from pprint import pprint
from typing import TYPE_CHECKING, Any

import torch
from datasets import load_dataset
from qwen_vl_utils import process_vision_info

if TYPE_CHECKING:
    from PIL import Image
    from transformers import ProcessorMixin


def _map_role(sharegpt_role: str | None) -> str:
    assert sharegpt_role is not None, "Expected a 'from' or 'role' field in each turn."
    role_map = {
        "human": "user",
        "user": "user",
        "gpt": "assistant",
        "assistant": "assistant",
    }
    return role_map[sharegpt_role.lower()]


# Do not support video for now
def _split_text_by_tag(text: str | None, tag: str = "<image>") -> list[dict[str, Any]]:
    assert text is not None, "Expected a 'value' or 'content' field in each turn."
    if tag not in text:
        return [{"type": "text", "text": text}]

    parts = text.split(tag)
    content: list[dict[str, Any]] = []
    for i, segment in enumerate(parts):
        if segment:
            content.append({"type": "text", "text": segment})
        if i < len(parts) - 1:
            content.append({"type": "image", "max_pixels": 262144})
    return content


def convert_sample_to_messages(
    conversations: list[dict[str, str]], images: list["Image.Image"]
) -> list[dict]:
    remaining_images = list(images)
    out: list[dict] = []

    for turn in conversations:
        role = _map_role(turn.get("from") or turn.get("role"))
        content_blocks = _split_text_by_tag(turn.get("value") or turn.get("content"))

        for block in content_blocks:
            if block["type"] == "image":
                if not remaining_images:
                    raise ValueError("num. <image> != num images")
                block["image"] = remaining_images.pop(0)

        turn_dict: dict = {
            "role": role,
            "content": content_blocks,
        }
        out.append(turn_dict)

    if remaining_images:
        raise ValueError(
            f"{len(remaining_images)} image(s) were supplied but never "
            f"referenced via a <image> placeholder in the conversation."
        )

    return out


def convert_messages_to_sft_inputs(
    messages: list[list[dict]],
    processor: "ProcessorMixin",
) -> dict[str, torch.Tensor]:
    tokenizer = processor.tokenizer  # ty:ignore[unresolved-attribute]
    text_prompts = [
        processor.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
        for m in messages
    ]
    images, _ = process_vision_info(messages, image_patch_size=16)  # ty:ignore[invalid-assignment]
    inputs = processor(
        text=text_prompts,
        images=images,
        videos=None,
        do_resize=False,
        return_tensors="pt",
    )

    # Start with all -100; we'll unmask only assistant response tokens.
    labels: torch.Tensor = torch.full_like(inputs["input_ids"], -100)

    # Qwen chat template wraps each turn as:
    #   <|im_start|>assistant\n {response} <|im_end|>\n
    assistant_header_ids: list[int] = tokenizer.encode(
        "<|im_start|>assistant\n", add_special_tokens=False
    )
    im_end_ids: list[int] = tokenizer.encode("<|im_end|>\n", add_special_tokens=False)
    header_len = len(assistant_header_ids)
    end_len = len(im_end_ids)

    for i in range(labels.shape[0]):
        ids = inputs["input_ids"][i].tolist()
        j = 0
        while j < len(ids):
            # Detect the start of an assistant turn.
            if ids[j : j + header_len] == assistant_header_ids:
                j += header_len  # skip the header itself (not supervised)
                # Copy tokens until (and including) <|im_end|>.
                while j < len(ids):
                    if ids[j : j + end_len] == im_end_ids:
                        labels[i, j : j + end_len] = inputs["input_ids"][
                            i, j : j + end_len
                        ]
                        j += end_len
                        break
                    labels[i, j] = inputs["input_ids"][i, j]
                    j += 1
            else:
                j += 1  # user / system / padding token — stays -100

    inputs["labels"] = labels
    return inputs


def get_sft_inputs(
    batch: list[dict[str, Any]],
    processor: "ProcessorMixin",
    conversations_key: str = "conversations",
    images_key: str = "images",
) -> dict[str, torch.Tensor]:
    messages = [
        convert_sample_to_messages(sample[conversations_key], sample[images_key])
        for sample in batch
    ]
    inputs = convert_messages_to_sft_inputs(messages, processor)
    return inputs


if __name__ == "__main__":
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-4B-Instruct")

    dataset = load_dataset("CAIR-HKISI/geo3k", split="test[:1]")
    print(dataset)
    inputs = get_sft_inputs([dataset[0]], processor, conversations_key="messages")
    pprint(inputs)

    decoded = processor.tokenizer.batch_decode(
        inputs["input_ids"], skip_special_tokens=False
    )
    print(decoded)
