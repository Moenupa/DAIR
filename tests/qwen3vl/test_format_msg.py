import pytest
from PIL import Image

from dair.qwen3vl.format_msg import convert_sample_to_messages


def test_convert_sample_to_messages():
    # Mock data
    convs = [
        {"from": "human", "value": "What is in this <image>?"},
        {"from": "gpt", "value": "It is a cat."},
    ]
    img = Image.new("RGB", (10, 10))
    actual = convert_sample_to_messages(convs, [img])
    assert actual == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this "},
                {"type": "image", "max_pixels": 262144, "image": img},
                {"type": "text", "text": "?"},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "It is a cat."}],
        },
    ]

    with pytest.raises(ValueError):
        convert_sample_to_messages(
            [{"from": "human", "value": "<image> <image>"}], [img]
        )

    with pytest.raises(ValueError):
        convert_sample_to_messages([{"from": "human", "value": "<image>"}], [img, img])
