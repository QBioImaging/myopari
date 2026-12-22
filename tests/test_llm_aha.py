from myopari import _llm


class FakeLLM:
    """Stands in for llama_cpp.Llama; fails when it is given images."""

    def __init__(self, vision=True, fail_on_images=False):
        self.myopari_vision = vision
        self.fail_on_images = fail_on_images
        self.had_images = []

    def create_chat_completion(self, messages, **kwargs):
        parts = [
            part
            for message in messages
            if isinstance(message["content"], list)
            for part in message["content"]
        ]
        has_images = any(p["type"] == "image_url" for p in parts)
        self.had_images.append(has_images)
        if has_images and self.fail_on_images:
            raise RuntimeError("failed to allocate compute graph")
        text = "**Wall thickness** - a\n**Limitations** - b"
        return iter([{"choices": [{"delta": {"content": text}}]}])


def run(llm, images):
    logs = []
    text = _llm.interpret_aha(
        llm, images, "table", "context", 1.3, False, logs.append, lambda t: None
    )
    return text, logs


def test_images_are_sent_when_the_model_can_read_them():
    llm = FakeLLM()
    text, _ = run(llm, [b"png"])
    assert llm.had_images == [True]
    assert text


def test_text_only_model_gets_no_images():
    llm = FakeLLM(vision=False)
    text, logs = run(llm, [b"png"])
    assert llm.had_images == [False]
    assert text and any("numbers only" in line for line in logs)


def test_failing_image_encoding_falls_back_to_the_numbers():
    llm = FakeLLM(fail_on_images=True)
    text, logs = run(llm, [b"png"])
    assert llm.had_images == [True, False]
    assert text
    assert any("Reading the images failed" in line for line in logs)


def test_each_bold_part_is_its_own_paragraph():
    text, _ = run(FakeLLM(), [])
    assert "\n\n**Limitations**" in text
