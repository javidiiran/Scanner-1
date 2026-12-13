import services.telegram as telegram


def test_ordered_images_fall_back_to_individual_photos_when_group_fails(monkeypatch):
    sent = []

    monkeypatch.setattr(telegram, "_validate_config", lambda: None)
    monkeypatch.setattr(
        telegram,
        "send_media_group",
        lambda group: (_ for _ in ()).throw(RuntimeError("media group rejected")),
    )
    monkeypatch.setattr(
        telegram,
        "send_photo",
        lambda image_path, caption=None: sent.append((image_path, caption)) or {"ok": True},
    )
    monkeypatch.setattr(telegram.time, "sleep", lambda seconds: None)

    images = [
        {"path": "/tmp/one.png", "caption": "one"},
        {"path": "/tmp/two.png", "caption": "two"},
    ]

    results = telegram.send_ordered_images(images)

    assert len(results) == 2
    assert sent == [
        ("/tmp/one.png", "one"),
        ("/tmp/two.png", "two"),
    ]


def test_ordered_images_continue_after_one_individual_photo_fails(monkeypatch):
    sent = []

    monkeypatch.setattr(telegram, "_validate_config", lambda: None)
    monkeypatch.setattr(
        telegram,
        "send_media_group",
        lambda group: (_ for _ in ()).throw(RuntimeError("media group rejected")),
    )

    def send_photo(image_path, caption=None):
        if image_path.endswith("bad.png"):
            raise RuntimeError("photo rejected")
        sent.append(image_path)
        return {"ok": True}

    monkeypatch.setattr(telegram, "send_photo", send_photo)

    images = [
        {"path": "/tmp/bad.png"},
        {"path": "/tmp/good.png"},
    ]

    results = telegram.send_ordered_images(images)

    assert len(results) == 1
    assert sent == ["/tmp/good.png"]


def test_ordered_images_raise_only_when_every_photo_fails(monkeypatch):
    monkeypatch.setattr(telegram, "_validate_config", lambda: None)
    monkeypatch.setattr(
        telegram,
        "send_media_group",
        lambda group: (_ for _ in ()).throw(RuntimeError("media group rejected")),
    )
    monkeypatch.setattr(
        telegram,
        "send_photo",
        lambda image_path, caption=None: (_ for _ in ()).throw(RuntimeError("photo rejected")),
    )

    import pytest

    with pytest.raises(telegram.TelegramError):
        telegram.send_ordered_images([{"path": "/tmp/bad.png"}])
