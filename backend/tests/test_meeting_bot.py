"""Focused tests for the Google Meet join flow."""

from __future__ import annotations

import asyncio
import re

from app.services.meeting_bot_service import (
    MeetingBotService,
    STATUS_ADMITTED,
    STATUS_STARTING,
    _format_browser_error,
)


class _FakeLocator:
    def __init__(self, *, visible: bool = False, text: str = "") -> None:
        self.visible = visible
        self.text = text
        self.clicked = False

    @property
    def first(self) -> _FakeLocator:
        return self

    async def count(self) -> int:
        return int(self.visible)

    async def wait_for(self, *, state: str, timeout: int) -> None:
        if not self.visible:
            raise TimeoutError("Locator is not visible")

    async def click(self, *, timeout: int) -> None:
        self.clicked = True

    async def fill(self, value: str) -> None:
        pass

    async def inner_text(self) -> str:
        return self.text


class _FakeMeetingPage:
    def __init__(self) -> None:
        self.join_button = _FakeLocator(visible=True)

    def get_by_role(self, role: str, *, name: re.Pattern[str]) -> _FakeLocator:
        if name.search("Continue as guest"):
            return _FakeLocator()
        if name.search("Ask to join"):
            return self.join_button
        return _FakeLocator()

    def get_by_placeholder(self, name: re.Pattern[str]) -> _FakeLocator:
        return _FakeLocator()

    def locator(self, selector: str) -> _FakeLocator:
        return _FakeLocator(text="You have joined the call")

    def is_closed(self) -> bool:
        return False


def test_join_flow_clicks_request_and_reports_admission() -> None:
    service = MeetingBotService()
    bot_id = service.bot_id_for_link("https://meet.google.com/abc-defg-hij")
    service.active_bots[bot_id] = {"botId": bot_id, "status": STATUS_STARTING}
    page = _FakeMeetingPage()

    asyncio.run(service._enter_meeting(bot_id, page, "AI Class Assistant"))

    assert page.join_button.clicked
    assert service.get_status(bot_id)["status"] == STATUS_ADMITTED


def test_empty_browser_error_identifies_unsupported_windows_event_loop(monkeypatch) -> None:
    monkeypatch.setattr("app.services.meeting_bot_service.os.name", "nt")

    detail = _format_browser_error(NotImplementedError())

    assert "Playwright's subprocess" in detail
    assert "without --reload" in detail
