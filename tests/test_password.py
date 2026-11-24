"""The password page in front of the game (viewer.gated), driven by NiceGUI's simulated user, and the check that
an app served beyond this computer has one (viewer.require_password)."""

import asyncio

import pytest
from nicegui import ui
from nicegui.testing import user_simulation

from catan_agent import play, viewer

PASSWORD = "open sesame"


def game() -> None:
    """Stands in for the viewer's page."""
    ui.label("The game")


async def sign_in() -> None:
    async with user_simulation(root=viewer.gated(game)) as user:
        await user.open("/")
        await user.should_see("Password")
        await user.should_not_see("The game")
        user.find(kind=ui.input).type("wrong")
        user.find(kind=ui.button, content="Enter").click()
        await user.should_see("Wrong password.", retries=40)
        await user.should_not_see("The game")
        user.find(kind=ui.input).type(PASSWORD)
        user.find(kind=ui.button, content="Enter").click()
        await user.should_see("The game", retries=40)
        await user.open("/")  # a later visit from the same browser: still signed in
        await user.should_see("The game")


def test_the_page_asks_for_the_password_before_the_game(monkeypatch):
    monkeypatch.setenv(viewer.PASSWORD_ENV, PASSWORD)
    asyncio.run(sign_in())


async def open_page() -> None:
    async with user_simulation(root=viewer.gated(game)) as user:
        await user.open("/")
        await user.should_see("The game")
        await user.should_not_see("Password")


def test_without_a_password_the_game_shows_at_once(monkeypatch):
    monkeypatch.delenv(viewer.PASSWORD_ENV, raising=False)
    asyncio.run(open_page())


def test_a_changed_password_signs_browsers_out():
    assert viewer.signed_in_as(PASSWORD) == viewer.signed_in_as(PASSWORD)
    assert viewer.signed_in_as(PASSWORD) != viewer.signed_in_as("a new one")


def test_serving_beyond_this_computer_needs_a_password(monkeypatch):
    runs, presets = [], []
    monkeypatch.setattr(viewer.ui, "run", lambda *args, **kwargs: runs.append(kwargs))
    monkeypatch.setattr(play, "preset", lambda *args, **kwargs: presets.append(args))
    monkeypatch.setattr(play.app, "on_startup", lambda handler: None)
    monkeypatch.delenv(viewer.PASSWORD_ENV, raising=False)
    viewer.run("127.0.0.1")  # this computer only: no password needed
    with pytest.raises(SystemExit, match=viewer.PASSWORD_ENV):
        viewer.run("0.0.0.0")
    with pytest.raises(SystemExit, match=viewer.PASSWORD_ENV):
        play.run("0.0.0.0", from_turn=40)
    assert not presets  # it stops before the bots play to turn 40
    viewer.run("0.0.0.0", open_without_password=True)
    monkeypatch.setenv(viewer.PASSWORD_ENV, PASSWORD)
    play.run("0.0.0.0")
    assert len(runs) == 3 and len(presets) == 1
    assert all(run["storage_secret"] for run in runs)  # each browser's sign-in is signed
