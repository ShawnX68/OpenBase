from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from .config import Settings
from .database import Database
from .models import NotificationSettingsOut, NotificationSettingsUpdate

logger = logging.getLogger("openbase.notifications")


class NotificationManager:
    """Sends rich snapshot alerts via ntfy, Telegram, Discord, and custom webhooks."""

    def __init__(self, settings: Settings, db: Database) -> None:
        self.settings = settings
        self.db = db

        self.ntfy_url: str = settings.ntfy_url
        self.ntfy_topic: str = settings.ntfy_topic
        self.ntfy_token: str = settings.ntfy_token
        self.telegram_bot_token: str = settings.telegram_bot_token
        self.telegram_chat_id: str = settings.telegram_chat_id
        self.discord_webhook_url: str = settings.discord_webhook_url
        self.custom_webhook_url: str = settings.custom_webhook_url
        self.cooldown_seconds: int = settings.alert_cooldown_seconds

        self._last_sent: Dict[str, float] = {}

    async def load_persisted_settings(self) -> None:
        saved = await self.db.get_all_settings()
        for key in (
            "ntfy_url",
            "ntfy_topic",
            "ntfy_token",
            "telegram_bot_token",
            "telegram_chat_id",
            "discord_webhook_url",
            "custom_webhook_url",
        ):
            if key in saved:
                setattr(self, key, saved[key])
        if "alert_cooldown_seconds" in saved:
            try:
                self.cooldown_seconds = int(saved["alert_cooldown_seconds"])
            except ValueError:
                pass

    def get_public_settings(self) -> NotificationSettingsOut:
        return NotificationSettingsOut(
            ntfy_url=self.ntfy_url,
            ntfy_topic=self.ntfy_topic,
            ntfy_token_set=bool(self.ntfy_token),
            telegram_enabled=bool(self.telegram_bot_token and self.telegram_chat_id),
            discord_enabled=bool(self.discord_webhook_url),
            custom_webhook_enabled=bool(self.custom_webhook_url),
            cooldown_seconds=self.cooldown_seconds,
        )

    async def update_settings(self, upd: NotificationSettingsUpdate) -> NotificationSettingsOut:
        mapping = {
            "ntfy_url": upd.ntfy_url,
            "ntfy_topic": upd.ntfy_topic,
            "ntfy_token": upd.ntfy_token,
            "telegram_bot_token": upd.telegram_bot_token,
            "telegram_chat_id": upd.telegram_chat_id,
            "discord_webhook_url": upd.discord_webhook_url,
            "custom_webhook_url": upd.custom_webhook_url,
        }
        for key, val in mapping.items():
            if val is not None:
                setattr(self, key, val.strip())
                await self.db.set_setting(key, val.strip())
        if upd.cooldown_seconds is not None:
            self.cooldown_seconds = upd.cooldown_seconds
            await self.db.set_setting("alert_cooldown_seconds", str(upd.cooldown_seconds))
        return self.get_public_settings()

    def _has_any_channel(self) -> bool:
        return bool(
            (self.ntfy_url and self.ntfy_topic)
            or (self.telegram_bot_token and self.telegram_chat_id)
            or self.discord_webhook_url
            or self.custom_webhook_url
        )

    async def notify_event(self, event: Dict[str, Any], camera: Dict[str, Any]) -> List[str]:
        if not self._has_any_channel():
            return []

        notify_on = set(camera.get("notify_on") or [])
        event_type = event.get("event_type", "motion")
        labels = set(event.get("labels") or [])
        matched = (event_type in notify_on) or bool(labels & notify_on)
        if not matched:
            return []

        cam_id = camera["id"]
        now = time.time()
        # Doorbell rings bypass cooldown so you never miss a visitor pressing the button
        if event_type != "ring":
            if now - self._last_sent.get(cam_id, 0.0) < self.cooldown_seconds:
                return []
        self._last_sent[cam_id] = now

        title = f"OpenBase · {camera['name']}"
        body = event.get("summary") or f"{event_type.capitalize()} detected"
        priority = "urgent" if event_type == "ring" else "default"

        snap_path: Optional[Path] = None
        if event.get("snapshot_file"):
            candidate = self.settings.data_dir / event["snapshot_file"]
            if candidate.exists():
                snap_path = candidate

        return await self._dispatch_all(title=title, body=body, priority=priority, snapshot=snap_path, payload=event)

    async def send_test(self) -> List[str]:
        return await self._dispatch_all(
            title="OpenBase · Test Alert",
            body="Your DIY Eufy HomeBase notifications are configured and working.",
            priority="default",
            snapshot=None,
            payload={"event_type": "test"},
        )

    async def _dispatch_all(
        self,
        title: str,
        body: str,
        priority: str,
        snapshot: Optional[Path],
        payload: Dict[str, Any],
    ) -> List[str]:
        sent: List[str] = []
        async with httpx.AsyncClient(timeout=12.0) as client:
            if self.ntfy_url and self.ntfy_topic:
                try:
                    url = f"{self.ntfy_url.rstrip('/')}/{self.ntfy_topic.lstrip('/')}"
                    headers = {
                        "Title": title,
                        "Priority": priority,
                        "Tags": "bell" if priority == "urgent" else "camera",
                    }
                    if self.ntfy_token:
                        headers["Authorization"] = f"Bearer {self.ntfy_token}"
                    if snapshot and snapshot.exists():
                        headers["Filename"] = snapshot.name
                        headers["X-Message"] = body
                        resp = await client.put(url, headers=headers, content=snapshot.read_bytes())
                    else:
                        resp = await client.post(url, headers=headers, content=body.encode("utf-8"))
                    resp.raise_for_status()
                    sent.append("ntfy")
                except Exception as exc:
                    logger.warning("ntfy notification failed: %s", exc)

            if self.telegram_bot_token and self.telegram_chat_id:
                try:
                    base = f"https://api.telegram.org/bot{self.telegram_bot_token}"
                    if snapshot and snapshot.exists():
                        files = {"photo": (snapshot.name, snapshot.read_bytes(), "image/jpeg")}
                        data = {"chat_id": self.telegram_chat_id, "caption": f"{title}\n{body}"}
                        resp = await client.post(f"{base}/sendPhoto", data=data, files=files)
                    else:
                        resp = await client.post(
                            f"{base}/sendMessage",
                            json={"chat_id": self.telegram_chat_id, "text": f"{title}\n{body}"},
                        )
                    resp.raise_for_status()
                    sent.append("telegram")
                except Exception as exc:
                    logger.warning("Telegram notification failed: %s", exc)

            if self.discord_webhook_url:
                try:
                    if snapshot and snapshot.exists():
                        files = {"file": (snapshot.name, snapshot.read_bytes(), "image/jpeg")}
                        data = {"content": f"**{title}**\n{body}"}
                        resp = await client.post(self.discord_webhook_url, data=data, files=files)
                    else:
                        resp = await client.post(self.discord_webhook_url, json={"content": f"**{title}**\n{body}"})
                    resp.raise_for_status()
                    sent.append("discord")
                except Exception as exc:
                    logger.warning("Discord notification failed: %s", exc)

            if self.custom_webhook_url:
                try:
                    resp = await client.post(
                        self.custom_webhook_url,
                        json={"title": title, "message": body, "priority": priority, "event": payload},
                    )
                    resp.raise_for_status()
                    sent.append("webhook")
                except Exception as exc:
                    logger.warning("Custom webhook notification failed: %s", exc)

        return sent
